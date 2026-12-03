"""CSL-Daily CTC 训练（带诊断日志）。

和 signflow.ctc.train 的区别：每个评估点额外打印
    - 验证集平均输出长度（判断是否在逐帧翻转）
    - 两个样本的 ref / hyp 全文
并支持把日志重定向到文件，方便长时间跑时观察。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from signflow.ctc import (  # noqa: E402
    BLANK, CslDataset, GlossBank, PoseCTC, ctc_greedy_decode, collate, edit_distance,
)
from signflow.keypoints import CHANNELS, NUM_POINTS  # noqa: E402


@torch.no_grad()
def evaluate(model, dl, bank: GlossBank, fps: float, stride: int = 1, show: int = 2) -> dict:
    model.eval()
    errs, total, exact, hyplen = [], 0, 0, []
    samples = []
    dev = next(model.parameters()).device
    for x, y, xlen, ylen in dl:
        x = x.to(dev, non_blocking=True)
        logits = model(x)
        k = 0  # y 是本批次拼接后的目标，游标必须每批重置
        for b in range(x.shape[0]):
            n = int(ylen[b])
            ref = [bank.word_of(int(c)) for c in y[k:k + n]]
            k += n
            olen = model.out_len(int(xlen[b]))
            probs = torch.softmax(logits[b, :olen], -1).float().cpu().numpy()
            hyp = [w["gloss"] for w in ctc_greedy_decode(probs, bank, fps / stride)]
            errs.append(edit_distance(ref, hyp))
            total += len(ref)
            exact += int(ref == hyp)
            hyplen.append(len(hyp))
            if len(samples) < show:
                am = probs.argmax(1)
                samples.append({
                    "ref": ref, "hyp": hyp,
                    "blank_ratio": float((am == BLANK).mean()),
                    "frames": olen,
                })
    return {
        "wer": sum(errs) / max(total, 1),
        "exact": exact / max(len(errs), 1),
        "n": len(errs),
        "mean_hyp": float(np.mean(hyplen)) if hyplen else 0.0,
        "mean_ref": total / max(len(errs), 1),
        "samples": samples,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "csl"))
    ap.add_argument("--plan", default="plan.json", help="plan 文件名，可用 plan_kw.json 跑小词表")
    ap.add_argument("--out", default=str(ROOT / "weights" / "csl_ctc.pt"))
    ap.add_argument("--log", default=str(ROOT / "weights" / "csl_ctc.history.json"))
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--hidden", type=int, default=192)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.25)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--dilations", default="1,2,4")
    ap.add_argument("--stride", type=int, default=1, help="时间降采样倍数，2 表示输出 7.5fps")
    ap.add_argument("--rnn", type=int, default=0, help="TCN 之后接几层 BiLSTM")
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--max-frames", type=int, default=400)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--device", default="auto",
                    help="auto|cpu|cuda|cuda:1；auto = 有 GPU 就用 GPU")
    ap.add_argument("--allow-empty-dev", action="store_true",
                    help="dev 为空也继续（只用于排查；此时 WER 无意义）")
    args = ap.parse_args()

    root = Path(args.data)
    plan = json.loads((root / args.plan).read_text(encoding="utf-8"))
    bank = GlossBank(plan["vocab"], plan["other"])
    pose_dir = root / "pose"

    tr = [r for r in plan["train"] if (pose_dir / f"{r['id']}.npz").exists()]
    dv = [r for r in plan["dev"] if (pose_dir / f"{r['id']}.npz").exists()]
    print(f"[数据] train {len(tr)} / dev {len(dv)}  类别 {bank.num_classes}", flush=True)

    # dev 空的时候不能训：evaluate() 一个样本都跑不到，WER 会打印 0.0%，
    # 而 0.0 又小于 best 的初始值 → 第 1 轮权重被当成"最优"存盘。
    # 这两个都不报错，只是安静地骗人，所以在这里硬挡。
    if not tr:
        raise SystemExit(f"[中止] {pose_dir} 里一个匹配 plan 的 npz 都没有，先跑 convert")
    if not dv and not args.allow_empty_dev:
        raise SystemExit(
            f"[中止] dev 可用 0 段（plan 登记 {len(plan['dev'])} 段）：npz 没传全。\n"
            f"        先执行 python tools/check_data.py 看缺多少；"
            f"确认只是排查，可加 --allow-empty-dev"
        )

    torch.manual_seed(0)
    np.random.seed(0)
    ds_tr = CslDataset(tr, pose_dir, bank, training=True, max_frames=args.max_frames)
    ds_dv = CslDataset(dv, pose_dir, bank, training=False, max_frames=args.max_frames)
    if args.device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(args.device)
    pin = dev.type == "cuda"        # Linux fork 下多进程读 npz 没问题；Windows 需 __main__ 保护
    dl_tr = torch.utils.data.DataLoader(ds_tr, batch_size=args.batch, shuffle=True,
                                        collate_fn=collate, num_workers=args.workers,
                                        pin_memory=pin, drop_last=False)
    dl_dv = torch.utils.data.DataLoader(ds_dv, batch_size=args.batch, shuffle=False,
                                        collate_fn=collate, num_workers=args.workers,
                                        pin_memory=pin)
    print(f"[设备] {dev}" + (f"  {torch.cuda.get_device_name(0)}" if dev.type == "cuda" else
                             "  (无 GPU，全量训练会非常慢)"), flush=True)

    dils = tuple(int(x) for x in args.dilations.split(",") if x.strip())
    model = PoseCTC(bank.num_classes, hidden=args.hidden, layers=len(dils),
                    dropout=args.dropout, dilations=dils, stride=args.stride,
                    rnn_layers=args.rnn).to(dev)
    print(f"[模型] {sum(p.numel() for p in model.parameters())/1e6:.2f}M 参数  "
          f"dilations={dils} 感受野={model.receptive_field()} 步  "
          f"输出 {15.0/args.stride:.1f}fps", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = max(args.epochs * len(dl_tr), 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.25)
    ctc = nn.CTCLoss(blank=BLANK, zero_infinity=True)

    hist, best = [], {"wer": float("inf"), "epoch": -1}
    t0 = time.time()
    skipped = 0
    for ep in range(1, args.epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for x, y, xlen, ylen in dl_tr:
            x = x.to(dev, non_blocking=True)
            y = y.to(dev, non_blocking=True)
            ylen = ylen.to(dev, non_blocking=True)
            olen = torch.tensor([model.out_len(int(v)) for v in xlen],
                                dtype=torch.long, device=dev)
            logp = model(x).log_softmax(-1).transpose(0, 1)
            loss = ctc(logp, y, olen, ylen)
            # 长训无人看管时必须挡住 NaN/Inf：一个坏 batch 会把整个模型权重污染成 nan，
            # 之后所有 epoch 都是 nan 白白烧 GPU 时间。这里跳过该 batch，稍后打印计数。
            if not torch.isfinite(loss):
                skipped += 1
                opt.zero_grad(set_to_none=True)
                sched.step()
                continue
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += float(loss.detach())
            n += 1
        tr_loss = tot / max(n, 1)
        if skipped:
            print(f"  [警告] 累计跳过 {skipped} 个非有限 loss 的 batch", flush=True)
        if ep % args.eval_every == 0 or ep == args.epochs or ep == 1:
            m = evaluate(model, dl_dv, bank, 15.0, args.stride)
            hist.append({"epoch": ep, "train_loss": tr_loss, "wer": m["wer"],
                         "mean_hyp": m["mean_hyp"], "mean_ref": m["mean_ref"]})
            mark = ""
            if m["wer"] < best["wer"]:
                best = {"wer": m["wer"], "epoch": ep,
                        "mean_hyp": m["mean_hyp"], "mean_ref": m["mean_ref"]}
                torch.save({
                    # 存 CPU 副本：换卡/换机器 load_ctc(map_location="cpu") 才稳
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "vocab": bank.vocab, "other": bank.other,
                    "arch": {"num_classes": bank.num_classes, "num_points": NUM_POINTS,
                             "in_channels": CHANNELS, "hidden": args.hidden,
                             "layers": len(dils), "dilations": list(dils),
                             "stride": args.stride, "rnn_layers": args.rnn},
                    "meta": {"wer": m["wer"], "exact": m["exact"], "epoch": ep,
                             "fps": 15.0 / args.stride},
                }, args.out)
                mark = "  <-保存"
            print(f"ep {ep:3d} loss {tr_loss:.3f} | WER {m['wer']*100:6.1f}% "
                  f"exact {m['exact']*100:4.1f}% | 输出长度 {m['mean_hyp']:5.1f} / 参考 {m['mean_ref']:4.1f}"
                  f" | {time.time()-t0:.0f}s{mark}", flush=True)
            for s in m["samples"]:
                print(f"     ref={' '.join(s['ref'])}", flush=True)
                print(f"     hyp={' '.join(s['hyp'])}   blank占比={s['blank_ratio']:.2f} "
                      f"帧={s['frames']}", flush=True)
            Path(args.log).write_text(json.dumps(hist, indent=1), encoding="utf-8")
        else:
            print(f"ep {ep:3d} loss {tr_loss:.3f}", flush=True)

    print(f"[完成] 最优 WER {best['wer']*100:.1f}% @ ep{best['epoch']}  "
          f"输出长度 {best.get('mean_hyp', 0):.1f}/{best.get('mean_ref', 0):.1f}", flush=True)


if __name__ == "__main__":
    main()
