"""训练入口（开题报告 §6.3 / §6.4 / §8.2 的实验开关都在这里）。

典型用法（详见 docs/GUIDE_如何完成seq2seq模型.md）：

  # 0) 先过拟合 60 条真实样本，确认代码没写错（10 分钟内应该到 BLEU90+）
  python -m g2t.train --data data/demo60 --save runs/overfit60 --epochs 200 --limit-train 60

  # 1) 全量、干净输入（E0 的翻译端基线）
  python -m g2t.train --data data/csl_g2t --save runs/e1_clean --epochs 60

  # 2) 合成噪声增强（E2）
  python -m g2t.train --data data/csl_g2t --save runs/e2_synth --epochs 60 --noise synth

  # 3) 合成 + 真实 CTC 噪声混合（论文主模型）
  python -m g2t.train --data data/csl_g2t --save runs/e3_mix --epochs 60 --noise mixed \
      --real-noise data/csl_g2t/train_slr.jsonl

  # 4) 去掉置信度/时长嵌入（E3 消融）
  python -m g2t.train --data data/csl_g2t --save runs/ablate_conf --epochs 60 --no-conf --no-dur
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import (TGT_BOS, TGT_EOS, TGT_PAD, GlossTextDataset, TokenBatchSampler, Vocab,
                   collate, health_report, read_jsonl, split_units, write_jsonl)
from .decode import DecodeCfg, greedy_decode
from .metrics import corpus_bleu
from .model import GlossTextTransformer, ModelCfg, count_params, param_report
from .noise import NoiseCfg, build_confusion


# ---------------------------------------------------------------- 工具
def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_vocabs(train: list[dict], unit: str, min_tgt_freq: int = 1,
                 src_vocab_override: list[str] | None = None,
                 share: bool = False) -> tuple[Vocab, Vocab]:
    src_tokens: list[str] = []
    tgt_tokens: list[str] = []
    for r in train:
        src_tokens.extend(split_units(list(r["gloss"]), unit))
        tgt_tokens.extend(list(r["text"]))
    tgt_specials = ["<pad>", "<bos>", "<eos>", "<unk>"]
    if share:
        # 报告表 6-1 的"共享词表"只有在**源侧也切成字**时才成立：
        # 这时 gloss 与译文确实共用同一批汉字，一张 Embedding 就够，省 2~3M 参数。
        if unit != "char":
            raise SystemExit("--share-emb 需要 --src-unit char（gloss 必须先切成字）")
        shared = Vocab.build(src_tokens + tgt_tokens, tgt_specials, min_freq=1, max_size=12000)
        return shared, shared
    src_specials = ["<pad>", "<unk>"]
    if src_vocab_override:
        src_vocab = Vocab(src_specials + list(src_vocab_override), src_specials)
    else:
        src_vocab = Vocab.build(src_tokens, src_specials, min_freq=1)
    # 目标侧 1 频次也保留：中文生僻字（人名、地名）恰好是 BLEU 上最贵的错误
    tgt_vocab = Vocab.build(tgt_tokens, tgt_specials, min_freq=min_tgt_freq, max_size=12000)
    return src_vocab, tgt_vocab


def dur_stats(records: list[dict]) -> tuple[float, float]:
    vals = [float(d) for r in records for d in (r.get("dur") or []) if d and d > 0]
    if not vals:
        return 0.45, 0.20
    m = sum(vals) / len(vals)
    v = sum((x - m) ** 2 for x in vals) / max(len(vals) - 1, 1)
    return m, max(math.sqrt(v), 1e-3)


def make_loader(ds, sampler, batch_size: int | None, num_workers: int):
    return torch.utils.data.DataLoader(
        ds, batch_sampler=sampler, collate_fn=collate, num_workers=num_workers,
        pin_memory=True, persistent_workers=False)


# ---------------------------------------------------------------- 评估
@torch.no_grad()
def evaluate(model, loader, tgt_vocab: Vocab, device, max_len: int = 128) -> dict:
    model.eval()
    total_loss, n_tok = 0.0, 0
    hyps, refs = [], []
    for src, src_len, conf, dur, tgt_in, tgt_out in loader:
        src, src_len, conf, dur = src.to(device), src_len.to(device), conf.to(device), dur.to(device)
        tgt_in, tgt_out = tgt_in.to(device), tgt_out.to(device)
        logits = model(src, src_len, conf, dur, tgt_in)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1),
                               ignore_index=TGT_PAD, label_smoothing=0.0)
        total_loss += float(loss) * int((tgt_out != TGT_PAD).sum())
        n_tok += int((tgt_out != TGT_PAD).sum())
        ids = greedy_decode(model, src, src_len, conf, dur, TGT_BOS, TGT_EOS,
                            DecodeCfg(beam=1, max_len=max_len))
        for seq in ids:
            hyps.append("".join(tgt_vocab.itos[i] for i in seq if i > 3 or i in (TGT_BOS, TGT_EOS)))
        for t in tgt_out.tolist():
            refs.append("".join(tgt_vocab.itos[i] for i in t if i != TGT_PAD and i != TGT_EOS))
    bleu = corpus_bleu(hyps, refs)
    return {"dev_loss": total_loss / max(n_tok, 1), "dev_ppl": math.exp(min(total_loss / max(n_tok, 1), 20)),
            "dev_bleu4": bleu["bleu4"], "dev_len_ratio": bleu["len_ratio"],
            "dev_hyps": hyps, "dev_refs": refs}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/csl_g2t", help="含 train.jsonl/dev.jsonl 的目录")
    ap.add_argument("--train-file", default="train.jsonl", help="相对 --data，或用 signer 切分文件")
    ap.add_argument("--dev-file", default="dev.jsonl")
    ap.add_argument("--save", default="runs/base")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-tokens", type=int, default=8000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--enc-layers", type=int, default=4)
    ap.add_argument("--dec-layers", type=int, default=4)
    ap.add_argument("--ffn", type=int, default=1536)
    ap.add_argument("--src-unit", choices=["word", "char"], default="word")
    ap.add_argument("--share-emb", action="store_true", help="字级源侧时与目标共享词表")
    ap.add_argument("--no-conf", action="store_true")
    ap.add_argument("--no-dur", action="store_true")
    ap.add_argument("--noise", choices=["none", "synth", "mixed"], default="synth")
    ap.add_argument("--real-noise", default="", help="train_slr.jsonl：SLR 真实输出")
    ap.add_argument("--noise-p", type=float, default=0.5, help="单条样本被加噪的概率")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--patience", type=int, default=10, help="连续多少次**评估**没有提升就早停")
    ap.add_argument("--max-steps", type=int, default=0, help=">0 时只跑这么多步（冒烟测试）")
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--limit-dev", type=int, default=0)
    ap.add_argument("--resume", default="")
    ap.add_argument("--amp", action="store_true", help="CUDA 上开混合精度（4GB 显卡建议开）")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    save = Path(args.save)
    save.mkdir(parents=True, exist_ok=True)

    # ---------------- 数据
    root = Path(args.data)
    train = read_jsonl(root / args.train_file)
    dev = read_jsonl(root / args.dev_file)
    if args.limit_train:
        train = train[: args.limit_train]
    if args.limit_dev:
        dev = dev[: args.limit_dev]

    if args.noise == "mixed":
        real = read_jsonl(Path(args.real_noise)) if args.real_noise else []
        if real:
            for r in real:
                r["_real"] = True
            train = real + train
            print(f"[数据] 真实噪声样本 {len(real)} 条拼入训练集（总 {len(train)}）")
        else:
            print("[警告] --noise mixed 但没给 --real-noise，退化为 synth")
            args.noise = "synth"

    print(f"[体检] train {health_report(train)}")
    print(f"[体检] dev   {health_report(dev)}")

    src_vocab, tgt_vocab = build_vocabs(train, args.src_unit, share=args.share_emb)
    src_vocab.save(save / "vocab_src.json")
    tgt_vocab.save(save / "vocab_tgt.json")
    print(f"[词表] src {len(src_vocab)}（{args.src_unit} 级）  tgt {len(tgt_vocab)}（字级）")
    if args.share_emb and len(src_vocab) != len(tgt_vocab):
        raise SystemExit("--share-emb 需要 src 与 tgt 词表一致：请用 --src-unit char 并保证特殊符一致，"
                         "或去掉该开关（推荐：只 tie 输出层）")

    d_mean, d_std = dur_stats(train)
    noise = None
    if args.noise != "none":
        noise = NoiseCfg(p_apply=args.noise_p, seed=args.seed)
        confusion = build_confusion(sorted({t for r in train for t in r["gloss"]}))
        noise._confusion = confusion
    vocab_freq = [w for w in tgt_vocab.itos[4:]][:200]

    ds_tr = GlossTextDataset(train, src_vocab, tgt_vocab, unit=args.src_unit, training=True,
                             noise=noise, dur_stats=(d_mean, d_std), seed=args.seed,
                             confusion=(noise._confusion if noise else None), vocab_freq=vocab_freq)
    ds_dv = GlossTextDataset(dev, src_vocab, tgt_vocab, unit=args.src_unit, training=False,
                             dur_stats=(d_mean, d_std))
    sampler = TokenBatchSampler(train, max_tokens=args.batch_tokens, shuffle=True, seed=args.seed)
    dl_tr = make_loader(ds_tr, sampler, None, args.num_workers)
    dl_dv = torch.utils.data.DataLoader(ds_dv, batch_size=64, shuffle=False, collate_fn=collate,
                                        num_workers=0)

    # ---------------- 模型
    cfg = ModelCfg(
        src_vocab=len(src_vocab), tgt_vocab=len(tgt_vocab), d_model=args.d_model,
        nhead=args.heads, enc_layers=args.enc_layers, dec_layers=args.dec_layers,
        ffn=args.ffn, dropout=args.dropout, use_conf=not args.no_conf, use_dur=not args.no_dur,
        share_src_tgt_emb=args.share_emb, tie_output=True,
    )
    model = GlossTextTransformer(cfg).to(device)
    n_par = count_params(model)
    rep = param_report(cfg)
    print(f"[模型] {n_par/1e6:.2f}M 参数（理论 {rep['total_M']:.2f}M）  "
          f"enc {args.enc_layers}L/dec {args.dec_layers}L d={args.d_model} ffn={args.ffn}  "
          f"conf={cfg.use_conf} dur={cfg.use_dur}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98),
                            weight_decay=args.weight_decay, eps=1e-9)
    total_steps = max(len(dl_tr) * args.epochs, 1)
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)

    # warmup 必须随总步数收缩。否则跑 8 个 epoch 的小实验时（总步数 < 2000），
    # 学习率全程都还在爬坡，模型看起来"怎么训都不动"。
    warmup_steps = min(args.warmup, max(10, total_steps // 10))
    if warmup_steps != args.warmup:
        print(f"[学习率] 总步数 {total_steps}，warmup 从 {args.warmup} 自动收缩到 {warmup_steps}")

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(warmup_steps, 1)
        p = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + math.cos(math.pi * min(p, 1.0))) * 0.98 + 0.02

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    # torch 2.4+ 推荐 torch.amp.* 新接口；旧接口会打 FutureWarning
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=(args.amp and device.type == "cuda"))
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=(args.amp and device.type == "cuda"))

    start_ep, best = 1, {"dev_bleu4": -1.0, "epoch": -1}
    evals_since_best = 0
    if args.resume and Path(args.resume).exists():
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"]) if "opt" in ck else None
        start_ep = ck.get("epoch", 0) + 1
        best = ck.get("best", best)
        print(f"[续训] 从 epoch {start_ep} 继续，历史最优 dev BLEU-4 {best['dev_bleu4']}")

    log_path = save / "train_log.jsonl"
    cfg_path = save / "config.json"
    cfg_path.write_text(json.dumps({"args": vars(args), "model": asdict(cfg),
                                    "params": n_par, "device": str(device)},
                                   ensure_ascii=False, indent=1), encoding="utf-8")

    # ---------------- 训练
    step = (start_ep - 1) * len(dl_tr)
    t0 = time.time()
    for ep in range(start_ep, args.epochs + 1):
        model.train()
        ds_tr.set_epoch(ep)
        sampler.set_epoch(ep)
        ep_loss, n_tok, n_batch = 0.0, 0, 0
        for src, src_len, conf, dur, tgt_in, tgt_out in dl_tr:
            src, src_len = src.to(device, non_blocking=True), src_len.to(device)
            conf, dur = conf.to(device), dur.to(device)
            tgt_in, tgt_out = tgt_in.to(device), tgt_out.to(device)
            with torch.amp.autocast("cuda", enabled=scaler.is_enabled()):
                logits = model(src, src_len, conf, dur, tgt_in)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1),
                                       ignore_index=TGT_PAD, label_smoothing=args.label_smoothing)
            opt.zero_grad(set_to_none=True)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                opt.step()
            sched.step()
            step += 1
            n_batch += 1
            nt = int((tgt_out != TGT_PAD).sum())
            ep_loss += float(loss) * nt
            n_tok += nt
            if step % 50 == 0:
                print(f"  ep{ep} step{step} loss {float(loss):.3f} "
                      f"lr {sched.get_last_lr()[0]:.2e} toc {n_tok/(time.time()-t0):.0f}/s", flush=True)
            if args.max_steps and step >= args.max_steps:
                break
        tr_loss = ep_loss / max(n_tok, 1)
        msg = {"epoch": ep, "train_loss": round(tr_loss, 4), "train_ppl": round(math.exp(min(tr_loss, 20)), 2),
               "lr": round(sched.get_last_lr()[0], 8), "tok": n_tok, "sec": round(time.time() - t0, 1)}

        if ep % args.eval_every == 0 or ep == args.epochs or args.max_steps:
            m = evaluate(model, dl_dv, tgt_vocab, device, max_len=cfg.max_len)
            msg.update({k: v for k, v in m.items() if not isinstance(v, list)})
            flag = ""
            evals_since_best += 1
            if m["dev_bleu4"] > best["dev_bleu4"]:
                best = {"dev_bleu4": m["dev_bleu4"], "epoch": ep}
                evals_since_best = 0
                torch.save({"model": model.state_dict(), "cfg": asdict(cfg),
                            "vocab_src": src_vocab.itos, "vocab_tgt": tgt_vocab.itos,
                            "meta": {"epoch": ep, **{k: v for k, v in m.items() if not isinstance(v, list)},
                                     "args": vars(args)},
                            "dur_stats": [d_mean, d_std]}, save / "best.pt")
                flag = " *best"
            for h, r in list(zip(m["dev_hyps"], m["dev_refs"]))[:3]:
                print(f"    hyp {h}\n    ref {r}")
            print(f"epoch {ep:3d}  train {tr_loss:.3f}  ppl {msg['train_ppl']:.1f}  "
                  f"dev_loss {m['dev_loss']:.3f}  dev_BLEU-4 {m['dev_bleu4']:.2f}  "
                  f"len_ratio {m['dev_len_ratio']:.2f}  ({msg['sec']}s){flag}", flush=True)
            if evals_since_best > args.patience:
                print(f"[早停] dev BLEU-4 连续 {args.patience} 次评估未提升")
                msg["early_stop"] = True
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(msg, ensure_ascii=False) + "\n")
                break
        else:
            print(f"epoch {ep:3d}  train {tr_loss:.3f}  ppl {msg['train_ppl']:.1f}  ({msg['sec']}s)", flush=True)

        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(msg, ensure_ascii=False) + "\n")
        torch.save({"model": model.state_dict(), "cfg": asdict(cfg),
                    "vocab_src": src_vocab.itos, "vocab_tgt": tgt_vocab.itos,
                    "meta": {"epoch": ep}, "best": best, "opt": opt.state_dict(),
                    "dur_stats": [d_mean, d_std]}, save / "last.pt")

        if args.max_steps and step >= args.max_steps:
            print(f"[冒烟] 达到 --max-steps {args.max_steps}，停止")
            break

    print(f"[完成] 最优 dev BLEU-4 {best['dev_bleu4']} @ ep{best['epoch']}  权重 {save/'best.pt'}")
    write_jsonl(save / "train_summary.jsonl", [{"best": best, "params": n_par}])


if __name__ == "__main__":
    main()





