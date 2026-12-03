"""延迟基准：只量 seq2seq 这一段，别把关键点/CTC/TTS 的时间混进来。

报告 §7.1 要求"首个稳定 token P95 ≤ 1.5s、整句 P95 ≤ 2.5s"，那是**端到端**；
seq2seq 的预算是其中的一小块。这个脚本给你三个可写进论文的数：
    编码延迟：与句子长度线性相关（gloss 越长越慢）
    首 token 延迟：= 编码 + 1 次解码步，决定"草稿什么时候能出来"
    整句延迟：beam=4 时最坏，决定"定稿什么时候能提交、TTS 什么时候能开口"

用法：
  python -m g2t.bench --ckpt runs/e3_mix/best.pt --reps 20
"""

from __future__ import annotations

import argparse
import statistics
import time

import torch

from .data import TGT_BOS, TGT_EOS, TGT_PAD
from .decode import DecodeCfg, beam_search, greedy_decode
from .evaluate import load_ckpt


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] * 1000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/e3_mix/best.pt")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--lens", default="8,16,24", help="gloss 长度")
    ap.add_argument("--beams", default="1,4")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    model, cfg, sv, tv, ck = load_ckpt(args.ckpt, device)
    n_par = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[模型] {n_par:.2f}M 参数  device={device}  torch={torch.__version__}")
    print(f"{'len':>4} {'beam':>5} {'enc_p50':>8} {'enc_p95':>8} {'first_p50':>10} "
          f"{'full_p50':>9} {'full_p95':>9} {'sent/s':>7}")

    g = torch.Generator().manual_seed(0)
    for L in [int(x) for x in args.lens.split(",")]:
        src = torch.randint(2, min(len(sv), 2000), (1, L), generator=g).to(device)
        conf = torch.full((1, L), 0.9, device=device)
        dur = torch.full((1, L), 0.5, device=device)
        src_len = torch.tensor([L])
        for beam in [int(b) for b in args.beams.split(",")]:
            enc_t, first_t, full_t = [], [], []
            with torch.no_grad():
                for r in range(args.reps + 3):  # 前 3 次当预热
                    t0 = time.perf_counter()
                    memory, pad_mask = model.encode(src, src_len, conf, dur)
                    t1 = time.perf_counter()
                    _ = model.decode(memory, pad_mask, torch.tensor([[TGT_BOS]], device=device))
                    t2 = time.perf_counter()
                    if beam <= 1:
                        greedy_decode(model, src, src_len, conf, dur, TGT_BOS, TGT_EOS,
                                      DecodeCfg(beam=1, max_len=cfg.max_len))
                    else:
                        beam_search(model, src, src_len, conf, dur, TGT_BOS, TGT_EOS,
                                    DecodeCfg(beam=beam, max_len=cfg.max_len))
                    t3 = time.perf_counter()
                    if r >= 3:
                        enc_t.append(t1 - t0)
                        first_t.append(t2 - t0)
                        full_t.append(t3 - t0)
            print(f"{L:>4} {beam:>5} {pct(enc_t, .5):>8.2f} {pct(enc_t, .95):>8.2f} "
                  f"{pct(first_t, .5):>10.2f} {pct(full_t, .5):>9.2f} {pct(full_t, .95):>9.2f} "
                  f"{1/statistics.mean(full_t):>7.1f}")

    print("\n注：以上是 batch=1、已预热、纯模型前向的时间，不含网络与前端渲染；"
          "\n    写进论文时同时报出设备、torch 版本和 beam 宽度（报告 §8.3）。")


if __name__ == "__main__":
    main()
