"""把 seq2seq 的**定稿**输出写成 TTS 的输入文件（我们这一侧）。

产物（默认写到 runs/<name>/tts/）：
    input.txt   纯文本，一行一句 —— 对方 play_tts.py / tts_bridge.py 直接能用
    job.json    结构化清单（分句 + 置信度 + 时间戳），给 tts_bridge.py 用

三种用法：

  # 1) 拿模型在 dev 上跑一遍，把前 5 句写成 TTS 输入（最常用）
  python scripts/make_tts_job.py --ckpt runs/overfit60/best.pt --data data/demo60 \
      --split dev --limit 5 --out runs/overfit60/tts

  # 2) 只给一句文本（不加载模型，测 TTS 用）
  python scripts/make_tts_job.py --text "苹果是你买的吗？他今年四岁。" --out /tmp/tts

  # 3) 从评测结果文件读（已经跑过 g2t.evaluate 的 pred jsonl）
  python scripts/make_tts_job.py --pred runs/e1_clean/eval_dev_eval.pred.jsonl \
      --limit 5 --out runs/e1_clean/tts
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from g2t.data import TGT_BOS, TGT_EOS, TGT_PAD, GlossTextDataset, normalize_text, read_jsonl  # noqa: E402
from g2t.tts import TTSJob  # noqa: E402


def from_ckpt(ckpt: str, data: str, split: str, limit: int, device: str) -> list[tuple[str, float | None]]:
    import torch

    from g2t.decode import DecodeCfg, decode_batch
    from g2t.evaluate import load_ckpt

    dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available())
                       else ("cpu" if device == "auto" else device))
    model, cfg, sv, tv, ck = load_ckpt(ckpt, dev)
    records = read_jsonl(Path(data) / f"{split}.jsonl")[: limit or None]
    ds = GlossTextDataset(records, sv, tv, training=False,
                          dur_stats=tuple(ck.get("dur_stats", (0.45, 0.2))))  # type: ignore[arg-type]
    out = []
    for i in range(len(ds)):
        s, conf, dur, _ = ds[i]
        with torch.no_grad():
            ids = decode_batch(model, s[None].to(dev), torch.tensor([s.numel()]), conf[None].to(dev),
                               dur[None].to(dev), TGT_BOS, TGT_EOS,
                               DecodeCfg(beam=4, max_len=cfg.max_len), TGT_PAD)
        text = "".join(tv.itos[j] for j in ids[0] if j >= 4)
        out.append((normalize_text(text), None))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--data", default="data/csl_g2t")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--pred", default="", help="g2t.evaluate 产出的 *.pred.jsonl")
    ap.add_argument("--text", default="", help="直接用这句话，不加载模型")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="tts_out")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    pairs: list[tuple[str, float | None]] = []
    if args.text:
        pairs = [(args.text, None)]
    elif args.pred:
        rows = read_jsonl(args.pred)[: args.limit or None]
        pairs = [(r["hyp"], None) for r in rows]
    elif args.ckpt:
        pairs = from_ckpt(args.ckpt, args.data, args.split, args.limit, args.device)
    else:
        raise SystemExit("需要 --ckpt / --pred / --text 之一")

    job = TTSJob(meta={"source": args.ckpt or args.pred or "text", "split": args.split})
    for i, (text, conf) in enumerate(pairs):
        job.add(text, sent_idx=i, conf=conf)

    out = Path(args.out)
    job.save(out / "job.json")
    job.save_plain(out / "input.txt")
    n_chars = sum(len(s["text"]) for s in job.segments)
    print(f"[写出] {out/'job.json'}（{len(job.segments)} 段，{n_chars} 字）")
    print(f"[写出] {out/'input.txt'}（最小对接：对方 play_tts.py 直接读）")
    for s in job.segments[:5]:
        print(f"   {s['id']}  [{len(s['text']):2d}字] {s['text']}")
    print("\n下一步（在装了 piper-tts 的那台机器 / conda 环境里）：")
    print(f"   python tts_bridge.py --job {out/'job.json'} --out output/tts")


if __name__ == "__main__":
    main()
