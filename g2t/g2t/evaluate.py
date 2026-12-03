"""正式评测：在 dev/test 上跑 beam search，输出可写进论文的数字与失败案例。

它和 train.py 里的 dev 评估有三点不同，这三点决定了数字能不能用：
  1) beam search（宽度 4）而不是 greedy——论文里报的都是 beam 结果；
  2) 报 BLEU-1~4 / chrF / ROUGE-L 全部指标 + bootstrap 95% 置信区间；
  3) 输出 predictions.jsonl 和最差样例，方便做"错误归因"（报告 §4.2.5 要求）。

用法：
  python -m g2t.evaluate --ckpt runs/e3_mix/best.pt --data data/csl_g2t --split test --beam 4
  # E1：把 SLR 真实输出当输入（records 里需要有 slr_gloss 字段）
  python -m g2t.evaluate --ckpt runs/e3_mix/best.pt --data data/csl_g2t --split dev \\
      --src-key slr_gloss --tag with_slr_noise
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from .data import (TGT_BOS, TGT_EOS, TGT_PAD, GlossTextDataset, collate, normalize_text,
                   read_jsonl, Vocab)
from .decode import DecodeCfg, decode_batch
from .metrics import full_report, sent_bleu
from .model import GlossTextTransformer, ModelCfg


def load_ckpt(path: str | Path, device: torch.device):
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    cfg = ModelCfg(**ck["cfg"])
    model = GlossTextTransformer(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    src_vocab = Vocab(ck["vocab_src"], ["<pad>", "<unk>"])
    tgt_vocab = Vocab(ck["vocab_tgt"], ["<pad>", "<bos>", "<eos>", "<unk>"])
    return model, cfg, src_vocab, tgt_vocab, ck


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="data/csl_g2t")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--src-key", default="gloss", choices=["gloss", "slr_gloss"],
                    help="用人工 gloss 还是 SLR 真实输出当输入")
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--len-pen", type=float, default=1.0)
    ap.add_argument("--no-repeat-ngram", type=int, default=3)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8, help="greedy 时的批大小；beam>1 时逐句")
    ap.add_argument("--tag", default="eval")
    ap.add_argument("--out", default="")
    ap.add_argument("--errors", type=int, default=15)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    model, cfg, src_vocab, tgt_vocab, ck = load_ckpt(args.ckpt, device)
    records = read_jsonl(Path(args.data) / f"{args.split}.jsonl")
    if args.limit:
        records = records[: args.limit]

    if args.src_key == "slr_gloss":
        usable = [r for r in records if r.get("slr_gloss")]
        if not usable:
            raise SystemExit(f"{args.split}.jsonl 里没有 slr_gloss 字段；"
                             "先用 scripts/make_slr_noisy_corpus.py 生成。")
        for r in usable:
            r["_human_gloss"] = r["gloss"]
            r["gloss"] = r["slr_gloss"]
            r["conf"] = r.get("slr_conf", [])
            r["dur"] = r.get("slr_dur", [])
        records = usable
        print(f"[输入] 使用 SLR 真实输出 {len(records)} 条（{args.src_key}）")

    dur_stats = tuple(ck.get("dur_stats", (0.45, 0.2)))
    ds = GlossTextDataset(records, src_vocab, tgt_vocab, unit="word", training=False,
                          dur_stats=dur_stats)  # type: ignore[arg-type]
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=False, collate_fn=collate)

    dcfg = DecodeCfg(beam=args.beam, max_len=args.max_len, len_pen=args.len_pen,
                     no_repeat_ngram=args.no_repeat_ngram)
    hyps, refs, lat = [], [], []
    t_all = time.time()
    with torch.no_grad():
        for src, src_len, conf, dur, _, _ in dl:
            t0 = time.perf_counter()
            ids = decode_batch(model, src.to(device), src_len.to(device), conf.to(device),
                               dur.to(device), TGT_BOS, TGT_EOS, dcfg, TGT_PAD)
            lat.append((time.perf_counter() - t0) / max(len(ids), 1))
            for seq in ids:
                hyps.append("".join(tgt_vocab.itos[i] for i in seq if i >= 4 or i in (TGT_BOS, TGT_EOS)))
    refs = [normalize_text(r["text"]) for r in records]
    assert len(hyps) == len(refs), f"预测 {len(hyps)} 条 vs 参考 {len(refs)} 条"

    rep = full_report(hyps, refs, ci=True)
    lat.sort()
    p50 = lat[len(lat) // 2] * 1000
    p95 = lat[min(len(lat) - 1, int(0.95 * len(lat)))] * 1000
    rep.update({"split": args.split, "src_key": args.src_key, "beam": args.beam,
                "len_pen": args.len_pen, "no_repeat_ngram": args.no_repeat_ngram,
                "ckpt": str(args.ckpt), "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
                "latency_ms_p50": round(p50, 1), "latency_ms_p95": round(p95, 1),
                "device": str(device), "total_sec": round(time.time() - t_all, 1)})

    print("\n===== 结果 =====")
    for k in ("split", "src_key", "beam", "BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "BLEU-4_95CI",
              "chrF", "ROUGE-L", "len_ratio", "sacreBLEU", "latency_ms_p50", "latency_ms_p95", "n"):
        if k in rep:
            print(f"  {k:>14}: {rep[k]}")
    if "sacreBLEU_signature" in rep:
        print(f"  {'signature':>14}: {rep['sacreBLEU_signature']}")

    # 失败案例：句级 BLEU 最低的，按"漏译/多译/改写"分类给人看的
    scored = []
    for r, h in zip(records, hyps):
        s = sent_bleu(h, r["text"])
        scored.append({"id": r.get("id", ""), "src": " ".join(r["gloss"]), "hyp": h,
                       "ref": r["text"], "sent_bleu": s,
                       "len": [len(h), len(r["text"])]})
    scored.sort(key=lambda x: x["sent_bleu"])
    worst = scored[: args.errors]
    print("\n===== 最差样例（错误归因用）=====")
    for w in worst:
        print(f"  [{w['sent_bleu']:5.1f}] {w['id']}\n      src  {' '.join(w['src'].split()[:14])}"
              f"\n      hyp  {w['hyp']}\n      ref  {w['ref']}")

    out = Path(args.out) if args.out else Path(args.ckpt).parent / f"eval_{args.split}_{args.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"metrics": rep, "worst": worst}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    pred_path = out.with_suffix(".pred.jsonl")
    with open(pred_path, "w", encoding="utf-8") as f:
        for r, h, sc in zip(records, hyps, scored):
            f.write(json.dumps({"id": r.get("id", ""), "hyp": h, "ref": r["text"],
                                "sent_bleu": sc["sent_bleu"]}, ensure_ascii=False) + "\n")
    print(f"\n[写出] {out}\n[写出] {pred_path}")


if __name__ == "__main__":
    main()
