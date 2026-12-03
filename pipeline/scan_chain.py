"""扫描「手语 → gloss → 句子」整条链，按端到端质量给片段排序。

为什么需要它：showcase 要展示的是真实链路，但两段模型各有误差，
盲选片段会出现「识别全对、翻译离谱」或反过来的情况。这里一次跑完
SLR + G2T，用两个独立指标打分，再从结果里按错误类型挑片。

  python pipeline/scan_chain.py --limit 60 --out scan_chain.csv
  python pipeline/scan_chain.py --all-dev --limit 300
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

SUITE = Path(__file__).resolve().parent.parent
SLR, G2T_ROOT = SUITE / "slr", SUITE / "g2t"
ROOT = SLR
sys.path.insert(0, str(SLR))
sys.path.insert(0, str(SLR / "tools"))
sys.path.insert(0, str(G2T_ROOT))

import csl_demo as D  # noqa: E402
from signflow.ctc import ctc_greedy_decode, edit_distance, load_ctc  # noqa: E402
from signflow.normalize import normalize_sequence  # noqa: E402

CSL = D.CSL


def char_dist(a: str, b: str) -> int:
    """字符级编辑距离（中文按字算，够用来给句子排序）。"""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="")
    ap.add_argument("--plan", default="plan_full.json")
    ap.add_argument("--pose", default=str(SLR / "data" / "csl" / "pose_full"))
    ap.add_argument("--videos", default=str(SLR / "data" / "csl" / "videos"))
    ap.add_argument("--pred", default="", help="已有 SLR 结果 jsonl（cid/hyp），跳过推理")
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--all-dev", action="store_true", help="扫 dev 全集（1077）而不是 60 候选中")
    ap.add_argument("--out", default="scan_chain.csv")
    ap.add_argument("--g2t-ckpt", default=str(G2T_ROOT / "model" / "best.pt"))
    ap.add_argument("--beam", type=int, default=4)
    args = ap.parse_args()

    args.weights = D.resolve_weights(args.weights, ("csl_full.pt", "csl_kw.pt"))
    plan = json.loads((CSL / args.plan).read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in plan["train"] + plan["dev"] + plan.get("test", [])}
    pool = plan["dev"] if args.all_dev else [{"id": c} for c in plan["demo_candidates"]]
    ids = [r["id"] for r in pool][: args.limit]

    pose_dir, vid_dir = Path(args.pose), Path(args.videos)
    ids = [c for c in ids if (pose_dir / f"{c}.npz").exists() and (vid_dir / f"{c}.mp4").exists()]
    print(f"候选 {len(ids)} 段（有 npz + mp4）")

    model, bank, meta = load_ctc(args.weights)
    FPS_OUT = float(meta.get("fps", 15.0))

    from g2t.stream import make_translator
    tr, g2t_ck = make_translator(args.g2t_ckpt, device="cpu")
    print(f"SLR 词表 {len(bank.vocab)} · G2T ep{g2t_ck.get('meta', {}).get('epoch')}")

    rows, t0 = [], time.time()
    for k, cid in enumerate(ids, 1):
        kps = np.load(pose_dir / f"{cid}.npz")["kps"].astype(np.float32)
        probs = D.streaming_probs(model, D.torch_tensor(normalize_sequence(kps)))
        ev = [e for e in ctc_greedy_decode(probs, bank, FPS_OUT) if not e["is_other"]]
        hyp = [e["gloss"] for e in ev]
        ref_gloss = by_id[cid]["gloss"]
        ref_text = by_id[cid]["text"]

        known = [g for g in ref_gloss if g in bank.index]
        err = edit_distance(known, hyp)

        items = [{"gloss": e["gloss"], "conf": float(e["conf"]),
                  "dur": max(0.05, e["end"] - e["start"])} for e in ev]
        sent = tr(items, args.beam) if items else ""
        cd = char_dist(sent, ref_text)
        rows.append({
            "cid": cid, "n_ref": len(known), "err": err,
            "hyp": " ".join(hyp), "ref_gloss": " ".join(ref_gloss),
            "sent": sent, "ref_text": ref_text,
            "char_dist": cd, "char_rate": round(cd / max(len(ref_text), 1), 3),
            "same": int(sent.strip("。？！") == ref_text.strip("。？！")),
        })
        if k % 10 == 0 or k == len(ids):
            print(f"  {k}/{len(ids)}  {time.time() - t0:.0f}s", flush=True)

    with open(args.out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    perfect = [r for r in rows if r["err"] == 0]
    both = [r for r in rows if r["err"] == 0 and r["char_rate"] <= 0.25]
    print(f"\n[汇总] {len(rows)} 段 · 识别全对 {len(perfect)} 段 "
          f"· 识别全对且句子接近参考(字符错误<=25%) {len(both)} 段")
    print("\n端到端最好的 12 段：")
    for r in sorted(rows, key=lambda x: (x["err"], x["char_rate"]))[:12]:
        print(f"  err={r['err']}/{r['n_ref']} char={r['char_rate']:.2f} {r['cid']}")
        print(f"     gloss : {r['hyp']}")
        print(f"     句子  : {r['sent']}")
        print(f"     参考  : {r['ref_text']}")
    print(f"\n[写出] {args.out}")


if __name__ == "__main__":
    main()
