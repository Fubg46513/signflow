"""把 82 类任务改造成"关键词识别"任务：小词表、无 <other>。

为什么要这么改：
    82 类 + 每句平均 3.4 个标签，在 2399 段数据上 CTC 会退化成
    "吐一个词 + 一路 blank"（实测输出 1.15~1.9 词，参考 3.4 词）。
    把词表缩到 24 个高频词、并把句子里词表外的部分直接从标签里删掉，
    任务就变成"在这段手语里挑出我会的那几个词"，标签更短、类别更少，
    模型没有"偷懒"的空间，先把链路跑出能用的效果。

标签口径：
    原句 gloss 里属于词表的词，按顺序保留（相邻重复合并，CTC 的要求）。
    词表外的词不产生标签 —— 对应的时间段模型应当输出 blank，这是允许的。

用法：
    python tools/csl_kw.py --vocab 24
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSL = ROOT / "data" / "csl"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default=str(CSL / "plan.json"))
    ap.add_argument("--out", default=str(CSL / "plan_kw.json"))
    ap.add_argument("--vocab", type=int, default=24)
    ap.add_argument("--min-label", type=int, default=1)
    ap.add_argument("--demo-min", type=int, default=3)
    ap.add_argument("--no-other", action="store_true", help="不给词表外词留 <other> 出口")
    args = ap.parse_args()

    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    vocab = plan["vocab"][: args.vocab]
    V = set(vocab)

    def labels(rec: dict) -> list[str]:
        g = [w for w in rec["gloss"] if w in V]
        return [w for i, w in enumerate(g) if i == 0 or w != g[i - 1]]

    other = None if args.no_other else "<other>"
    out = {"vocab": vocab, "other": other, "train": [], "dev": [], "demo_candidates": []}
    for split in ("train", "dev"):
        kept = []
        for r in plan[split]:
            lab = labels(r)
            if len(lab) < args.min_label:
                continue
            kept.append({**r, "gloss": lab, "full_gloss": r["gloss"]})
        out[split] = kept
        print(f"{split}: {len(kept)}/{len(plan[split])} 段可用  "
              f"平均标签 {sum(len(r['gloss']) for r in kept)/max(len(kept),1):.2f}")

    # 演示候选：dev 里标签 >= demo-min 且时长适中的句子
    cand = [r for r in out["dev"] if len(r["gloss"]) >= args.demo_min]
    cand.sort(key=lambda r: abs(r["n_frames"] - 120))
    out["demo_candidates"] = [r["id"] for r in cand[:40]]

    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"词表 {len(vocab)}: {' '.join(vocab)}")
    print(f"演示候选 {len(out['demo_candidates'])} 条，前 5:")
    for r in cand[:5]:
        print(f"  {r['id']}  {r['text']}  ->  {' '.join(r['gloss'])}  ({r['n_frames']} 帧)")
    cnt = Counter(w for r in out["train"] for w in r["gloss"])
    print("标签分布:", cnt.most_common())


if __name__ == "__main__":
    main()
