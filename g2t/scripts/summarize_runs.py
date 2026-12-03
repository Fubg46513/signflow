"""扫描 runs/ 下所有评测结果，生成论文用的汇总表（markdown + csv）。

    python scripts/summarize_runs.py --root runs --out runs/summary.md

它认这种目录约定：runs/matrix/e3_s1 → 组 e3、seed 1。
所以用 scripts/run_matrix.py 跑出来的实验会被自动分组、自动算均值±标准差。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from g2t.report import aggregate, collect_runs, to_markdown  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs")
    ap.add_argument("--out", default="runs/summary.md")
    ap.add_argument("--show", action="store_true", help="在终端里也打印出来")
    args = ap.parse_args()

    rows = collect_runs(args.root)
    if not rows:
        raise SystemExit(f"{args.root} 下没有找到 eval_*.json（先跑 g2t.evaluate）")
    aggs = aggregate(rows)
    md = to_markdown(rows, aggs)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    print(f"[写出] {out}（{len(rows)} 条评测，{len(aggs)} 个组）")
    if args.show:
        print(md)


if __name__ == "__main__":
    main()
