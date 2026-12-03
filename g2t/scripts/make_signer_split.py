"""构造"按手语者切分"的 dev/test，防止同一手语者泄漏。

为什么必须这样做：
  CSL-Daily（Zhou et al., CVPR 2021）官方 train/dev/test 划分**不是严格按手语者切的**
  （10 位手语者在各集合中都会出现，已有研究需要自己构造 signer fold：
  https://arxiv.org/html/2609.07965v1 ）。开题报告 §6.4 要求"验证集按手语者切分"，
  所以要么用本脚本从 train 里切出 2 位手语者当 dev-signer，要么在论文里明确说明
  "采用官方划分，未做 signer-disjoint"，二选一，不能含糊。

用法：
  python scripts/make_signer_split.py --data data/csl_g2t --holdout P0008,P0009
  # -> data/csl_g2t/train_signer.jsonl / dev_signer.jsonl
  # 训练时报两个数：官方 dev（与论文可比） 和 dev_signer（泛化更诚实）

  训练：
  python -m g2t.train --data data/csl_g2t --save runs/signer \\
      --train-file train_signer.jsonl --dev-file dev_signer.jsonl   # 需 train.py 支持
  或者直接把目录里的 train.jsonl/dev.jsonl 替换掉（脚本支持 --overwrite）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from g2t.data import check_signer_leak, health_report, read_jsonl, write_jsonl  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/csl_g2t")
    ap.add_argument("--holdout", default="", help="逗号分隔的手语者，如 P0008,P0009")
    ap.add_argument("--n-holdout", type=int, default=2, help="未指定 --holdout 时按人数比例自动挑")
    ap.add_argument("--overwrite", action="store_true", help="直接覆盖 train.jsonl/dev.jsonl（先备份）")
    args = ap.parse_args()

    root = Path(args.data)
    train = read_jsonl(root / "train.jsonl")
    dev = read_jsonl(root / "dev.jsonl")
    by_signer: dict[str, int] = {}
    for r in train:
        by_signer[r.get("signer", "?")] = by_signer.get(r.get("signer", "?"), 0) + 1
    print("[手语者分布] train:", dict(sorted(by_signer.items())))

    if args.holdout:
        held = [s.strip() for s in args.holdout.split(",") if s.strip()]
    else:
        # 取样本数最接近 1/n 的若干人，保证 dev_signer 占比接近 10%
        target = sum(by_signer.values()) * 0.1
        held = [s for s, _ in sorted(by_signer.items(), key=lambda kv: abs(kv[1] - target))[: args.n_holdout]]

    tr = [r for r in train if r.get("signer") not in held]
    dv = [r for r in train if r.get("signer") in held]
    print(f"[切分] holdout={held}  train_signer {len(tr)}  dev_signer {len(dv)}")
    print("[体检] train_signer", health_report(tr, "train_signer"))
    print("[体检] dev_signer  ", health_report(dv, "dev_signer"))
    print("[泄漏]", check_signer_leak(tr, dv, []))

    write_jsonl(root / "train_signer.jsonl", tr)
    write_jsonl(root / "dev_signer.jsonl", dv)
    print(f"[写出] {root/'train_signer.jsonl'} / {root/'dev_signer.jsonl'}")

    if args.overwrite:
        (root / "train.jsonl").replace(root / "train_official.bak.jsonl")
        (root / "dev.jsonl").replace(root / "dev_official.bak.jsonl")
        write_jsonl(root / "train.jsonl", tr)
        write_jsonl(root / "dev.jsonl", dv)
        print("[覆盖] 已备份为 train_official.bak.jsonl / dev_official.bak.jsonl")
        print("       注意：此后 dev 数字与论文表格不再可比，论文里要写清楚。")

    (root / "signer_split.json").write_text(
        json.dumps({"holdout": held, "n_train": len(tr), "n_dev": len(dv),
                    "official_dev_kept": len(dev)}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
