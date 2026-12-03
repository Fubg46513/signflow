"""训练曲线：把 train_log.jsonl 画成论文能直接用的图（loss + dev BLEU-4）。

用法：
    python scripts/plot_training.py --runs runs/e1_clean runs/e3_mix --out runs/curves.png

中文标题在服务器上容易因为缺字体变方框，所以这里**故意用英文轴标签**，
图注文字你在论文里自己写中文即可。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(run_dir: Path) -> dict:
    rows = []
    log = run_dir / "train_log.jsonl"
    if not log.exists():
        raise SystemExit(f"找不到 {log}")
    for line in log.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return {"name": run_dir.name,
            "epoch": [r["epoch"] for r in rows],
            "train": [r.get("train_loss") for r in rows],
            "dev_ep": [r["epoch"] for r in rows if r.get("dev_bleu4") is not None],
            "dev_bleu": [r["dev_bleu4"] for r in rows if r.get("dev_bleu4") is not None],
            "dev_loss": [r.get("dev_loss") for r in rows if r.get("dev_loss") is not None]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="runs/curves.png")
    ap.add_argument("--dpi", type=int, default=150)
    args = ap.parse_args()

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # noqa: BLE001
        print(f"[跳过] 没有 matplotlib（{e}）。可以先 pip install matplotlib，或用 summary.md 里的数字。")
        return

    data = [load(Path(p)) for p in args.runs]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for d in data:
        axes[0].plot(d["epoch"], d["train"], label=f"{d['name']} train")
        axes[1].plot(d["dev_ep"], d["dev_bleu"], marker="o", ms=3, label=d["name"])
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("train loss")
    axes[0].set_title("Training loss")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("dev BLEU-4")
    axes[1].set_title("Dev BLEU-4 (greedy)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=args.dpi)
    print(f"[写出] {out}")
    for d in data:
        best = max(zip(d["dev_ep"], d["dev_bleu"]), default=(None, None))
        print(f"   {d['name']:>18}  best dev BLEU-4 {best[1]} @ ep{best[0]}")


if __name__ == "__main__":
    main()
