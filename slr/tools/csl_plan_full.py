"""生成全量 gloss 的训练 plan（CSL-Daily 完整 2000 词表）。

和 csl_prepare.py select 的区别：
    select 只挑 2400 条短句 + 80 词表，是为了在本机 CPU 上做演示；
    这个脚本不挑样本、不截断，直接把官方 train/dev 全量转成训练用的 plan.json。

用法：
    python tools/csl_plan_full.py                          # 全量 2000 词
    python tools/csl_plan_full.py --vocab 500              # 只保留高频 500 词
    python tools/csl_plan_full.py --max-frames 0           # 不按帧数过滤（默认 0 = 全保留）
    python tools/csl_plan_full.py --require-pose           # 只保留已提好关键点的样本
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSL = ROOT / "data" / "csl"
ANNO = CSL / "annotations.csv"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--anno", default=str(ANNO))
    ap.add_argument("--out", default="plan_full.json")
    ap.add_argument("--vocab", type=int, default=2000, help="词表大小，2000 即全量；0 表示用全部去重 gloss")
    ap.add_argument("--vocab-file", default="", help="从固定词表文件读（每行一个 gloss，行号即 id），保证可复现")
    ap.add_argument("--dump-vocab", default="", help="把词表 + 频次写到该路径（.csv 带频次，.txt 纯词表）")
    ap.add_argument("--exclude-digits", action="store_true", help="剔除纯数字 gloss（手语数字手形相近）")
    ap.add_argument("--max-frames", type=int, default=0, help=">0 时丢弃超长样本，0 表示不丢")
    ap.add_argument("--require-pose", action="store_true", help="只保留已提好关键点的样本")
    ap.add_argument("--other", action="store_true", help="保留 <other> 类（默认不保留）")
    args = ap.parse_args()

    rows = list(csv.DictReader(Path(args.anno).open(encoding="utf-8")))
    # 频次只统计 train：dev/test 的 gloss 不能参与词表构建，否则等于把验证集信息漏进词表
    f_tr = Counter(g for r in rows if r["split"] == "train" for g in r["gloss"].split())
    f_all = Counter(g for r in rows for g in r["gloss"].split())

    if args.vocab_file:
        vp = Path(args.vocab_file)
        if vp.suffix.lower() == ".csv":
            # 支持本脚本 --dump-vocab 产出的 id,gloss,... 表
            with vp.open(encoding="utf-8") as f:
                rd = csv.reader(f)
                head = next(rd, [])
                col = head.index("gloss") if "gloss" in head else 1
                vocab = [row[col].strip() for row in rd if len(row) > col and row[col].strip()]
        else:
            vocab = [w.strip() for w in vp.read_text(encoding="utf-8").splitlines() if w.strip()]
        print(f"[词表] 从 {vp} 载入 {len(vocab)} 词")
    else:
        items = list(f_tr.items())
        if args.exclude_digits:
            items = [(w, c) for w, c in items if not w.isdigit()]
        # 排序必须确定性：词频降序，同频按 Unicode 码位升序，否则每次跑出来的 id 都不一样
        items.sort(key=lambda kv: (-kv[1], kv[0]))
        n = len(items) if args.vocab <= 0 else args.vocab
        vocab = [w for w, _ in items[:n]]

    posed = {f.stem for f in (CSL / "pose").glob("*.npz")} if args.require_pose else None

    def keep(r: dict) -> bool:
        if args.max_frames and int(r["n_frames"]) > args.max_frames:
            return False
        if posed is not None and r["id"] not in posed:
            return False
        return True

    def pack(r: dict) -> dict:
        return {
            "id": r["id"],
            "split": r["split"],
            "text": r["text"],
            "gloss": r["gloss"].split(),
            "signer": r["signer"],
            "n_frames": int(r["n_frames"]),
            "fps": float(r["fps"]),
            "video": r["video_file"],
        }

    train = [pack(r) for r in rows if r["split"] == "train" and keep(r)]
    dev = [pack(r) for r in rows if r["split"] == "dev" and keep(r)]
    test = [pack(r) for r in rows if r["split"] == "test" and keep(r)]

    # 演示候选：dev 里长度适中、且整句词都在词表内的
    V = set(vocab)
    demo = [d["id"] for d in dev
            if 3 <= len(d["gloss"]) <= 8 and all(g in V for g in d["gloss"])]

    rng = random.Random(20261129)
    rng.shuffle(demo)

    plan = {
        "vocab": vocab,
        "other": "<other>" if args.other else None,
        "train": train,
        "dev": dev,
        "test": test,
        "demo_candidates": demo[:60],
    }
    (CSL / args.out).write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")

    n_inst = sum(len(t["gloss"]) for t in train)
    cover = sum(1 for t in train for g in t["gloss"] if g in V) / max(n_inst, 1) * 100
    print(f"词表 {len(vocab)} 词（训练实例覆盖 {cover:.1f}%）")
    print(f"train {len(train)} / dev {len(dev)} / test {len(test)}   "
          f"平均 {n_inst / max(len(train), 1):.2f} 词，共 {n_inst} 词实例")

    # dev/test 里有多少真词落在词表外：这个数直接决定 WER 的下限
    for name, split in (("dev", dev), ("test", test)):
        tot = sum(len(d["gloss"]) for d in split)
        oov = sum(1 for d in split for g in d["gloss"] if g not in V)
        print(f"  {name}: {tot} 词实例，词表外 {oov} ({oov / max(tot, 1) * 100:.2f}%)")

    print(f"类别数 = {len(vocab) + (1 if args.other else 0)} + 1(blank)")
    print(f"演示候选 {len(plan['demo_candidates'])} 条")
    print(f"写出 -> {CSL / args.out}")

    if args.dump_vocab:
        dst = Path(args.dump_vocab)
        if dst.suffix.lower() == ".txt":
            dst.write_text("\n".join(vocab) + "\n", encoding="utf-8")
        else:
            with dst.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "gloss", "freq_train", "freq_all", "n_chars"])
                for i, g in enumerate(vocab, 1):
                    w.writerow([i, g, f_tr.get(g, 0), f_all.get(g, 0), len(g)])
        print(f"词表写出 -> {dst}")


if __name__ == "__main__":
    main()
