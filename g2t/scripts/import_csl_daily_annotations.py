"""从 SLRT 仓库的 CSL-Daily 标注文件导入 gloss–句子平行语料（本项目的数据入口）。

背景：CSL-Daily 本体（视频/骨架）要在 USTC 签协议申请，但**标注**（name / signer /
gloss / text）在公开仓库 FangyunWei/SLRT 里就有，三个文件是 gzip 压缩的 pickle：

    TwoStreamNetwork/data/csl-daily/csl-daily.train   18,401 条
    TwoStreamNetwork/data/csl-daily/csl-daily.dev      1,077 条
    TwoStreamNetwork/data/csl-daily/csl-daily.test     1,176 条

每条记录字段：name, signer(整数 0~9), gloss(空格分隔字符串), text(中文句子),
sign(帧级 tensor), num_frames。

本脚本只做一件事：转成 `g2t/data.py` 约定的 jsonl（id/signer/gloss/text），并给出体检表。
**不做**数字转汉字、标点规范化——那些在 Dataset 加载时按需做，保证原始文件可追溯。

用法：
    python scripts/import_csl_daily_annotations.py --src csl_ann --out data/csl_g2t \
        --slr-vocab data/demo60/slr_vocab.json

    # src 目录下放 train.raw / dev.raw / test.raw（就是上面三个文件，保持原样即可）

注意：
  * 需要 torch（pickle 里含 tensor）；在容器里跑没问题。
  * 学术使用请同时向 USTC 申请 CSL-Daily 正式授权，并在论文里引用
    Zhou et al., CVPR 2021（Sign Back-Translation）。
"""

from __future__ import annotations

import argparse
import gzip
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from g2t.data import check_signer_leak, health_report, write_jsonl  # noqa: E402


def load_split(path: Path) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"找不到 {path}")
    with gzip.open(path, "rb") as f:
        raw = pickle.load(f)  # noqa: S301 - 学术公开标注文件，本地可信
    rows = []
    for d in raw:
        gloss = str(d.get("gloss", "")).split()
        text = str(d.get("text", "")).strip()
        if not gloss or not text:
            continue
        signer = d.get("signer", -1)
        rows.append({
            "id": str(d.get("name", "")),
            "signer": f"P{int(signer):04d}" if isinstance(signer, int) and signer >= 0 else "",
            "gloss": gloss,
            "text": text,
            "n_frames": int(d.get("num_frames", 0) or 0),
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="csl_ann", help="含 train.raw/dev.raw/test.raw 的目录")
    ap.add_argument("--out", default="data/csl_g2t")
    ap.add_argument("--slr-vocab", default="", help="识别器的 2000 词表 json（可选，用于算 OOV）")
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    splits = {}
    for name in ("train", "dev", "test"):
        p = src / f"{name}.raw"
        if p.exists():
            splits[name] = load_split(p)
            print(f"[读取] {p}  {len(splits[name])} 条")

    if not splits:
        raise SystemExit(f"{src} 下没有 train.raw / dev.raw / test.raw")

    out.mkdir(parents=True, exist_ok=True)
    meta: dict = {"source": str(src), "splits": {}, "signer_leak": {}}

    for name, rows in splits.items():
        write_jsonl(out / f"{name}.jsonl", rows)
        rep = health_report(rows, name)
        meta["splits"][name] = rep
        print(f"[写出] {out/(name + '.jsonl')}  {len(rows)} 条  "
              f"gloss 均长 {rep['gloss_len_mean']}  译文均长 {rep['text_len_mean']} 字  "
              f"手语者 {rep['n_signers']} 人")

    meta["signer_leak"] = check_signer_leak(splits.get("train", []), splits.get("dev", []),
                                            splits.get("test", []))
    print(f"[泄漏检查] {meta['signer_leak']}")

    # gloss 词表规模 + 与识别器词表的交集（决定 <unk> 有多少）
    train_gloss = {g for r in splits.get("train", []) for g in r["gloss"]}
    meta["gloss_vocab_train"] = len(train_gloss)
    print(f"[词表] 训练集 gloss 去重 {len(train_gloss)} 个")
    if args.slr_vocab and Path(args.slr_vocab).exists():
        slr = set(json.loads(Path(args.slr_vocab).read_text(encoding="utf-8")))
        meta["slr_vocab_size"] = len(slr)
        meta["train_gloss_in_slr_vocab"] = len(train_gloss & slr)
        unseen = train_gloss - slr
        meta["train_gloss_not_in_slr_vocab"] = sorted(unseen)[:100]
        print(f"[对齐] 识别器词表 {len(slr)} 词，训练集 gloss 命中 {len(train_gloss & slr)} 个，"
              f"不在词表里的有 {len(unseen)} 个（训练时是 <unk>）")
        if unseen:
            print("        例如：" + " ".join(sorted(unseen)[:15]))

    # 每个手语者多少条（判断能不能做 signer-disjoint 切分）
    dist = {k: dict(sorted(Counter(r["signer"] for r in v).items())) for k, v in splits.items()}
    meta["signer_counts"] = dist
    print("[手语者分布]")
    for k, v in dist.items():
        print(f"  {k}: {v}")

    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[写出] {out/'meta.json'}")
    print("\n下一步：")
    print(f"  python -m g2t.train --data {out} --save runs/e1_clean --epochs 60 --noise none --amp")


if __name__ == "__main__":
    main()
