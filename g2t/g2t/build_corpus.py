"""把各种来源的 gloss–句子平行语料整理成统一的 jsonl（见 data.py 的契约）。

为什么必须先做这一步：开题报告 §8.1 说"先使用公开语料"，但公开语料给的
是视频目录 + 每段的标注文件；seq2seq 只需要 (gloss, text, signer)。把这两件事
解耦后，你**不需要 30GB 的视频**就能开始训练——只需要标注文本。

支持三种输入（按你实际拿到的素材选一个）：

  A. plan.json（和 demo 包同一个格式，含 train/dev/test 列表 + vocab）
     python -m g2t.build_corpus --plan C:/path/to/plan.json --out data/csl_g2t

  B. CSL-Daily 原始标注目录（每个片段一个 txt：第一行 gloss，第二行中文）
     python -m g2t.build_corpus --annotations C:/path/to/annotations --split-file C:/path/to/train.txt

  C. 通用 TSV：id<TAB>signer<TAB>gloss(空格分隔)<TAB>text
     python -m g2t.build_corpus --tsv my_pairs.train.tsv --out data/csl_g2t --split train

输出：
  data/csl_g2t/train.jsonl, dev.jsonl, test.jsonl
  data/csl_g2t/meta.json   —— 数据体检表（句子数、词表、长度分布、说话人泄漏检查）
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .data import (check_signer_leak, health_report, normalize_gloss_token, normalize_text,
                   read_jsonl, write_jsonl)

SIGNER_RE = re.compile(r"(P\d{4})")


def from_plan(plan_path: str | Path) -> dict[str, list[dict]]:
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    out: dict[str, list[dict]] = {}
    for split in ("train", "dev", "test"):
        rows = []
        for r in plan.get(split, []) or []:
            gloss = r.get("gloss") or []
            text = r.get("text") or ""
            if not gloss or not str(text).strip():
                continue
            rows.append({"id": r.get("id", ""), "signer": r.get("signer", ""),
                         "gloss": list(gloss), "text": text,
                         "conf": r.get("conf", []), "dur": r.get("dur", [])})
        out[split] = rows
    out["_vocab"] = plan.get("vocab") or []
    return out


def parse_annotation_file(path: Path) -> tuple[list[str], str]:
    """CSL-Daily 风格：一个片段一个 txt。容忍几种常见排版。"""
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    if len(lines) < 2:
        return [], ""
    gloss_line, text_line = lines[0], lines[1]
    for pref in ("gloss:", "gloss：", "Gloss:"):
        if gloss_line.startswith(pref):
            gloss_line = gloss_line[len(pref):].strip()
    for pref in ("text:", "text：", "sentence:", "translation:"):
        if text_line.lower().startswith(pref):
            text_line = text_line[len(pref):].strip()
    # gloss 可能用空格、竖线或制表符分隔
    tokens = [t for t in re.split(r"[\s|/]+", gloss_line) if t]
    return tokens, text_line


def from_annotations(ann_dir: str | Path, ids: list[str] | None = None,
                     split: str = "train") -> list[dict]:
    root = Path(ann_dir)
    rows: list[dict] = []
    files = sorted(root.rglob("*.txt"))
    if ids:
        want = set(ids)
        files = [f for f in files if f.stem in want]
    skipped = 0
    for f in files:
        gloss, text = parse_annotation_file(f)
        if not gloss or not text:
            skipped += 1
            continue
        m = SIGNER_RE.search(f.stem) or SIGNER_RE.search(str(f.parent))
        rows.append({"id": f.stem, "signer": m.group(1) if m else "",
                     "gloss": gloss, "text": text})
    print(f"[标注] {root}: 读到 {len(rows)} 条（跳过 {skipped} 条空/异常文件）")
    return rows


def from_tsv(path: str | Path) -> list[dict]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 4:
            raise SystemExit(f"TSV 需要 4 列（id/signer/gloss/text），这一行只有 {len(parts)} 列：{line[:80]}")
        rid, signer, gloss, text = parts[0], parts[1], parts[2], parts[3]
        rows.append({"id": rid.strip(), "signer": signer.strip(),
                     "gloss": [g for g in gloss.split() if g], "text": text.strip()})
    return rows


def clean(rows: list[dict], digits: bool = True, min_len: int = 2, max_gloss: int = 60,
          max_text: int = 120) -> list[dict]:
    out, dropped = [], {"empty": 0, "too_long": 0, "too_short": 0}
    seen = set()
    for r in rows:
        gloss = [normalize_gloss_token(g, digits) for g in r["gloss"] if str(g).strip()]
        text = normalize_text(r["text"])
        if not gloss or not text:
            dropped["empty"] += 1
            continue
        if len(gloss) > max_gloss or len(text) > max_text:
            dropped["too_long"] += 1
            continue
        if len(text) < min_len:
            dropped["too_short"] += 1
            continue
        key = (r["id"], text)
        if key in seen:
            continue
        seen.add(key)
        out.append({"id": r.get("id", ""), "signer": r.get("signer", ""), "gloss": gloss,
                    "text": text,
                    **({"conf": r["conf"]} if r.get("conf") else {}),
                    **({"dur": r["dur"]} if r.get("dur") else {})})
    if any(dropped.values()):
        print(f"[清洗] 丢弃 {dropped}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default="")
    ap.add_argument("--annotations", default="")
    ap.add_argument("--split-file", default="", help="包含片段 id 列表（每行一个）的文件")
    ap.add_argument("--tsv", default="")
    ap.add_argument("--split", default="train", help="--tsv/--annotations 时的 split 名")
    ap.add_argument("--out", default="data/csl_g2t")
    ap.add_argument("--no-digits", action="store_true", help="不把 gloss 里的阿拉伯数字转成汉字")
    ap.add_argument("--overfit-from-dev", action="store_true",
                    help="把 dev 复制成 train（只用于 60 条过拟合自检）")
    ap.add_argument("--dry-run", action="store_true", help="只打印前 5 条，不写文件")
    args = ap.parse_args()

    out = Path(args.out)
    if args.plan:
        data = from_plan(args.plan)
        for split in ("train", "dev", "test"):
            print(f"[plan] {split}: {len(data.get(split, []))} 条")
        if not data.get("train") and data.get("dev") and args.overfit_from_dev:
            data["train"] = list(data["dev"])
            print("[plan] train 为空 -> 用 dev 复制成 train（仅用于过拟合自检，不要写进论文）")
        elif not data.get("train"):
            print("[警告] train 为空！你只有 demo 计划文件。"
                  "正式训练需要完整 plan.json / CSL-Daily 标注（见 docs/GUIDE 第 2 节）。")
        splits = {k: v for k, v in data.items() if not k.startswith("_")}
        vocab = data.get("_vocab", [])
    elif args.annotations:
        ids = None
        if args.split_file:
            ids = [ln.strip() for ln in Path(args.split_file).read_text(encoding="utf-8").splitlines() if ln.strip()]
        splits = {args.split: from_annotations(args.annotations, ids, args.split)}
        vocab = []
    elif args.tsv:
        splits = {args.split: from_tsv(args.tsv)}
        vocab = []
    else:
        raise SystemExit("需要 --plan / --annotations / --tsv 之一")

    splits = {k: clean(v, digits=not args.no_digits) for k, v in splits.items() if v}
    for split, rows in splits.items():
        print(f"[{split}] {health_report(rows, split)}")
        for r in rows[:5]:
            print("   ", r["id"], "|", " ".join(r["gloss"][:12]), "=>", r["text"])

    leak = check_signer_leak(splits.get("train", []), splits.get("dev", []), splits.get("test", []))
    print(f"[泄漏检查] {leak}")
    if leak["train∩dev"]:
        print("[警告] train 与 dev 共享手语者，dev 分数会虚高（报告 §6.4 明确禁止）")

    meta = {"splits": {k: health_report(v, k) for k, v in splits.items()},
            "signer_leak": leak,
            "n_gloss_vocab": len({g for v in splits.values() for r in v for g in r["gloss"]}),
            "provided_vocab": len(vocab),
            "source": {"plan": args.plan, "annotations": args.annotations, "tsv": args.tsv}}

    if args.dry_run:
        print("[dry-run] 不写文件")
        return
    out.mkdir(parents=True, exist_ok=True)
    for split, rows in splits.items():
        write_jsonl(out / f"{split}.jsonl", rows)
        print(f"[写出] {out / (split + '.jsonl')}  {len(rows)} 条")
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    if vocab:
        (out / "slr_vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
        print(f"[写出] {out / 'slr_vocab.json'}  SLR 词表 {len(vocab)} 词（可选，用于对齐 OOV 统计）")


if __name__ == "__main__":
    main()
