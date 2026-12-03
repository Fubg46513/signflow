"""把 SLR（CTC）在**训练集**上的真实输出拼成"真实噪声"平行语料。

这是本项目抗噪训练的关键一步，也是开题报告 E1/E2 的实验基础：
  合成噪声只是"看起来像"识别错误，真实 CTC 输出的错误分布（连删、近义词替换、
  置信度分布）和合成的并不一样。用识别器在 18401 条训练段上跑一遍，
  得到 (hyp gloss, 参考句) 的配对，就白得一份**真实噪声**训练集。
  模型先在干净 gloss 上学会翻译，再用它微调，效果通常比只用合成噪声高 1~3 BLEU。

输入格式（任选，脚本自动识别）：
  a) csl_demo.py 直接产出的 out.json：{"clip": "...", "hyp": [{gloss,conf,start,end}], ...}
  b) JSONL：每行 {"id": "...", "hyp": [...]}，hyp 是事件数组
  c) JSONL：每行 {"id": "...", "slr_gloss": [...], "slr_conf": [...], "slr_dur": [...]}

用法：
  # 1) 先在识别端把 train 切片的 hyp 导出来（队友跑你自己的识别脚本即可）
  # 2) 拼接：
  python scripts/make_slr_noisy_corpus.py --data data/csl_g2t --hyps hyps/ \\
      --out data/csl_g2t/train_slr.jsonl

输出每行在原始字段上增加：
  slr_gloss / slr_conf / slr_dur   —— 给 seq2seq 当输入的"脏"版本
  gloss 保持人工标注不变           —— 用来算 WER、也用来做"干净对照"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from g2t.data import normalize_gloss_token, read_jsonl, write_jsonl  # noqa: E402


def edit_distance(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def load_hyps(paths: list[Path]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for p in paths:
        if p.is_dir():
            for f in sorted(p.glob("*.json")):
                d = json.loads(f.read_text(encoding="utf-8"))
                cid = d.get("clip") or d.get("id") or f.stem
                out[cid] = d
            for f in sorted(p.glob("*.jsonl")):
                for line in f.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        d = json.loads(line)
                        out[d.get("id") or d.get("clip")] = d
            continue
        if p.suffix == ".jsonl":
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    d = json.loads(line)
                    out[d.get("id") or d.get("clip")] = d
        else:
            d = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(d, list):
                for x in d:
                    out[x.get("id") or x.get("clip")] = x
            else:
                out[d.get("clip") or d.get("id") or p.stem] = d
    return out


def events_to_slr(d: dict) -> tuple[list[str], list[float], list[float]]:
    if "hyp" in d and isinstance(d["hyp"], list) and d["hyp"] and isinstance(d["hyp"][0], dict):
        toks, confs, durs = [], [], []
        for e in d["hyp"]:
            g = normalize_gloss_token(e.get("gloss", ""))
            if not g or g == "<other>":
                continue
            toks.append(g)
            confs.append(float(e.get("conf", 0.5)))
            durs.append(max(0.05, float(e.get("end", 0)) - float(e.get("start", 0))))
        return toks, confs, durs
    toks = [normalize_gloss_token(g) for g in d.get("slr_gloss", [])]
    confs = [float(c) for c in d.get("slr_conf", [])] or [0.5] * len(toks)
    durs = [float(x) for x in d.get("slr_dur", [])] or [0.45] * len(toks)
    return toks, confs, durs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/csl_g2t", help="含 train.jsonl 的目录")
    ap.add_argument("--split", default="train")
    ap.add_argument("--hyps", nargs="+", required=True, help="一个或多个 hyp 文件/目录")
    ap.add_argument("--out", default="")
    ap.add_argument("--min-coverage", type=float, default=0.3, help="低于该覆盖率就警告")
    args = ap.parse_args()

    root = Path(args.data)
    rows = read_jsonl(root / f"{args.split}.jsonl")
    by_id = {r.get("id"): r for r in rows}
    hyps = load_hyps([Path(x) for x in args.hyps])
    print(f"[输入] 语料 {len(rows)} 条，识别结果 {len(hyps)} 条")

    out, errs, total = [], 0, 0
    for rid, d in hyps.items():
        r = by_id.get(rid)
        if r is None:
            continue
        toks, confs, durs = events_to_slr(d)
        if not toks:
            continue
        rec = dict(r)
        rec["slr_gloss"], rec["slr_conf"], rec["slr_dur"] = toks, confs, durs
        out.append(rec)
        errs += edit_distance(r["gloss"], toks)
        total += len(r["gloss"])

    cov = len(out) / max(len(rows), 1)
    print(f"[拼接] {len(out)} 条（覆盖率 {cov*100:.1f}%）；识别 WER（词级，含删除/插入）"
          f" {errs / max(total, 1) * 100:.2f}%")
    if cov < args.min_coverage:
        print("[警告] 覆盖率过低：确认 hyp 文件的 id 与语料 id 对得上（大小写、扩展名）")

    lens = [len(r["slr_gloss"]) / max(len(r["gloss"]), 1) for r in out]
    lows = [sum(1 for c in r["slr_conf"] if c < 0.5) / max(len(r["slr_conf"]), 1) for r in out]
    print(f"[统计] 输出/参考 长度比 均值 {sum(lens)/max(len(lens),1):.2f}；"
          f"低置信 token 占比 均值 {sum(lows)/max(len(lows),1):.2f}")
    for r in out[:3]:
        print("   ", r["id"], "\n    hyp:", " ".join(r["slr_gloss"]), "\n    ref:",
              " ".join(r["gloss"]), "\n    text:", r["text"])

    op = Path(args.out) if args.out else root / f"{args.split}_slr.jsonl"
    write_jsonl(op, out)
    print(f"[写出] {op}  {len(out)} 条")


if __name__ == "__main__":
    main()
