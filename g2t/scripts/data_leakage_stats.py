"""数据泄漏与重复句统计：决定 test 分数可不可信。

为什么要单独做：CSL-Daily 里同一句中文可能由多位手语者演绎，官方划分又不是按手语者切的，
所以 **train 和 test 之间可能存在完全相同的句子**。如果比例很高，test 的 BLEU 会虚高，
必须写进论文（报告 §9.2 也提到"同一手语者泄漏"）。

统计四件事：
  1. 每个 split 内部重复句比例（同一句话出现多次）
  2. test/dev 的句子有多少在 train 里出现过（**字面泄漏**）
  3. gloss 序列层面的泄漏（同一串 gloss 对应不同译文的"一对多"现象）
  4. 泄漏句子的长度分布（短句泄漏影响更大，因为 BLEU 分母小）

用法：
    python scripts/data_leakage_stats.py --data data/csl_g2t
    python scripts/data_leakage_stats.py --data data/csl_g2t --out runs/leakage.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from g2t.data import normalize_text, read_jsonl  # noqa: E402


def text_key(r: dict) -> str:
    return normalize_text(r["text"])


def gloss_key(r: dict) -> tuple:
    return tuple(r["gloss"])


def summarize(rows: list[dict]) -> dict:
    texts = [text_key(r) for r in rows]
    cnt = Counter(texts)
    dup_rows = sum(c - 1 for c in cnt.values() if c > 1)
    return {
        "n": len(rows),
        "unique_text": len(cnt),
        "dup_sentences": dup_rows,
        "dup_ratio": round(dup_rows / max(len(rows), 1), 4),
        "top_repeated": [{"text": t, "count": c} for t, c in cnt.most_common(5) if c > 1],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/csl_g2t")
    ap.add_argument("--out", default="runs/leakage.json")
    args = ap.parse_args()

    root = Path(args.data)
    train = read_jsonl(root / "train.jsonl")
    dev = read_jsonl(root / "dev.jsonl")
    test = read_jsonl(root / "test.jsonl")

    tr_texts = {text_key(r) for r in train}
    tr_gloss = {gloss_key(r) for r in train}

    report: dict = {
        "train": summarize(train),
        "dev": summarize(dev),
        "test": summarize(test),
    }

    for name, rows in (("dev", dev), ("test", test)):
        leaked = [r for r in rows if text_key(r) in tr_texts]
        gloss_leaked = [r for r in rows if gloss_key(r) in tr_gloss]
        lens = [len(text_key(r)) for r in leaked]
        report[f"{name}_in_train_text"] = {
            "n": len(rows),
            "leaked": len(leaked),
            "ratio": round(len(leaked) / max(len(rows), 1), 4),
            "leaked_len_mean": round(sum(lens) / max(len(lens), 1), 2) if lens else 0,
            "examples": [{"id": r.get("id", ""), "text": r["text"], "gloss": r["gloss"][:12]}
                         for r in leaked[:5]],
        }
        report[f"{name}_in_train_gloss"] = {
            "leaked": len(gloss_leaked),
            "ratio": round(len(gloss_leaked) / max(len(rows), 1), 4),
        }

    # gloss -> 不同译文数（真正的"一对多"）：同一串 gloss 是否对应多种说法
    per_gloss: dict[tuple, set[str]] = {}
    for r in train + dev + test:
        per_gloss.setdefault(gloss_key(r), set()).add(text_key(r))
    multi = {k: v for k, v in per_gloss.items() if len(v) > 1}
    report["gloss_multi_text"] = {
        "gloss_sequences": len(per_gloss),
        "with_multiple_texts": len(multi),
        "ratio": round(len(multi) / max(len(per_gloss), 1), 4),
        "examples": [{"gloss": list(k)[:10], "texts": sorted(v)} for k, v in list(multi.items())[:3]],
    }

    # 每个"句子"平均被几位手语者演绎（解释 train 内部 64% 重复的原因）
    perf: dict[str, int] = {}
    for r in train + dev + test:
        perf[text_key(r)] = perf.get(text_key(r), 0) + 1
    report["performances_per_sentence"] = {
        "unique_sentences": len(perf),
        "avg_performances": round(sum(perf.values()) / max(len(perf), 1), 2),
        "max_performances": max(perf.values()) if perf else 0,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    print("=" * 66)
    print("CSL-Daily 重复句与泄漏统计")
    print("=" * 66)
    for split in ("train", "dev", "test"):
        s = report[split]
        print(f"[{split:5}] {s['n']:6d} 条，去重后 {s['unique_text']:5d} 句，"
              f"重复 {s['dup_sentences']:4d} 条（{s['dup_ratio']*100:.1f}%）")
        for t in s["top_repeated"][:2]:
            print(f"         ×{t['count']}  {t['text'][:40]}")
    for split in ("dev", "test"):
        a = report[f"{split}_in_train_text"]
        b = report[f"{split}_in_train_gloss"]
        print(f"[泄漏] {split} 的句子有 {a['leaked']}/{a['n']} 条在 train 里出现过"
              f"（{a['ratio']*100:.1f}%），平均长度 {a['leaked_len_mean']} 字")
        print(f"       {split} 的 gloss 序列有 {b['leaked']} 条与 train 完全相同"
              f"（{b['ratio']*100:.1f}%）")
    g = report["gloss_multi_text"]
    print(f"[一对多] {g['gloss_sequences']} 个不同 gloss 序列中，{g['with_multiple_texts']} 个"
          f"对应不止一句译文（{g['ratio']*100:.1f}%）")
    print(f"\n[写出] {out}")
    print("\n解读建议：test 泄漏率 >5% 就要在论文里明确说明，并补一个'去除泄漏子集'的分数。")


if __name__ == "__main__":
    main()
