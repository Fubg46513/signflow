"""把一堆 run 的评测结果汇总成论文能直接用的表（markdown / csv）。

为什么单独一个模块：实验做多了以后，"哪次是哪组、几个 seed、平均多少"
靠翻文件夹是记不住的。这里按目录名约定自动归类：

    runs/matrix/e1_s0   → 组 e1，seed 0
    runs/matrix/e3_s2   → 组 e3，seed 2
    runs/overfit60      → 组 overfit60（没有 seed）

每组会给出 均值 ± 标准差，以及每个 seed 的明细。报告 §8.2 要求"多个数据划分
报均值与方差"，这张表就是那个"方差"。
"""

from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

_RUN_RE = re.compile(r"^(?P<group>[a-zA-Z0-9]+?)(?:_s(?P<seed>\d+))?$")


def _read_json(p: Path) -> dict | None:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _best_epoch(run_dir: Path) -> tuple[int | None, float | None]:
    log = run_dir / "train_log.jsonl"
    if not log.exists():
        return None, None
    best_ep, best_bleu = None, None
    for line in log.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except Exception:
            continue
        b = r.get("dev_bleu4")
        if b is not None and (best_bleu is None or b > best_bleu):
            best_ep, best_bleu = r.get("epoch"), b
    return best_ep, best_bleu


def collect_runs(root: str | Path, pattern: str = "eval_*.json") -> list[dict]:
    root = Path(root)
    rows: list[dict] = []
    for f in sorted(root.rglob(pattern)):
        m = _RUN_RE.match(f.parent.name)
        if not m:
            continue
        data = _read_json(f)
        if not data or "metrics" not in data:
            continue
        met = data["metrics"]
        cfg = _read_json(f.parent / "config.json") or {}
        be, bb = _best_epoch(f.parent)
        rows.append({
            "run": f.parent.name,
            "group": m.group("group"),
            "seed": int(m.group("seed")) if m.group("seed") is not None else None,
            "file": str(f),
            "split": met.get("split", "?"),
            "src": met.get("src_key", "gloss"),
            "beam": met.get("beam"),
            "BLEU-4": met.get("BLEU-4"),
            "BLEU-4_CI": met.get("BLEU-4_95CI"),
            "chrF": met.get("chrF"),
            "ROUGE-L": met.get("ROUGE-L"),
            "len_ratio": met.get("len_ratio"),
            "sacreBLEU": met.get("sacreBLEU"),
            "n": met.get("n"),
            "params_M": met.get("params_M") or cfg.get("params_M"),
            "lat_p50": met.get("latency_ms_p50"),
            "lat_p95": met.get("latency_ms_p95"),
            "best_epoch": be,
            "best_dev_bleu": bb,
            "device": met.get("device"),
        })
    return rows


def aggregate(rows: list[dict]) -> list[dict]:
    """按 (group, split, src) 聚合，给出均值±标准差与 seed 数。"""
    buckets: dict[tuple, list[dict]] = {}
    for r in rows:
        if r["split"] != "dev" or r["src"] != "gloss":
            continue
        buckets.setdefault((r["group"],), []).append(r)
    out = []
    for (g,), items in sorted(buckets.items()):
        vals = [r["BLEU-4"] for r in items if r["BLEU-4"] is not None]
        seeds = [r["seed"] for r in items if r["seed"] is not None]
        out.append({
            "group": g,
            "n_runs": len(items),
            "n_seeds": len(set(seeds)),
            "BLEU-4_mean": round(statistics.mean(vals), 2) if vals else None,
            "BLEU-4_std": round(statistics.pstdev(vals), 2) if len(vals) > 1 else 0.0,
            "chrF_mean": round(statistics.mean([r["chrF"] for r in items if r["chrF"] is not None]), 2)
            if items else None,
            "ROUGE-L_mean": round(statistics.mean([r["ROUGE-L"] for r in items if r["ROUGE-L"] is not None]), 2)
            if items else None,
            "len_ratio_mean": round(statistics.mean([r["len_ratio"] for r in items if r["len_ratio"] is not None]), 3)
            if items else None,
        })
    return out


def _fmt(v, nd: int = 2) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def to_markdown(rows: list[dict], aggs: list[dict] | None = None) -> str:
    lines = ["# 实验汇总", ""]
    if aggs:
        lines += ["## 按组汇总（dev，参考 gloss 输入，beam=4）", "",
                  "| 组 | runs | seeds | BLEU-4（均值±标准差） | chrF | ROUGE-L | 长度比 |",
                  "|---|---|---|---|---|---|---|"]
        for a in aggs:
            sd = f"{a['BLEU-4_mean']:.2f} ± {a['BLEU-4_std']:.2f}" if a["BLEU-4_mean"] is not None else "—"
            lines.append(f"| {a['group']} | {a['n_runs']} | {a['n_seeds']} | **{sd}** | "
                         f"{_fmt(a['chrF_mean'])} | {_fmt(a['ROUGE-L_mean'])} | {_fmt(a['len_ratio_mean'], 3)} |")
        lines.append("")
    lines += ["## 明细", "",
              "| 组 | seed | split | 输入 | BLEU-4 | 95%CI | chrF | ROUGE-L | 长度比 | sacreBLEU | 参数量(M) | best ep |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ci = r["BLEU-4_CI"]
        ci_s = f"[{ci[0]}, {ci[1]}]" if isinstance(ci, list) and len(ci) == 2 else "—"
        lines.append(
            f"| {r['group']} | {_fmt(r['seed'], 0)} | {r['split']} | {r['src']} | {_fmt(r['BLEU-4'])} | {ci_s} | "
            f"{_fmt(r['chrF'])} | {_fmt(r['ROUGE-L'])} | {_fmt(r['len_ratio'], 3)} | "
            f"{_fmt(r['sacreBLEU'])} | {_fmt(r['params_M'], 2)} | {_fmt(r['best_epoch'], 0)} |")
    lines += ["", "> 口径：BLEU 为字级、语料级，sacreBLEU signature 见各 run 的 eval json；"
                  "长度比 = 输出字数/参考字数；best ep 为 dev BLEU-4 最优轮次。"]
    return "\n".join(lines)


def write_report(root: str | Path, out: str | Path) -> dict:
    rows = collect_runs(root)
    aggs = aggregate(rows)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(to_markdown(rows, aggs), encoding="utf-8")
    (out.parent / "summary.csv").write_text(
        "run,group,seed,split,src,beam,bleu4,chrf,rougeL,len_ratio,sacrebleu,params_M,lat_p50,lat_p95\n"
        + "\n".join(",".join(str(r[k]) for k in ("run", "group", "seed", "split", "src", "beam",
                                                 "BLEU-4", "chrF", "ROUGE-L", "len_ratio",
                                                 "sacreBLEU", "params_M", "lat_p50", "lat_p95"))
                    for r in rows) + "\n", encoding="utf-8")
    return {"n_runs": len(rows), "groups": [a["group"] for a in aggs], "out": str(out)}
