"""评价指标：BLEU-1~4、chrF、ROUGE-L，以及 bootstrap 置信区间。

中文评测最容易踩的三个坑，这里都显式处理：
  1) **空格分词**：sacreBLEU 默认 13a tokenizer 会把整句中文当一个 token，
     于是 BLEU 恒为 0。中文必须字级切分（本模块 char 模式）或 sacreBLEU --tokenize zh。
  2) **语料级 vs 句级**：论文报告的 BLEU 是语料级（先累加 n-gram 计数再算），
     不是每句 BLEU 求平均。两者能差好几个点。
  3) **标点与空白**：参考句和预测句必须先过同一个 normalize_text。

报告 §8.3 要求同时报 BLEU-1~4、ROUGE-L、chrF，且"固定工具版本"——run_eval.py
会把 sacreBLEU 版本和 signature 一起写进 results.json。
"""

from __future__ import annotations

import math
import random
from collections import Counter

from .data import normalize_text


def tokenize(s: str, mode: str = "char") -> list[str]:
    # 这里**不能**用 normalize_text(s, ensure_period=True)：那会给漏掉句号的预测
    # 自动补一个"。"，BP 惩罚就消失了，等于偷偷放水。
    # 实测：60 条里 2 条少了句末"。"，补标点算出来 BLEU-4=100.00，sacreBLEU=99.76。
    s = normalize_text(s, ensure_period=False)
    if mode == "char":
        return list(s)
    if mode == "space":
        return s.split()
    raise ValueError(f"未知分词模式 {mode}")


def _ngrams(tokens: list[str], n: int) -> Counter:
    return Counter(tuple(tokens[i: i + n]) for i in range(len(tokens) - n + 1))


def corpus_bleu(hyps: list[str], refs: list[str], mode: str = "char", max_order: int = 4) -> dict:
    """语料级 BLEU，返回 BLEU-1..4 与各阶精度、BP、长度比。"""
    assert len(hyps) == len(refs), "hyps/refs 数量不一致"
    num = [0] * (max_order + 1)
    den = [0] * (max_order + 1)
    hyp_len = ref_len = 0
    for h, r in zip(hyps, refs):
        ht, rt = tokenize(h, mode), tokenize(r, mode)
        hyp_len += len(ht)
        ref_len += len(rt)
        for n in range(1, max_order + 1):
            hn, rn = _ngrams(ht, n), _ngrams(rt, n)
            num[n] += sum(min(c, rn[g]) for g, c in hn.items())
            den[n] += max(0, len(ht) - n + 1)
        if not rt:
            ref_len += 1

    out: dict[str, float] = {"hyp_len": hyp_len, "ref_len": ref_len,
                             "len_ratio": round(hyp_len / max(ref_len, 1), 3)}
    bp = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / max(hyp_len, 1))
    out["bp"] = round(bp, 4)
    ps = []
    for n in range(1, max_order + 1):
        p = num[n] / den[n] if den[n] else 0.0
        ps.append(p)
        out[f"p{n}"] = round(p, 4)
    if min(ps) <= 0:
        bleu = 0.0
    else:
        bleu = bp * math.exp(sum(math.log(p) for p in ps) / max_order)
    out[f"bleu{max_order}"] = round(100 * bleu, 2)
    for n in range(1, max_order):
        sub = ps[:n]
        out[f"bleu{n}"] = round(100 * bp * math.exp(sum(math.log(p) for p in sub) / n), 2) if min(sub) > 0 else 0.0
    return out


def chrf(hyps: list[str], refs: list[str], max_n: int = 6, beta: float = 2.0) -> float:
    """字符 n-gram F 值（sacreBLEU chrF 的简化版，字符级，不含词 bigram）。"""
    tot_p = tot_r = 0.0
    for h, r in zip(hyps, refs):
        ht, rt = tokenize(h, "char"), tokenize(r, "char")
        ps, rs = [], []
        for n in range(1, max_n + 1):
            hn, rn = _ngrams(ht, n), _ngrams(rt, n)
            match = sum(min(c, rn[g]) for g, c in hn.items())
            ps.append(match / max(len(ht) - n + 1, 1))
            rs.append(match / max(len(rt) - n + 1, 1))
        p = sum(ps) / max_n
        rr = sum(rs) / max_n
        tot_p += p
        tot_r += rr
    P = tot_p / max(len(hyps), 1)
    R = tot_r / max(len(hyps), 1)
    b2 = beta * beta
    return round(100 * (1 + b2) * P * R / max(b2 * P + R, 1e-9), 2)


def lcs(a: list[str], b: list[str]) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def rouge_l(hyps: list[str], refs: list[str], beta: float = 1.2) -> float:
    """ROUGE-L F（中文按字，β=1.2 与多数手语翻译论文一致）。"""
    tot = 0.0
    for h, r in zip(hyps, refs):
        ht, rt = tokenize(h, "char"), tokenize(r, "char")
        l = lcs(ht, rt)
        if not l:
            continue
        p, rr = l / max(len(ht), 1), l / max(len(rt), 1)
        b2 = beta * beta
        tot += (1 + b2) * p * rr / max(b2 * p + rr, 1e-9)
    return round(100 * tot / max(len(hyps), 1), 2)


def sent_bleu(hyp: str, ref: str, mode: str = "char", max_order: int = 4) -> float:
    """句级 BLEU（加 1 平滑），只用于挑最差的样例做错误分析，不进论文主表。"""
    ht, rt = tokenize(hyp, mode), tokenize(ref, mode)
    if not ht:
        return 0.0
    logs = []
    for n in range(1, max_order + 1):
        hn, rn = _ngrams(ht, n), _ngrams(rt, n)
        match = sum(min(c, rn[g]) for g, c in hn.items())
        total = max(len(ht) - n + 1, 0)
        if total == 0:
            continue
        logs.append(math.log((match + 1) / (total + 1)))
    bp = 1.0 if len(ht) > len(rt) else math.exp(1 - len(rt) / max(len(ht), 1))
    return round(100 * bp * math.exp(sum(logs) / max(len(logs), 1)), 2)


def sacrebleu_report(hyps: list[str], refs: list[str]) -> dict:
    """若装了 sacreBLEU，就同时给出官方数字和 signature（中文用 tokenize=zh）。"""
    try:
        import sacrebleu
    except Exception:
        return {"available": False}
    for tok in ("zh", "none"):
        try:
            metric = sacrebleu.metrics.BLEU(tokenize=tok)
            res = metric.corpus_score(hyps, [refs])
            return {"available": True, "tokenize": tok, "score": round(float(res.score), 2),
                    "signature": str(metric.get_signature()), "version": sacrebleu.__version__}
        except Exception:
            continue
    return {"available": True, "error": "sacrebleu 评测失败"}


def bootstrap_ci(hyps: list[str], refs: list[str], fn, n: int = 1000, seed: int = 0,
                 alpha: float = 0.05) -> tuple[float, float]:
    """重采样置信区间：18k 训练集训出的模型在 1k dev 上 BLEU 差 0.5 分，
    不一定是"变好/变差"，可能只是抽样波动。答辩时给区间比给单点更站得住。"""
    rng = random.Random(seed)
    idx = list(range(len(hyps)))
    vals = []
    for _ in range(n):
        s = [rng.choice(idx) for _ in idx]
        vals.append(fn([hyps[i] for i in s], [refs[i] for i in s]))
    vals.sort()
    lo = vals[int(alpha / 2 * len(vals))]
    hi = vals[int((1 - alpha / 2) * len(vals)) - 1]
    return round(lo, 2), round(hi, 2)


def full_report(hyps: list[str], refs: list[str], ci: bool = True) -> dict:
    b = corpus_bleu(hyps, refs)
    out = {
        "BLEU-1": b["bleu1"], "BLEU-2": b["bleu2"], "BLEU-3": b["bleu3"], "BLEU-4": b["bleu4"],
        "chrF": chrf(hyps, refs), "ROUGE-L": rouge_l(hyps, refs),
        "len_ratio": b["len_ratio"], "n": len(hyps),
    }
    if ci:
        lo, hi = bootstrap_ci(hyps, refs, lambda h, r: corpus_bleu(h, r)["bleu4"])
        out["BLEU-4_95CI"] = [lo, hi]
    sb = sacrebleu_report(hyps, refs)
    if sb.get("available") and "score" in sb:
        out["sacreBLEU"] = sb["score"]
        out["sacreBLEU_signature"] = sb["signature"]
    return out
