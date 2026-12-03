"""gloss 侧的噪声模拟（开题报告 §6.4）。

为什么不能只做"随机删词"：
  CTC 的错误是**结构化**的。漏识别往往连续发生（一整段手语被 blank 吞掉）；
  重复来自逐帧抖动（同一个词被切成两段）；替换多发生在**字形/语义相近**的词之间
  （报名↔登记、健康↔情况）。用独立同分布的均匀随机噪声训练，模型学到的是
  "任何位置都可能少一个词"这种错误的先验，真实 CTC 输出反而更糟。

本模块按错误类型分别建模：
  del     连续片段删除      p∈[0.05, 0.12]
  repeat  连续片段重复      p∈[0.03, 0.08]
  swap    相邻交换          p∈[0.02, 0.05]
  replace 近形/近义替换     p∈[0.03, 0.08]，优先取共享一个汉字的词
  dur     持续时间扰动      log-normal σ=0.25（对应"移动 CTC 边界"）
  conf    置信度扰动        N(0, 0.15)，clip 到 [0.05, 1]

另外提供 from_slr_hyp()：把识别器真实输出（含 blank 间隔、置信度）转成一条训练样本，
用于第三阶段 curriculum（见 run_train.py --noise mixed）。
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


@dataclass
class NoiseCfg:
    p_del: tuple[float, float] = (0.05, 0.12)
    p_rep: tuple[float, float] = (0.03, 0.08)
    p_swap: tuple[float, float] = (0.02, 0.05)
    p_sub: tuple[float, float] = (0.03, 0.08)
    max_span: int = 2
    conf_jitter: float = 0.15
    dur_sigma: float = 0.25
    p_apply: float = 0.5          # 训练样本被施加噪声的概率
    seed: int = 0
    _confusion: dict[str, list[str]] = field(default_factory=dict, repr=False)

    def rng(self) -> random.Random:
        return random.Random(self.seed)

    def with_seed(self, s: int) -> "NoiseCfg":
        return NoiseCfg(self.p_del, self.p_rep, self.p_swap, self.p_sub, self.max_span,
                        self.conf_jitter, self.dur_sigma, self.p_apply, s, self._confusion)


def build_confusion(tokens: list[str], min_share: int = 1) -> dict[str, list[str]]:
    """近形/近义混淆表：共享至少一个汉字就算"可能被认混"。

    对中文 gloss 这个近似很好用：`报名/登记` 共享"记"？—— 不，共享"名"。
    `医院/医生` 共享"医"。CTC 把整词认错时，错词与原词共享字形的概率很高。
    共享不到字的（如"多/少"）退化为同长度高频词，由调用方决定是否使用。
    """
    by_char: dict[str, list[str]] = {}
    for w in tokens:
        for ch in set(w):
            by_char.setdefault(ch, []).append(w)
    conf: dict[str, list[str]] = {}
    for w in tokens:
        cand = set()
        for ch in set(w):
            for v in by_char.get(ch, ()):
                if v != w:
                    cand.add(v)
        if len(cand) >= min_share:
            conf[w] = sorted(cand)
    return conf


def _num(rng: random.Random, p: tuple[float, float], n: int) -> int:
    return max(0, int(round(rng.uniform(*p) * n)))


def _spans(rng: random.Random, n: int, total: int, max_span: int) -> list[int]:
    """挑 total 个位置，尽量组成连续片段（模拟"整段漏掉"）。"""
    idx = list(range(n))
    rng.shuffle(idx)
    picked: list[int] = []
    while len(picked) < total and idx:
        start = idx.pop()
        span = rng.randint(1, max_span)
        for k in range(span):
            if start + k < n and len(picked) < total:
                picked.append(start + k)
    return sorted(set(picked))


def corrupt(tokens: list[str], conf: list[float], dur: list[float],
            cfg: NoiseCfg, rng: random.Random,
            confusion: dict[str, list[str]] | None = None,
            vocab_freq: list[str] | None = None) -> tuple[list[str], list[float], list[float], list[str]]:
    """返回 (tokens, conf, dur, applied_ops)。至少保留 1 个 token。"""
    n = len(tokens)
    if n <= 1:
        return tokens, conf, dur, []
    conf = list(conf)
    dur = list(dur)
    conf_map = confusion if confusion is not None else cfg._confusion
    ops: list[str] = []

    # 1) 删除（连续片段）
    k = _num(rng, cfg.p_del, n)
    if k:
        drop = set(_spans(rng, n, k, cfg.max_span))
        tokens = [t for i, t in enumerate(tokens) if i not in drop]
        conf = [c for i, c in enumerate(conf) if i not in drop]
        dur = [d for i, d in enumerate(dur) if i not in drop]
        ops.append(f"del{k}")

    # 2) 替换（近形优先）
    k = _num(rng, cfg.p_sub, len(tokens))
    if k and tokens:
        for i in _spans(rng, len(tokens), k, 1):
            cand = conf_map.get(tokens[i]) or (vocab_freq or [])
            if not cand:
                continue
            tokens[i] = rng.choice(cand)
            conf[i] = min(conf[i], rng.uniform(0.25, 0.6))
            ops.append("sub")

    # 3) 重复（连续片段）
    k = _num(rng, cfg.p_rep, len(tokens))
    if k and tokens:
        for i in _spans(rng, len(tokens), k, 1):
            tokens.insert(i, tokens[i])
            conf.insert(i, conf[i] * rng.uniform(0.85, 1.0))
            dur.insert(i, dur[i] * rng.uniform(0.6, 1.0))
            ops.append("rep")

    # 4) 相邻交换
    k = _num(rng, cfg.p_swap, len(tokens))
    if k:
        for i in _spans(rng, max(len(tokens) - 1, 0), k, 1):
            if i + 1 < len(tokens):
                tokens[i], tokens[i + 1] = tokens[i + 1], tokens[i]
                conf[i], conf[i + 1] = conf[i + 1], conf[i]
                ops.append("swap")

    if not tokens:  # 极端情况兜底
        tokens, conf, dur = ["<unk>"], [0.2], [0.4]

    # 5) 边界抖动：时长缩放 + 置信度抖动（对应"移动 CTC 边界"）
    for i in range(len(dur)):
        dur[i] = max(0.05, dur[i] * math.exp(rng.gauss(0, cfg.dur_sigma)))
        conf[i] = min(1.0, max(0.05, conf[i] + rng.gauss(0, cfg.conf_jitter)))
    return tokens, conf, dur, ops


def from_slr_hyp(events: list[dict]) -> tuple[list[str], list[float], list[float]]:
    """把识别器的 token 事件流转成一条 (tokens, conf, dur)。

    events 就是 tools/csl_demo.py 里 ctc_greedy_decode 的输出格式：
        {"gloss": "书", "conf": 0.93, "start": 1.2, "end": 1.8}
    用法见 scripts/make_slr_noisy_corpus.py：对 train 切片的骨架跑一遍识别器，
    拿 hyp 当输入、原始 reference text 当目标，构成 E1/E2 实验的真实噪声训练集。
    """
    toks, confs, durs = [], [], []
    for e in events:
        g = e.get("gloss", "").strip()
        if not g or g == "<other>":
            continue
        toks.append(g)
        confs.append(float(e.get("conf", 0.5)))
        durs.append(max(0.05, float(e.get("end", 0)) - float(e.get("start", 0))))
    return toks, confs, durs


if __name__ == "__main__":
    rng = random.Random(0)
    toks = "公司 房子 远 他 为什么 出租车 不".split()
    conf = [0.9] * len(toks)
    dur = [0.5] * len(toks)
    conf_map = build_confusion(["报名", "登记", "医院", "医生", "公司", "房子"])
    print(build_confusion(list(set(toks)) | {"报名", "登记"}))
    print(corrupt(toks, conf, dur, NoiseCfg(), rng, conf_map))
