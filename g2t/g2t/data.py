"""语料、词表、数据管道。

数据契约（整个项目的唯一接口）——与 SLR 端解耦：
    data/csl_g2t/train.jsonl 每行一条：
    {"id": "S000317_P0000_T00", "signer": "P0000",
     "gloss": ["公司", "房子", "远", "他", "为什么", "出租车", "不"],
     "text": "公司离家很远，她为什么不打车？",
     "conf": [0.92, 0.88, ...],          # 可选：SLR 给出的词级置信度
     "dur":  [0.46, 0.52, ...]}          # 可选：词持续秒数

为什么要定这个契约：seq2seq 只依赖 gloss/text/conf/dur 四个字段，因此
  - 训练时可以用人工标注 gloss（干净）或 SLR 输出（真实噪声）；
  - 推理时直接把 ctc_greedy_decode 的事件流字段改名即可；
  - 换识别器、换语言都不需要改 seq2seq 代码。
"""

from __future__ import annotations

import json
import math
import random
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .noise import NoiseCfg, build_confusion, corrupt

SRC_PAD, SRC_UNK = 0, 1
TGT_PAD, TGT_BOS, TGT_EOS, TGT_UNK = 0, 1, 2, 3

_NUM = "零一二三四五六七八九"


# ---------------------------------------------------------------- 文本规范化
def num_to_chinese(n: int) -> str:
    """0..9999 -> 中文数字。gloss 里的 `4`/`30` 与译文里的 `四`/`三十` 必须对齐，
    否则模型要额外学一个"数字→汉字"的映射，白送一个错误源。"""
    if n < 10:
        return _NUM[n]
    if n < 20:
        return "十" + (_NUM[n % 10] if n % 10 else "")
    if n < 100:
        return _NUM[n // 10] + "十" + (_NUM[n % 10] if n % 10 else "")
    if n < 1000:
        h, r = divmod(n, 100)
        s = _NUM[h] + "百"
        if r == 0:
            return s
        if r < 10:                     # 105 -> 一百零五
            return s + "零" + _NUM[r]
        if r < 20:                     # 110 -> 一百一十（不是"一百零十"）
            return s + "一十" + (_NUM[r % 10] if r % 10 else "")
        return s + num_to_chinese(r)
    th, r = divmod(n, 1000)
    s = _NUM[th] + "千"
    if r == 0:
        return s
    if r < 10:                         # 1005 -> 一千零五
        return s + "零" + _NUM[r]
    if r < 100:                        # 1010 -> 一千零一十；1080 -> 一千零八十
        tail = num_to_chinese(r) if r >= 20 else "一十" + (_NUM[r % 10] if r % 10 else "")
        return s + "零" + tail
    return s + num_to_chinese(r)       # 1234 -> 一千二百三十四


_ASCII2CN = {",": "，", "?": "？", "!": "！", ":": "：", ";": "；", "(": "（", ")": "）",
             ".": "。", "%": "%", "~": "～"}


def normalize_text(s: str, ensure_period: bool = True) -> str:
    """译文规范化：全半角统一 → 去多余空白 → 标点统一为中文 → 补句末标点。

    为什么必须在训练前做：BLEU 对空格和标点按 token 计数。CSL-Daily 的参考句里
    `？`/`?` 混用，若不统一，同一个模型在不同评测脚本下 BLEU 能差 1~2 个点，
    论文里的数字就不可复现了（报告 §8.3 明确要求"统一 tokenizer 与标点规范"）。
    """
    s = unicodedata.normalize("NFKC", str(s)).strip()
    s = "".join(ch for ch in s if not ch.isspace())
    s = "".join(_ASCII2CN.get(ch, ch) for ch in s)
    if ensure_period and s and s[-1] not in "。？！…":
        s += "。"
    return s


def normalize_gloss_token(tok: str, digits: bool = True) -> str:
    tok = unicodedata.normalize("NFKC", str(tok)).strip()
    if digits and tok.isdigit() and len(tok) <= 4:
        return num_to_chinese(int(tok))
    return tok


def is_cjk(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


# ---------------------------------------------------------------- 读写
def read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- 词表
@dataclass
class Vocab:
    itos: list[str]
    specials: list[str]

    @classmethod
    def build(cls, tokens: list[str], specials: list[str], min_freq: int = 1,
              max_size: int | None = None) -> "Vocab":
        from collections import Counter

        cnt = Counter(tokens)
        items = [(t, c) for t, c in cnt.items() if c >= min_freq and t not in specials]
        items.sort(key=lambda x: (-x[1], x[0]))
        if max_size is not None:
            items = items[: max(0, max_size - len(specials))]
        return cls(itos=specials + [t for t, _ in items], specials=specials)

    def encode(self, tokens: list[str], unk: str = "<unk>") -> list[int]:
        idx = self.index
        return [idx.get(t, idx[unk]) for t in tokens]

    @property
    def index(self) -> dict[str, int]:
        if not hasattr(self, "_index"):
            self._index = {t: i for i, t in enumerate(self.itos)}
        return self._index

    def __len__(self) -> int:
        return len(self.itos)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({"itos": self.itos, "specials": self.specials},
                                         ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Vocab":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(d["itos"], d["specials"])


def split_units(tokens: list[str], unit: str) -> list[str]:
    """word：整词一个 symbol；char：切成汉字（用于"字级共享词表"消融）。"""
    if unit == "word":
        return tokens
    out: list[str] = []
    for t in tokens:
        if all(is_cjk(ch) for ch in t) and len(t) > 1:
            out.extend(list(t))
        else:
            out.append(t)
    return out


# ---------------------------------------------------------------- 数据集
class GlossTextDataset(Dataset):
    """一条样本 -> (src, src_len, conf, dur, tgt_in, tgt_out)。

    conf/dur 缺失时给默认值：conf=1.0（视为完全可信），dur=DEFAULT_DUR。
    默认值一定要固定，否则同一条样本在两次训练里特征不同，实验不可复现。
    """

    DEFAULT_DUR = 0.45

    def __init__(self, records: list[dict], src_vocab: Vocab, tgt_vocab: Vocab,
                 unit: str = "word", training: bool = False, noise: NoiseCfg | None = None,
                 max_src: int = 256, max_tgt: int = 128, digits: bool = True,
                 dur_stats: tuple[float, float] = (0.45, 0.2), seed: int = 0,
                 confusion: dict[str, list[str]] | None = None, vocab_freq: list[str] | None = None) -> None:
        self.recs = records
        self.src_vocab, self.tgt_vocab = src_vocab, tgt_vocab
        self.unit = unit
        self.training = training
        self.noise = noise
        self.max_src, self.max_tgt = max_src, max_tgt
        self.digits = digits
        self.dur_mean, self.dur_std = dur_stats
        self.seed = seed
        self.confusion = confusion or {}
        self.vocab_freq = vocab_freq or []
        self.epoch = 0

    def set_epoch(self, ep: int) -> None:
        self.epoch = ep

    def __len__(self) -> int:
        return len(self.recs)

    def __getitem__(self, i: int):
        r = self.recs[i]
        toks = [normalize_gloss_token(t, self.digits) for t in r["gloss"] if str(t).strip()]
        toks = split_units(toks, self.unit)
        n = len(toks)
        conf = [float(c) for c in r.get("conf", [])] if r.get("conf") else [1.0] * n
        dur = [float(d) for d in r.get("dur", [])] if r.get("dur") else [self.DEFAULT_DUR] * n
        # 长度对齐（真实 SLR 输出偶尔会有 conf 与 token 不等长的情况）
        if len(conf) != n:
            conf = (conf + [1.0] * n)[:n]
        if len(dur) != n:
            dur = (dur + [self.DEFAULT_DUR] * n)[:n]

        if self.training and self.noise is not None and not r.get("_real"):
            # _real=True 的样本已经是识别器的真实输出（make_slr_noisy_corpus 生成），
            # 再叠加一层合成噪声等于把噪声强度翻倍，会明显拖低效果。
            rng = random.Random(self.seed * 100003 + self.epoch * 7919 + i)
            if rng.random() < self.noise.p_apply:
                toks, conf, dur, _ = corrupt(toks, conf, dur, self.noise, rng,
                                             self.confusion, self.vocab_freq)

        toks = toks[: self.max_src]
        conf = conf[: self.max_src]
        dur = dur[: self.max_src]
        src = torch.tensor(self.src_vocab.encode(toks), dtype=torch.long)
        conf_t = torch.tensor(conf, dtype=torch.float)
        dur_np = [(d - self.dur_mean) / max(self.dur_std, 1e-6) for d in dur]
        dur_t = torch.tensor(dur_np, dtype=torch.float).clamp(-3, 3)

        text = normalize_text(r["text"])
        tgt_chars = list(text)[: self.max_tgt - 2]
        tgt = [TGT_BOS] + self.tgt_vocab.encode(tgt_chars) + [TGT_EOS]
        tgt = torch.tensor(tgt, dtype=torch.long)
        return src, conf_t, dur_t, tgt


def collate(batch):
    B = len(batch)
    src_len = torch.tensor([min(x[0].numel(), 256) for x in batch], dtype=torch.long)
    tmax = int(src_len.max())
    lmax = max(x[3].numel() for x in batch) - 1
    src = torch.zeros(B, tmax, dtype=torch.long)
    conf = torch.ones(B, tmax, dtype=torch.float)
    dur = torch.zeros(B, tmax, dtype=torch.float)
    tgt_in = torch.full((B, lmax), TGT_PAD, dtype=torch.long)
    tgt_out = torch.full((B, lmax), TGT_PAD, dtype=torch.long)
    for i, (s, c, d, t) in enumerate(batch):
        src[i, : s.numel()] = s
        conf[i, : c.numel()] = c
        dur[i, : d.numel()] = d
        tgt_in[i, : t.numel() - 1] = t[:-1]
        tgt_out[i, : t.numel() - 1] = t[1:]
    return src, src_len, conf, dur, tgt_in, tgt_out


class TokenBatchSampler(torch.utils.data.Sampler):
    """按 token 数动态组 batch：长句少装、短句多装，显存利用率比固定 batch 高 30%+。

    4GB 显存的 GTX 1650 Ti 上这条很实际：固定 batch=16 时，长句会 OOM，
    短句又浪费；按 max_tokens 组批后显存曲线基本是平的。
    """

    def __init__(self, records: list[dict], max_tokens: int = 8000, shuffle: bool = True,
                 bucket: int = 128, seed: int = 0) -> None:
        self.lengths = [len(r["gloss"]) + 2 * len(normalize_text(r["text"])) for r in records]
        self.max_tokens = max_tokens
        self.shuffle = shuffle
        self.bucket = bucket
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, ep: int) -> None:
        self.epoch = ep

    def __iter__(self):
        idx = list(range(len(self.lengths)))
        if self.shuffle:
            rng = random.Random(self.seed * 31 + self.epoch)
            rng.shuffle(idx)
            # 分桶：先按长度排序再在桶内打乱，减少 padding
            idx.sort(key=lambda i: self.lengths[i] // self.bucket * self.bucket
                     + rng.random() * self.bucket)
        batches, cur, cur_max = [], [], 0
        for i in idx:
            ln = max(1, self.lengths[i])
            if cur and (cur_max * (len(cur) + 1) > self.max_tokens):
                batches.append(cur)
                cur, cur_max = [], 0
            cur.append(i)
            cur_max = max(cur_max, ln)
        if cur:
            batches.append(cur)
        if self.shuffle:
            random.Random(self.seed + self.epoch).shuffle(batches)
        return iter(batches)

    def __len__(self) -> int:
        total = sum(self.lengths)
        return max(1, math.ceil(total / self.max_tokens))


# ---------------------------------------------------------------- 数据体检
def health_report(records: list[dict], name: str = "split") -> dict:
    """训练前必做的体检。报告 §8.1 的"同一手语者不跨集合"必须在这里验证。"""
    n = len(records)
    gl = [len(r["gloss"]) for r in records]
    tl = [len(r["text"]) for r in records]
    signers = sorted({r.get("signer", "?") for r in records})
    empty = sum(1 for r in records if not r["gloss"] or not str(r["text"]).strip())
    dup = n - len({r["text"] for r in records})
    return {
        "split": name, "n": n, "signers": signers, "n_signers": len(signers),
        "gloss_len_mean": round(sum(gl) / max(n, 1), 2),
        "gloss_len_max": max(gl) if gl else 0,
        "text_len_mean": round(sum(tl) / max(n, 1), 2),
        "text_len_max": max(tl) if tl else 0,
        "empty": empty, "dup_text": dup,
    }


def check_signer_leak(train: list[dict], dev: list[dict], test: list[dict] | None = None) -> dict:
    tr = {r.get("signer") for r in train if r.get("signer")}
    dv = {r.get("signer") for r in dev if r.get("signer")}
    te = {r.get("signer") for r in (test or []) if r.get("signer")}
    return {"train∩dev": sorted(tr & dv), "train∩test": sorted(tr & te), "dev∩test": sorted(dv & te)}

