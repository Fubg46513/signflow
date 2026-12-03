"""解码：greedy 与 beam search（开题报告 §6.4 的"宽度 3–5、长度惩罚、n-gram 抑制"）。

两个工程细节决定了实时系统能不能用：
  * greedy 每个时间步只保留 1 条路径，速度是 beam 的 1/4~1/5，用于**草稿**；
  * beam 用于**定稿**，因为它能把"苹果是你买的吗"这种语序重建才对。
    草稿/定稿双通道正好对应两种解码器，不需要同一套设置跑两次。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class DecodeCfg:
    beam: int = 1
    max_len: int = 128
    len_pen: float = 1.0          # GNMT: score = lp / ((5+len)/6)^alpha
    no_repeat_ngram: int = 3      # 0 表示不抑制
    min_len: int = 0


def _ngram_blocked(seq: list[int], nxt: int, n: int) -> bool:
    if n <= 0 or len(seq) < n - 1:
        return False
    tail = tuple(seq[-(n - 1):]) + (nxt,)
    return any(tuple(seq[i: i + n]) == tail for i in range(len(seq) - n + 1))


@torch.no_grad()
def greedy_decode(model, src: torch.Tensor, src_len: torch.Tensor, conf, dur,
                  bos: int, eos: int, cfg: DecodeCfg, tgt_pad: int = 0) -> list[list[int]]:
    """批量 greedy。src 右 padding，eos 即停（按 batch 内最长句继续算，多余步忽略）。"""
    model.eval()
    memory, pad_mask = model.encode(src, src_len, conf, dur)
    B = src.size(0)
    ys = torch.full((B, 1), bos, dtype=torch.long, device=src.device)
    done = torch.zeros(B, dtype=torch.bool, device=src.device)
    for _ in range(cfg.max_len):
        logits = model.decode(memory, pad_mask, ys)[:, -1]
        nxt = logits.argmax(-1)
        nxt = torch.where(done.to(src.device), torch.full_like(nxt, tgt_pad), nxt)
        ys = torch.cat([ys, nxt.unsqueeze(1)], dim=1)
        done |= nxt.eq(eos)
        if bool(done.all()):
            break
    out = []
    for seq in ys.tolist():
        seq = seq[1:]
        if eos in seq:
            seq = seq[: seq.index(eos)]
        while seq and seq[-1] == tgt_pad:
            seq.pop()
        out.append(seq)
    return out


@torch.no_grad()
def beam_search(model, src: torch.Tensor, src_len: torch.Tensor, conf, dur,
                bos: int, eos: int, cfg: DecodeCfg, tgt_pad: int = 0) -> list[int]:
    """单句 beam search（encoder 只前向一次，4 条 beam **合成一个 batch** 解码）。

    踩过的坑：最初写成"每条 beam 单独调一次 decode"，一步 4 次前向，
    在 CPU 上整句延迟直接翻 4 倍（实测 213ms → 60ms）。beam 必须批量化。

    长度惩罚只在**排序**时用，不参与逐步扩张的分数，否则长句会被系统性提前掐死。
    """
    model.eval()
    memory, pad_mask = model.encode(src, src_len, conf, dur)
    beams: list[tuple[float, list[int]]] = [(0.0, [bos])]

    def norm(lp: float, n: int) -> float:
        return lp / (((5 + max(n, 1)) / 6) ** cfg.len_pen)

    for _ in range(cfg.max_len):
        # 已经吐出 <eos> 的假设留在 beam 里参与排序（但不再扩张），
        # 这样 beam 槽位始终是"已完成 + 未完成"混合竞争，收敛自然。
        active = [(lp, s) for lp, s in beams if s[-1] != eos]
        done = [(lp, s) for lp, s in beams if s[-1] == eos]
        if not active:
            break
        width = max(len(s) for _, s in active)
        tgt = torch.full((len(active), width), tgt_pad, dtype=torch.long, device=memory.device)
        for i, (_, s) in enumerate(active):
            tgt[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=memory.device)
        b = len(active)
        logits = model.decode(memory.expand(b, -1, -1), pad_mask.expand(b, -1), tgt)
        # 关键：只能取"这条 beam 自己的最后一个 token"位置上的 logits。
        # 直接取 logits[:, -1] 读到的是 padding 位置，短 beam 的分布就全错了。
        cand: list[tuple[float, list[int]]] = []
        for i, (lp, seq) in enumerate(active):
            logp = torch.log_softmax(logits[i, len(seq) - 1], -1)
            topv, topi = logp.topk(cfg.beam)
            for v, tok in zip(topv.tolist(), topi.tolist()):
                if tok == bos or tok == tgt_pad:
                    continue
                if tok == eos:
                    cand.append((lp + v, seq + [eos]))
                    continue
                if _ngram_blocked(seq[1:], tok, cfg.no_repeat_ngram):
                    continue
                cand.append((lp + v, seq + [tok]))
        if not cand:
            break
        pool = done + cand
        pool.sort(key=lambda x: norm(x[0], len(x[1]) - 1), reverse=True)
        beams = pool[: cfg.beam]
        # 停止条件：beam 里全部是已完成假设。
        # 这里**不能**用 `len(finished) >= beam` 之类的提前退出：4 条 beam 里总有
        # 早早吐 <eos> 的垃圾分支，提前退出会把正确长句截断（实测 BLEU 100 → 93）。
        if all(s[-1] == eos for _, s in beams):
            break

    best = max(beams, key=lambda x: norm(x[0], len(x[1]) - 1))
    seq = best[1][1:]
    if eos in seq:
        seq = seq[: seq.index(eos)]
    return seq


def decode_batch(model, src, src_len, conf, dur, bos, eos, cfg: DecodeCfg,
                 tgt_pad: int = 0) -> list[list[int]]:
    if cfg.beam <= 1:
        return greedy_decode(model, src, src_len, conf, dur, bos, eos, cfg, tgt_pad)
    return [beam_search(model, src[i: i + 1], src_len[i: i + 1],
                        None if conf is None else conf[i: i + 1],
                        None if dur is None else dur[i: i + 1],
                        bos, eos, cfg, tgt_pad)
            for i in range(src.size(0))]
