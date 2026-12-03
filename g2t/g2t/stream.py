"""草稿/定稿双通道（开题报告 §6.5 / §4.2.3）——可以直接接进前端的最小实现。

规则照报告表 6-4：
    候选 token  conf ≥ 0.45  → 灰色胶带，不送 seq2seq
    稳定 token  conf ≥ 0.65 且两个窗口一致 → 进入 seq2seq 草稿输入
    定稿 token  conf ≥ 0.75 且后续若干帧未翻转 → 写入已提交序列
    低置信片段  连续 3 个 <0.45 → 标记"不确定"，不朗读

工程上要注意的两件事：
  1) **不要每来一个 token 就整句重译**。解码是 O(L²)，20 个 token 的句子重译一次
     在 CPU 上就是 30~80ms；前端 15fps 刷新会直接卡死。所以草稿按"每 N 个稳定 token"
     触发，定稿只在句边界/静音/长度上限触发。
  2) **草稿只用来显示，定稿才允许送 TTS**。回改率就是草稿改了几次、改了多远，
     报告 §8.3 的"句子回改率"指标在这里落地。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class StreamCfg:
    cand_conf: float = 0.45
    stable_conf: float = 0.65
    final_conf: float = 0.75
    draft_every: int = 3        # 新增多少个稳定 token 触发一次草稿
    silence: float = 0.6        # 静音多久算句末（秒）
    max_tokens: int = 18
    min_final_tokens: int = 4   # 少于这么多 token 不按标点定稿（防"一段话被切成两句"）
    dedup_window: float = 0.4   # 相邻同词且间隔小于该值 -> 视为 CTC 重复抖动


def _edit_ratio(a: str, b: str) -> float:
    if not a and not b:
        return 0.0
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1] / max(len(a), len(b))


class SentenceAssembler:
    """translate(items, beam) -> str，items 为 [{"gloss","conf","dur"}, ...]。"""

    def __init__(self, translate, cfg: StreamCfg | None = None) -> None:
        self.cfg = cfg or StreamCfg()
        self.translate = translate
        self.buffer: list[dict] = []
        self.committed: list[dict] = []
        self.draft = ""
        self.sentences: list[str] = []
        self.drafts: list[str] = []
        self.revisions = 0
        self._revision_mass = 0.0
        self._last_t = 0.0
        self._pending_since_draft = 0

    # ---------------------------------------------------------------- 内部
    def _add_stable(self, ev: dict) -> bool:
        c = float(ev.get("conf", 1.0))
        if c < self.cfg.stable_conf:
            return False
        g = str(ev.get("gloss", "")).strip()
        if not g:
            return False
        t0 = float(ev.get("t0", ev.get("start", 0.0)))
        # 去重：CTC 的重复抖动（同一个词被切成两段）
        if self.buffer:
            last = self.buffer[-1]
            if last["gloss"] == g:
                gap = t0 - float(last.get("t1", last.get("end", 0.0)))
                if gap < self.cfg.dedup_window:
                    return False
        self.buffer.append({"gloss": g, "conf": c,
                            "dur": max(0.05, float(ev.get("t1", ev.get("end", t0 + 0.4))) - t0),
                            "t1": float(ev.get("t1", ev.get("end", t0 + 0.4)))})
        self._pending_since_draft += 1
        return True

    def _call(self, items: list[dict], beam: int) -> str:
        if not items:
            return ""
        return self.translate(items, beam)

    def _update_draft(self) -> str:
        text = self._call(self.buffer, 1)
        if text != self.draft:
            if self.draft:
                self.revisions += 1
                self._revision_mass += _edit_ratio(self.draft, text)
            self.drafts.append(text)
            self.draft = text
        self._pending_since_draft = 0
        return self.draft

    def _finalize(self) -> str:
        text = self._call(self.buffer, 4) or self.draft
        if text:
            self.sentences.append(text)
        self.committed.extend(self.buffer)
        self.buffer, self.draft = [], ""
        self._pending_since_draft = 0
        return text

    # ---------------------------------------------------------------- 对外
    def push(self, events: list[dict], now: float | None = None) -> dict:
        """喂一批事件，返回 {"draft","final","unstable"}。final 非空表示这句已定稿。"""
        added = 0
        for ev in events:
            if self._add_stable(ev):
                added += 1
            self._last_t = max(self._last_t, float(ev.get("t1", ev.get("end", 0.0))))
        now = self._last_t if now is None else now

        # 句子边界：尾部标点 / 静音超阈 / 长度上限
        at_boundary = False
        if self.buffer:
            tail = self.draft[-1] if self.draft else ""
            # 注意 `tail and ...`：空串是任何字符串的子串，`"" in "。？！"` 为 True，
            # 少了这个判断会变成"每来一个 token 就定稿一次"（实测会造成整句重复输出）。
            if tail and tail in "。？！" and len(self.buffer) >= self.cfg.min_final_tokens:
                at_boundary = True
            elif now - float(self.buffer[-1].get("t1", now)) > self.cfg.silence:
                at_boundary = True
            elif len(self.buffer) >= self.cfg.max_tokens:
                at_boundary = True

        final = ""
        if at_boundary:
            final = self._finalize()
        elif added and self._pending_since_draft >= self.cfg.draft_every:
            self._update_draft()

        return {"draft": self.draft, "final": final, "n_buffer": len(self.buffer)}

    def flush(self) -> str:
        return self._finalize() if self.buffer else ""

    @property
    def revision_rate(self) -> float:
        """草稿回改率：被改动过的草稿次数 / 草稿次数（报告 §8.3）。"""
        return round(self.revisions / max(len(self.drafts), 1), 3)

    @property
    def revision_mass(self) -> float:
        """平均回改幅度：每次改动改掉了多大比例的字符。"""
        return round(self._revision_mass / max(self.revisions, 1), 3)

    def transcript(self) -> str:
        return "".join(self.sentences)


def make_translator(ckpt: str, device: str = "auto"):
    """把 checkpoint 包成 (items, beam) -> 文本 的回调，给前端 / 演示用。"""
    import torch

    from .data import TGT_BOS, TGT_EOS, TGT_PAD, GlossTextDataset
    from .decode import DecodeCfg, decode_batch
    from .evaluate import load_ckpt

    dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available())
                       else ("cpu" if device == "auto" else device))
    model, cfg, sv, tv, ck = load_ckpt(ckpt, dev)
    dur_stats = tuple(ck.get("dur_stats", (0.45, 0.2)))

    def _t(items: list[dict], beam: int = 1) -> str:
        rec = {"gloss": [i["gloss"] for i in items],
               "conf": [float(i.get("conf", 1.0)) for i in items],
               "dur": [float(i.get("dur", 0.45)) for i in items],
               "text": ""}
        ds = GlossTextDataset([rec], sv, tv, training=False, dur_stats=dur_stats)  # type: ignore[arg-type]
        s, conf, dur, _ = ds[0]
        with torch.no_grad():
            ids = decode_batch(model, s[None].to(dev), torch.tensor([s.numel()]), conf[None].to(dev),
                               dur[None].to(dev), TGT_BOS, TGT_EOS,
                               DecodeCfg(beam=beam, max_len=cfg.max_len), TGT_PAD)
        return "".join(tv.itos[i] for i in ids[0] if i >= 4)

    return _t, ck



