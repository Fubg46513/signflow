"""流式 gloss 解码器：把逐帧的分类概率变成一个 gloss 序列。

为什么不能直接用 argmax：
    逐帧 argmax 会在"你好"和"你"之间疯狂抖动，还会把转场帧误判成别的词。
    真实系统需要三类约束：
      1. 时间平滑（EMA）——压住单帧噪声
      2. 最短持续时间——动作要"站得住"才算数
      3. 冷却 + 空闲间隔——防止同一个词被连续重复触发

输出的每个事件都带 start/end 时间戳，前端做字幕对齐、导出视频都用得上。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class GlossEvent:
    gloss: str
    start: float
    end: float
    conf: float

    def to_dict(self) -> dict:
        d = asdict(self)
        d["start"] = round(self.start, 3)
        d["end"] = round(self.end, 3)
        d["conf"] = round(self.conf, 3)
        return d


@dataclass
class DecoderState:
    """给前端展示用的实时状态。"""
    candidate: str = ""
    conf: float = 0.0
    steps: int = 0

    def to_dict(self) -> dict:
        return {"candidate": self.candidate, "conf": round(self.conf, 3), "steps": self.steps}


class StreamingGlossDecoder:
    def __init__(
        self,
        vocab: list[str],
        idle_index: int = 0,
        threshold: float = 0.55,
        ema: float = 0.6,          # 新值的权重，1.0 = 不做平滑
        min_steps: int = 4,
        cooldown_sec: float = 0.5,
        repeat_gap_steps: int = 2,
        idle_labels: tuple[str, ...] = ("<idle>", "_idle", "idle", "背景", "无"),
    ) -> None:
        if not vocab:
            raise ValueError("vocab 不能为空")
        self.vocab = list(vocab)
        self.idle_index = idle_index
        self.threshold = threshold
        self.ema = ema
        self.min_steps = min_steps
        self.cooldown_sec = cooldown_sec
        self.repeat_gap_steps = repeat_gap_steps
        self.idle_labels = set(idle_labels)

        self._smooth: list[float] | None = None
        self._cand: int | None = None
        self._steps = 0
        self._start_t = 0.0
        self._conf_acc: list[float] = []
        self._last_emit_t = -1e9
        self._last_gloss: str | None = None
        self._idle_steps = 10 ** 6
        self.state = DecoderState()

    # ------------------------------------------------------------------
    def reset(self) -> None:
        self._smooth = None
        self._cand = None
        self._steps = 0
        self._conf_acc.clear()
        self._idle_steps = 10 ** 6
        self.state = DecoderState()

    def _is_idle(self, idx: int) -> bool:
        return idx == self.idle_index or self.vocab[idx] in self.idle_labels

    def update(self, t: float, probs) -> list[GlossEvent]:
        """喂一次分类概率（长度 = len(vocab)），返回本次新产生的事件（通常为空）。"""
        probs = [float(p) for p in probs]
        if len(probs) != len(self.vocab):
            raise ValueError(f"probs 长度 {len(probs)} 与 vocab {len(self.vocab)} 不一致")

        if self._smooth is None:
            self._smooth = probs
        elif self.ema >= 1.0:
            self._smooth = probs          # ema=1.0 表示不平滑
        else:
            a = max(0.0, min(1.0, self.ema))
            self._smooth = [a * p + (1 - a) * s for p, s in zip(probs, self._smooth)]

        idx = max(range(len(self._smooth)), key=lambda i: self._smooth[i])
        conf = self._smooth[idx]

        if self._is_idle(idx) or conf < self.threshold:
            self._cand = None
            self._steps = 0
            self._conf_acc.clear()
            self._idle_steps += 1
            self.state = DecoderState()
            return []

        self._idle_steps = 0
        if idx == self._cand:
            self._steps += 1
            self._conf_acc.append(conf)
        else:
            self._cand = idx
            self._steps = 1
            self._start_t = t
            self._conf_acc = [conf]

        self.state = DecoderState(candidate=self.vocab[idx], conf=conf, steps=self._steps)

        if self._steps < self.min_steps:
            return []
        if t - self._last_emit_t < self.cooldown_sec:
            return []
        if self.vocab[idx] == self._last_gloss and self._idle_steps < self.repeat_gap_steps:
            return []

        event = GlossEvent(
            gloss=self.vocab[idx],
            start=self._start_t,
            end=t,
            conf=sum(self._conf_acc) / len(self._conf_acc),
        )
        self._last_emit_t = t
        self._last_gloss = event.gloss
        self._cand = None
        self._steps = 0
        self._conf_acc.clear()
        self.state = DecoderState()
        return [event]

    def flush(self, t: float) -> list[GlossEvent]:
        """视频结束时调用：把还挂着但没达到最短时长的候选丢弃（宁缺毋滥）。"""
        return []
