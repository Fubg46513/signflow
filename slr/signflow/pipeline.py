"""端到端流水线：视频帧 -> 关键点 -> 归一化 -> 模型 -> gloss 事件。

对外只有两个方法：
    pipe.step(frame_bgr, t)   -> dict(t, kps, events, state, probs)
    pipe.close()

时间戳一律用"相对视频第一帧的秒数"，由调用方传入，这样文件、摄像头、RTSP 三种
源的行为完全一致，导出的 gloss 时间轴也能直接对齐到原视频。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .decoder import StreamingGlossDecoder
from .extractor import PoseExtractor
from .keypoints import NUM_POINTS, validate
from .normalize import normalize_sequence, pose_quality, to_model_input


@dataclass
class PipelineConfig:
    # 时序窗口
    seq_len: int = 40          # 送进模型的帧数（25fps 下约 1.6 秒）
    stride: int = 3            # 每 N 帧推理一次，越大越省 CPU、延迟越高
    buf_sec: float = 4.0       # 环形缓冲保留的原始关键点时长
    # 解码
    threshold: float = 0.55
    ema: float = 0.6
    min_steps: int = 4
    cooldown_sec: float = 0.5
    # 其它
    fps_assumed: float = 25.0


class SignPipeline:
    def __init__(
        self,
        weights: str | Path | None = None,
        vocab: list[str] | None = None,
        config: PipelineConfig | None = None,
        device: str = "cpu",
        extractor: PoseExtractor | None = None,
    ) -> None:
        self.cfg = config or PipelineConfig()
        self.device = device
        self.extractor = extractor or PoseExtractor()
        self.model = None
        self.vocab = vocab or []
        self._torch = None

        if weights is not None and Path(weights).exists():
            self._load_model(weights)

        self._buf: deque[tuple[float, np.ndarray]] = deque(
            maxlen=int(self.cfg.buf_sec * self.cfg.fps_assumed)
        )
        self._frame_idx = 0
        self._build_decoder()
        self.events = []

    # ------------------------------------------------------------------
    def _build_decoder(self) -> None:
        self.decoder = StreamingGlossDecoder(
            self.vocab or ["<idle>"],
            threshold=self.cfg.threshold,
            ema=self.cfg.ema,
            min_steps=self.cfg.min_steps,
            cooldown_sec=self.cfg.cooldown_sec,
        )

    def _load_model(self, path: str | Path) -> None:
        import torch

        from .model import load_checkpoint

        self._torch = torch
        self.model, self.vocab, meta = load_checkpoint(path, device=self.device)
        for k in ("seq_len", "threshold", "ema", "min_steps"):
            if k in meta:
                setattr(self.cfg, k, meta[k])

    # ------------------------------------------------------------------
    def step(self, frame_bgr: np.ndarray, t: float) -> dict:
        kps = self.extractor(frame_bgr, t)
        self._buf.append((t, kps))
        self._frame_idx += 1

        out = {
            "t": t,
            "kps": kps,
            "events": [],
            "state": self.decoder.state.to_dict(),
            "probs": None,
            "quality": 0.0,
        }
        if self.model is None:
            return out

        if self._frame_idx % self.cfg.stride != 0:
            return out

        window = self._window()
        if window is None:
            return out

        quality = pose_quality(window)
        out["quality"] = quality
        if quality < 0.2:  # 画面里没检测到人，直接跳过推理，避免乱报
            return out

        probs = self._infer(window)
        out["probs"] = probs
        events = self.decoder.update(t, probs)
        if events:
            self.events.extend(events)
        out["events"] = events
        out["state"] = self.decoder.state.to_dict()
        return out

    # ------------------------------------------------------------------
    def _window(self) -> np.ndarray | None:
        if len(self._buf) < self.cfg.seq_len:
            return None
        frames = list(self._buf)[-self.cfg.seq_len:]
        seq = np.stack([f[1] for f in frames], axis=0)
        return normalize_sequence(validate(seq))

    def _infer(self, window: np.ndarray) -> list[float]:
        import torch

        x = to_model_input(window)[None]  # [1, T, C, P]
        with torch.no_grad():
            logits = self.model(torch.from_numpy(x).float().to(self.device))
            probs = torch.softmax(logits, dim=-1)[0].cpu().numpy().tolist()
        return probs

    # ------------------------------------------------------------------
    def gloss_sequence(self) -> list[str]:
        return [e.gloss for e in self.events]

    def close(self) -> None:
        try:
            self.extractor.close()
        except Exception:
            pass


def offline_run(video_path: str, weights: str, stride: int | None = None) -> dict:
    """离线跑一个视频文件，返回完整结果（导出 json / 评测用）。"""
    from .sources import frame_iter, open_source

    cap, info = open_source(video_path)
    pipe = SignPipeline(weights=weights)
    if stride:
        pipe.cfg.stride = max(1, int(stride))

    logs = []
    idx = 0
    try:
        for idx, t, frame in frame_iter(cap, info, realtime=False):
            out = pipe.step(frame, t)
            for e in out["events"]:
                logs.append(e.to_dict())
    finally:
        cap.release()
        pipe.close()

    return {
        "video": str(video_path),
        "fps": info.fps,
        "frames": idx + 1 if idx else 0,
        "gloss": logs,
        "text": " ".join(g["gloss"] for g in logs),
    }
