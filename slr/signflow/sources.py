"""视频源：摄像头 / 本地文件 / RTSP 统一成同一个接口。

约定：时间戳 = 相对第一帧的秒数。摄像头按实际帧率累加，文件按元数据帧率换算，
这样"同一段动作"在两种源下的 time 轴语义一致，gloss 输出可以直接对齐。
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2


@dataclass
class SourceInfo:
    fps: float
    is_stream: bool
    width: int
    height: int


def open_source(src: str | int) -> tuple[cv2.VideoCapture, SourceInfo]:
    """src: 0/1.. 摄像头索引、"path/to.mp4"、或 rtsp:// 地址。"""
    if isinstance(src, str) and src.isdigit():
        src = int(src)

    if isinstance(src, int):
        cap = cv2.VideoCapture(src, cv2.CAP_DSHOW) if _is_windows() else cv2.VideoCapture(src)
        if not cap.isOpened():  # 某些后端不认 CAP_DSHOW，退回默认
            cap = cv2.VideoCapture(src)
        is_stream = True
    else:
        cap = cv2.VideoCapture(str(src))
        is_stream = str(src).lower().startswith(("rtsp://", "rtmp://", "http://", "https://"))

    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频源：{src}")

    if is_stream:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # 直播源只保留最新帧，降低延迟

    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    if fps <= 1 or fps > 240:
        fps = 30.0 if is_stream else 25.0

    info = SourceInfo(
        fps=float(fps),
        is_stream=is_stream,
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
    )
    return cap, info


def frame_iter(cap: cv2.VideoCapture, info: SourceInfo, realtime: bool = True):
    """逐帧产出 (index, t_seconds, frame)。realtime=True 时按源帧率节流。"""
    idx = 0
    t0 = time.perf_counter()
    fps = info.fps or 25.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = idx / fps
        if realtime and info.is_stream:
            target = t
            drift = (time.perf_counter() - t0) - target
            if drift < 0:
                time.sleep(min(-drift, 0.05))
        yield idx, t, frame
        idx += 1


def _is_windows() -> bool:
    import sys

    return sys.platform.startswith("win")
