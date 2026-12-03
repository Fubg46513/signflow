"""CSL demo 的渲染原语：骨架叠加 + 视频编码。

单独拆出来是为了让 `csl_demo.py` 不依赖 `make_demo.py`——后者会 import
`virtual_signer` 和 `signflow.pipeline`（mediapipe），而跑真实视频 demo
根本用不到那套虚拟手语者管线。复现一个 demo 只需要 numpy / opencv /
pillow / imageio-ffmpeg。
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np


class VideoSink:
    """优先用 ffmpeg 编 H.264（浏览器可直接播放），没有就退回 OpenCV mp4v。"""

    def __init__(self, path: Path, width: int, height: int, fps: int = 25):
        self.path = path
        self.mode = "cv2"
        self.proc = None
        self.vw = None
        try:
            import imageio_ffmpeg

            exe = imageio_ffmpeg.get_ffmpeg_exe()
            cmd = [
                exe, "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
                "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
            ]
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            self.mode = "ffmpeg"
        except Exception:
            import cv2 as _cv2

            self.vw = _cv2.VideoWriter(str(path), _cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    def write(self, bgr: np.ndarray) -> None:
        if self.mode == "ffmpeg":
            self.proc.stdin.write(np.ascontiguousarray(bgr).tobytes())
        else:
            self.vw.write(bgr)

    def close(self) -> None:
        if self.mode == "ffmpeg":
            self.proc.stdin.close()
            self.proc.wait()
        else:
            self.vw.release()


def overlay_skeleton(img_bgr: np.ndarray, kps: np.ndarray, neck: bool = True) -> np.ndarray:
    """在画面上叠一层细骨架。

    kps[i,3] 是置信度；真实素材里手常常出画（特写镜头），
    这一步必须按置信度跳过缺失点，否则会连出一条指向左上角的假线。
    """
    import cv2

    h, w = img_bgr.shape[:2]
    out = img_bgr.copy()

    def ok(i: int) -> bool:
        """点可用 = 置信度够 + 坐标在画面内 + 不是"缺失点"占位。

        两个坑叠在一起：
        1) CSL-Daily 的 .pose 把缺失点写成像素 (1, 1, 1.0) 而不是 (0, 0, 0)，
           所以 pose_convert 里 `sum != 0` 的判定把它们当成有效点、conf 给了 1.0。
        2) 坐标归一化后 (1/w, 1/h) ≈ 0.001，正好落在 [0,1] 里，只看范围拦不住。
        不排掉这两类，骨架就会从人身上连一条线到画面左上角。
        """
        if float(kps[i, 3]) <= 0.3:
            return False
        x, y = float(kps[i, 0]), float(kps[i, 1])
        if x < 0.005 and y < 0.005:
            return False
        return 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0

    def pt(i):
        return int(kps[i, 0] * w), int(kps[i, 1] * h)

    CY = (255, 214, 96)          # BGR
    overlay = out.copy()
    pose_edges = ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16)) if not neck else \
        ((0, 11), (0, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16))
    for a, b in pose_edges:
        if ok(a) and ok(b):
            cv2.line(overlay, pt(a), pt(b), CY, 2, cv2.LINE_AA)
    edges = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
             (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
             (15, 16), (13, 17), (17, 18), (18, 19), (19, 20))

    def imputed(i: int) -> bool:
        """补齐出来的点：坐标可用但不是真观测（conf 约 0.1）。"""
        return 0.05 < float(kps[i, 3]) <= 0.3

    for base in (25, 46):
        for a, b in edges:
            ia, ib = base + a, base + b
            if ok(ia) and ok(ib):
                cv2.line(overlay, pt(ia), pt(ib), (255, 186, 120), 1, cv2.LINE_AA)
            elif imputed(ia) and imputed(ib):
                # 暗色细线：告诉观众这只手是"按腕点补齐的估计值"，不是实测
                cv2.line(overlay, pt(ia), pt(ib), (120, 110, 96), 1, cv2.LINE_AA)
    for i in (11, 12, 13, 14, 15, 16):
        if ok(i):
            cv2.circle(overlay, pt(i), 3, CY, -1, cv2.LINE_AA)
    mask = np.zeros(img_bgr.shape[:2], dtype=np.uint8)
    for a, b in pose_edges:
        if ok(a) and ok(b):
            cv2.line(mask, pt(a), pt(b), 255, 3, cv2.LINE_AA)
    for base in (25, 46):
        for a, b in edges:
            if ok(base + a) and ok(base + b):
                cv2.line(mask, pt(base + a), pt(base + b), 255, 2, cv2.LINE_AA)
    m = (mask[..., None] > 0).astype(np.float32) * 0.55
    return (out * (1 - m) + overlay * m).astype(np.uint8)
