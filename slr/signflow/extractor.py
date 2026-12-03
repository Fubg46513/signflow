"""骨架提取：MediaPipe -> 73 点统一布局，同时支持两代 API。

mediapipe 现在有两条互不兼容的接口，这个模块都兼容：

    backend="auto"  自动选择
    backend="tasks" 新版 mp.tasks.vision.HolisticLandmarker（mediapipe >= 0.10.15 / 1.x）
                    需要 .task 模型文件，首次运行自动下载到 ~/.cache/signflow/
    backend="legacy" 旧版 mp.solutions.holistic（mediapipe < 0.10.31）

所有第三方 import 都写在方法内，缺依赖时只影响这一个模块，训练/自检仍可运行。
"""

from __future__ import annotations

import os
import time
import urllib.request
from pathlib import Path

import numpy as np

from .keypoints import (
    CHANNELS,
    FACE_IDX,
    N_HAND,
    N_POSE,
    NUM_POINTS,
    SLICE_FACE,
    SLICE_LEFT,
    SLICE_POSE,
    SLICE_RIGHT,
)

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/"
    "holistic_landmarker/float16/1/holistic_landmarker.task"
)


def _cache_dir() -> Path:
    d = Path(os.environ.get("SIGNFLOW_CACHE", Path.home() / ".cache" / "signflow"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def ensure_model(path: str | Path | None = None, quiet: bool = False) -> Path:
    """确保 holistic_landmarker.task 存在，缺失则下载（约 13MB）。"""
    p = Path(path) if path else _cache_dir() / "holistic_landmarker.task"
    if p.exists() and p.stat().st_size > 1_000_000:
        return p
    if not quiet:
        print(f"[下载] {MODEL_URL}\n       -> {p}")
    tmp = p.with_suffix(".part")
    urllib.request.urlretrieve(MODEL_URL, tmp)
    tmp.replace(p)
    return p


class PoseExtractor:
    """一帧 BGR -> [73, 4]。调用签名 (frame, t_sec=None)，t 用于 tasks 的视频时间戳。"""

    def __init__(
        self,
        backend: str = "auto",
        model_complexity: int = 1,
        smooth_landmarks: bool = True,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        refine_face: bool = False,
        static_image_mode: bool = False,
        model_path: str | Path | None = None,
    ) -> None:
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise ImportError(
                "未安装 mediapipe。请执行 pip install mediapipe"
            ) from exc

        self._mp = mp
        self.backend = self._pick_backend(backend)
        self._video_mode = not static_image_mode
        self._t_ms = 0
        self._last_t_ms = -1

        if self.backend == "legacy":
            self._inner = mp.solutions.holistic.Holistic(
                static_image_mode=static_image_mode,
                model_complexity=model_complexity,
                smooth_landmarks=smooth_landmarks,
                refine_face_landmarks=refine_face,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
        else:
            from mediapipe.tasks import python as mp_py
            from mediapipe.tasks.python import vision

            path = ensure_model(model_path)
            options = vision.HolisticLandmarkerOptions(
                base_options=mp_py.BaseOptions(model_asset_path=str(path)),
                running_mode=vision.RunningMode.IMAGE if static_image_mode else vision.RunningMode.VIDEO,
                min_pose_detection_confidence=min_detection_confidence,
                min_pose_landmarks_confidence=min_tracking_confidence,
                min_hand_landmarks_confidence=min_tracking_confidence,
                min_face_detection_confidence=min_detection_confidence,
                min_face_landmarks_confidence=min_tracking_confidence,
                output_face_blendshapes=False,
                output_segmentation_mask=False,
            )
            self._inner = vision.HolisticLandmarker.create_from_options(options)

    # ------------------------------------------------------------------
    @staticmethod
    def _pick_backend(backend: str) -> str:
        import mediapipe as mp

        if backend in ("legacy", "solutions"):
            return "legacy"
        if backend in ("tasks", "new"):
            return "tasks"
        if hasattr(mp, "solutions"):
            return "legacy"
        if hasattr(mp, "tasks"):
            return "tasks"
        raise RuntimeError("当前 mediapipe 版本既不支持 solutions 也不支持 tasks")

    # ------------------------------------------------------------------
    def __call__(self, frame_bgr: np.ndarray, t_sec: float | None = None) -> np.ndarray:
        import cv2

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if self.backend == "legacy":
            rgb.flags.writeable = False
            return pack_result(self._inner.process(rgb))

        mp = self._mp
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        if self._video_mode:
            t_ms = int(t_sec * 1000) if t_sec is not None else self._t_ms + 33
            t_ms = max(t_ms, self._last_t_ms + 1)  # 必须严格递增，否则底层会报错
            self._last_t_ms = t_ms
            self._t_ms = t_ms
            res = self._inner.detect_for_video(image, t_ms)
        else:
            res = self._inner.detect(image)
        return pack_result(res)

    def close(self) -> None:
        try:
            self._inner.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _lm_list(obj):
    """兼容 legacy 的 .landmark 包装与 tasks 的直接 list。"""
    if obj is None:
        return None
    return getattr(obj, "landmark", obj)


def pack_result(result) -> np.ndarray:
    """把两代 API 的结果统一打成 [73, 4]。"""
    out = np.zeros((NUM_POINTS, CHANNELS), dtype=np.float32)

    pose = _lm_list(getattr(result, "pose_landmarks", None))
    if pose is not None and len(pose) >= N_POSE:
        for i in range(N_POSE):
            lm = pose[i]
            vis = getattr(lm, "visibility", 1.0)
            out[i] = (lm.x, lm.y, lm.z, 1.0 if vis is None else float(vis))

    for landmarks, sl in (
        (_lm_list(getattr(result, "left_hand_landmarks", None)), SLICE_LEFT),
        (_lm_list(getattr(result, "right_hand_landmarks", None)), SLICE_RIGHT),
    ):
        if landmarks is not None and len(landmarks) >= N_HAND:
            for i in range(N_HAND):
                lm = landmarks[i]
                out[sl.start + i] = (lm.x, lm.y, lm.z, 1.0)

    face = _lm_list(getattr(result, "face_landmarks", None))
    if face is not None:
        n = len(face)
        for j, fi in enumerate(FACE_IDX):
            if fi < n:
                lm = face[fi]
                out[SLICE_FACE.start + j] = (lm.x, lm.y, lm.z, 1.0)

    return out


_HAND_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]


def annotate(frame_bgr: np.ndarray, kps: np.ndarray, thickness: int = 2) -> np.ndarray:
    """画出骨架，预览/调试用。"""
    import cv2

    h, w = frame_bgr.shape[:2]
    img = frame_bgr

    def pt(i):
        return int(kps[i, 0] * w), int(kps[i, 1] * h)

    def ok(i):
        return kps[i, 3] > 0.3

    for start, end, color in (
        (SLICE_POSE.start, SLICE_POSE.stop, (230, 230, 230)),
        (SLICE_LEFT.start, SLICE_LEFT.stop, (0, 200, 255)),
        (SLICE_RIGHT.start, SLICE_RIGHT.stop, (0, 140, 255)),
    ):
        for i in range(start, end):
            if ok(i):
                cv2.circle(img, pt(i), thickness + 1, color, -1)
        if start != SLICE_POSE.start:
            for a, b in _HAND_EDGES:
                if ok(start + a) and ok(start + b):
                    cv2.line(img, pt(start + a), pt(start + b), color, thickness)

    for a, b in [(11, 13), (13, 15), (12, 14), (14, 16), (11, 12)]:
        if ok(a) and ok(b):
            cv2.line(img, pt(a), pt(b), (200, 200, 200), thickness)
    return img
