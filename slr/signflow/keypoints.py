"""关键点布局定义。

统一布局（共 73 点），是整条流水线唯一的"契约"：
    [0,25)   pose 上半身 25 点  -> MediaPipe Pose 的 0..24
    [25,46)  左手 21 点         -> MediaPipe Hand 的 0..20
    [46,67)  右手 21 点
    [67,73)  面部 6 点          -> 口型/眉毛，承载"非手动特征"

每点 4 通道：(x, y, z, conf)，坐标是 MediaPipe 的归一化图像坐标（y 向下）。
**任何模块不要自己改这个布局**，要改先改这里并同步 meta.json。
"""

from __future__ import annotations

import numpy as np

# ---- 各部分点数 ----
N_POSE = 25
N_HAND = 21
FACE_IDX = (61, 291, 13, 14, 105, 334)  # 左右嘴角、上下唇、左右眉
N_FACE = len(FACE_IDX)

NUM_POINTS = N_POSE + 2 * N_HAND + N_FACE  # 73
CHANNELS = 4  # x, y, z, conf

# ---- 切片，供各模块统一取用 ----
SLICE_POSE = slice(0, N_POSE)
SLICE_LEFT = slice(N_POSE, N_POSE + N_HAND)
SLICE_RIGHT = slice(N_POSE + N_HAND, N_POSE + 2 * N_HAND)
SLICE_FACE = slice(N_POSE + 2 * N_HAND, NUM_POINTS)

# ---- 归一化用的锚点（都在 pose 段内）----
IDX_SHOULDER_L = 11
IDX_SHOULDER_R = 12
IDX_NOSE = 0

# ---- 左右手镜像映射：用于数据增强时做水平翻转 ----
# 翻转图像时，左手点变成右手点，必须连同 x 坐标一起交换，否则语义就错了。
MIRROR_PAIRS = [
    # 躯干/面部（pose 段内左右对称点）
    (1, 4), (2, 5), (3, 6), (7, 8),  # 眼、耳
    (9, 10),                          # 嘴角
    (11, 12),                         # 肩
    (13, 14),                         # 肘
    (15, 16),                         # 腕
    (17, 18), (19, 20), (21, 22),     # 小指/食指/拇指根部
    (23, 24),                         # 髋
]


def empty_frame() -> np.ndarray:
    """一帧"什么都没有"的关键点。"""
    return np.zeros((NUM_POINTS, CHANNELS), dtype=np.float32)


def validate(seq: np.ndarray) -> np.ndarray:
    """校验并规范成 [T, 73, 4] float32。"""
    seq = np.asarray(seq, dtype=np.float32)
    if seq.ndim != 3:
        raise ValueError(f"关键点序列维度应为 [T, {NUM_POINTS}, {CHANNELS}]，收到 {seq.shape}")
    if seq.shape[1] != NUM_POINTS or seq.shape[2] < CHANNELS:
        raise ValueError(f"关键点形状不符：期望 [T, {NUM_POINTS}, {CHANNELS}]，收到 {seq.shape}")
    return np.nan_to_num(seq[:, :, :CHANNELS], nan=0.0, posinf=0.0, neginf=0.0)


def mirror(seq: np.ndarray) -> np.ndarray:
    """水平镜像一整个序列（增强用）。会交换左右手并翻转 x 坐标。"""
    seq = validate(seq).copy()
    seq[..., 0] = 1.0 - seq[..., 0]
    # pose 段内左右对称点互换
    pose = seq[:, SLICE_POSE].copy()
    for a, b in MIRROR_PAIRS:
        pose[:, a], pose[:, b] = seq[:, SLICE_POSE][:, b].copy(), seq[:, SLICE_POSE][:, a].copy()
    seq[:, SLICE_POSE] = pose
    # 左右手整体互换
    left = seq[:, SLICE_LEFT].copy()
    right = seq[:, SLICE_RIGHT].copy()
    seq[:, SLICE_LEFT] = right
    seq[:, SLICE_RIGHT] = left
    # face 段也对称一下
    face = seq[:, SLICE_FACE].copy()
    seq[:, SLICE_FACE] = face[:, ::-1]
    return seq
