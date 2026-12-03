"""关键点归一化与时序处理。

为什么要做这一步：
    原始坐标是"图像坐标"，人站远站近、站左站右，数值全都不一样。
    直接喂网络，模型会去学"人在画面哪个位置"，而不是学"手怎么动"。

做法：
    1. 时间轴重采样到固定 fps（掉帧/不同成像设备都能对齐）
    2. 每帧以双肩中点为原点、肩宽为单位缩放 -> 与尺度、位置无关
    3. 缺失点置零并保留 conf 通道，让网络自己学"这里没观测到"
"""

from __future__ import annotations

import numpy as np

from .keypoints import (
    CHANNELS,
    IDX_SHOULDER_L,
    IDX_SHOULDER_R,
    NUM_POINTS,
    SLICE_FACE,
    SLICE_LEFT,
    SLICE_POSE,
    SLICE_RIGHT,
    validate,
)

CONF_TH = 0.3       # 低于这个置信度视为缺失
CLIP_RANGE = 4.0    # 归一化后裁剪，抑制个别离谱点


def resample_time(seq: np.ndarray, src_fps: float, dst_fps: float) -> np.ndarray:
    """按时间线性重采样。seq: [T, P, C]"""
    seq = validate(seq)
    if src_fps <= 0 or dst_fps <= 0:
        return seq
    t_src = len(seq)
    if t_src < 2:
        return seq
    duration = (t_src - 1) / float(src_fps)
    t_dst = int(round(duration * dst_fps)) + 1
    if t_dst == t_src:
        return seq
    src_t = np.linspace(0.0, duration, t_src)
    dst_t = np.linspace(0.0, duration, t_dst)
    out = np.empty((t_dst, seq.shape[1], seq.shape[2]), dtype=np.float32)
    for p in range(seq.shape[1]):
        for c in range(seq.shape[2]):
            out[:, p, c] = np.interp(dst_t, src_t, seq[:, p, c])
    return out


IDX_WRIST_L = 15   # pose 段内的左右腕，用于手部缺失时的落点
IDX_WRIST_R = 16


def _nearest_valid(t: np.ndarray, ok: np.ndarray) -> np.ndarray | None:
    """每个时刻映射到最近的有效时刻下标；全无效返回 None。"""
    idx = np.nonzero(ok)[0]
    if len(idx) == 0:
        return None
    pos = np.searchsorted(idx, t)
    nxt = idx[np.clip(pos, 0, len(idx) - 1)]
    prv = idx[np.clip(pos - 1, 0, len(idx) - 1)]
    return np.where(np.abs(t - nxt) <= np.abs(t - prv), nxt, prv)


def _fill_points(res: np.ndarray, sl: slice) -> None:
    """逐点补齐：每个关节单独找最近的有效帧。

    躯干这里必须逐点补——肩是 100%，腕却经常只剩 0.1 的置信度，
    分段级的"整段有没有人"判断会把腕的空洞漏过去。
    """
    t = np.arange(res.shape[0])
    for p in range(sl.start, sl.stop):
        ok = res[:, p, 3] > CONF_TH
        if ok.all():
            continue
        src = _nearest_valid(t, ok)
        if src is None:
            continue
        bad = ~ok
        res[bad, p, :3] = res[src[bad], p, :3]
        res[bad, p, 3] = 0.1


def _fill_gaps(res: np.ndarray, sl: slice, wrist: int) -> None:
    """分段补齐手部：搬用最近一帧的手型，但把它的腕对齐到当前帧的腕点。

    为什么不能直接抄：21 个点必须来自同一帧才是合法手型（逐点抄会拼出不可能的手），
    但整帧原样搬过来会让手"冻"在旧位置上，而手臂还在动 —— 50% 的帧缺失，
    这样等于给模型喂"手臂在走、手不动的"矛盾信号。
    所以只搬手型（相对腕的偏移），再按当前腕点重新落位。
    """
    a, b = sl.start, sl.stop
    ok = (res[:, sl, 3] > CONF_TH).any(axis=1)
    bad = ~ok

    if not ok.any():                        # 整段没见过这只手：退化成一个落在腕上的点
        res[:, a:b, :3] = res[:, wrist:wrist + 1, :3]
        res[:, a:b, 3] = 0.1
        return
    if not bad.any():
        return

    src = _nearest_valid(np.arange(len(ok)), ok)
    shape = res[src[bad], a:b, :3] - res[src[bad], a:a + 1, :3]   # 手型 = 相对腕的偏移
    res[bad, a:b, :3] = shape + res[bad, wrist:wrist + 1, :3]      # 按当前腕重新落位
    res[bad, a:b, 3] = 0.1


def normalize_sequence(seq: np.ndarray, fill_hands: bool = True) -> np.ndarray:
    """逐帧做"肩中心 + 肩宽"归一化。seq: [T, 73, 4] -> 同形状。

    fill_hands: 手部/面部缺失帧用最近有效帧补齐（训练与推理必须一致）。
    """
    seq = validate(seq)
    xyz = seq[..., :3].copy()
    conf = seq[..., 3].copy()
    T = seq.shape[0]
    valid = conf > CONF_TH

    root = np.zeros((T, 3), dtype=np.float32)
    scale = np.ones((T,), dtype=np.float32)

    l, r = IDX_SHOULDER_L, IDX_SHOULDER_R
    both = valid[:, l] & valid[:, r]
    root[both] = (xyz[both, l] + xyz[both, r]) / 2.0
    scale[both] = np.linalg.norm(xyz[both, l, :2] - xyz[both, r, :2], axis=-1)

    # 肩上不可见时的退路：用该帧所有有效点的均值 / 分布范围
    for t in np.nonzero(~both)[0]:
        v = valid[t]
        if v.any():
            root[t] = xyz[t, v].mean(axis=0)
            spread = xyz[t, v, :2].std(axis=0).mean()
            scale[t] = spread * 3.0 if spread > 1e-3 else 1.0
        else:
            root[t] = 0.0
            scale[t] = 1.0

    scale = np.clip(scale, 1e-3, None)
    out = xyz.copy()
    out = (out - root[:, None, :]) / scale[:, None, None]
    out = np.clip(out, -CLIP_RANGE, CLIP_RANGE)

    # 缺失点清零，避免 0 坐标被误读成"手在画面左上角"
    out[~valid] = 0.0

    res = np.empty((T, NUM_POINTS, CHANNELS), dtype=np.float32)
    res[..., :3] = out
    res[..., 3] = np.clip(conf, 0.0, 1.0)

    if fill_hands:
        _fill_points(res, SLICE_POSE)          # 先补躯干（腕是手部的锚点）
        _fill_gaps(res, SLICE_LEFT, wrist=IDX_WRIST_L)
        _fill_gaps(res, SLICE_RIGHT, wrist=IDX_WRIST_R)
        _fill_points(res, SLICE_FACE)
    return res


def to_model_input(window: np.ndarray) -> np.ndarray:
    """[T, P, C] -> [T, C, P]，即模型要的 [时间, 通道, 关节点]。"""
    w = validate(window)
    return np.transpose(w, (0, 2, 1)).astype(np.float32)


def fix_length(seq: np.ndarray, seq_len: int, mode: str = "center") -> np.ndarray:
    """把序列变成固定长度。

    mode="center"  居中裁剪 / 末尾补最后一帧（离线单样本，训练和孤立词推理用）
    mode="tail"    取最后 seq_len 帧（流式窗口用）
    """
    seq = validate(seq)
    T = len(seq)
    if T == 0:
        return np.zeros((seq_len, NUM_POINTS, CHANNELS), dtype=np.float32)

    if T < seq_len:
        pad = np.repeat(seq[-1:], seq_len - T, axis=0)
        return np.concatenate([seq, pad], axis=0)

    if T == seq_len:
        return seq

    if mode == "tail":
        return seq[-seq_len:]
    start = (T - seq_len) // 2
    return seq[start:start + seq_len]


def augment(seq: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """轻量数据增强：时间抖动 + 幅度缩放 + 关节丢弃 + 噪声。

    刻意不做"随机裁剪"——手语的动作时长本身就是判别信息的一部分。
    """
    seq = validate(seq).copy()
    T = len(seq)

    # 时间重采样（0.8x ~ 1.2x）
    factor = rng.uniform(0.8, 1.2)
    idx = np.clip((np.arange(T) * factor).astype(np.int64), 0, T - 1)
    seq = seq[idx]

    # 整体幅度缩放（模拟离镜头远近造成的归一化残差）
    seq[..., :3] *= rng.uniform(0.9, 1.1)

    # 随机丢关节（模拟遮挡）
    if rng.random() < 0.5:
        drop = rng.random(seq.shape[1]) < 0.08
        seq[:, drop, :3] = 0.0
        seq[:, drop, 3] = 0.0

    # 高斯噪声
    seq[..., :3] += rng.normal(0, 0.01, size=seq[..., :3].shape).astype(np.float32)
    return seq


def pose_quality(seq: np.ndarray) -> float:
    """粗略评估这段关键点"能不能用"：有效点比例。低于 0.3 基本是没检测到人。"""
    if len(seq) == 0:
        return 0.0
    v = seq[..., 3] > CONF_TH
    return float(v[:, SLICE_POSE].any(axis=1).mean())
