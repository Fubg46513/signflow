"""手语活动分段与"视觉单元"聚类。

为什么要这个模块：
    真实新闻画面里，手语者不是一直在打手语——有停顿、有口播、有镜头切换。
    直接拿固定滑窗去分类，等于把"停顿"也当成一个词。

    这个模块做两件事：
        1. 用双手运动能量切出"真正在打手语"的片段（activity-based segmentation）
        2. 把这些片段的姿态描述子聚类，得到若干个反复出现的"动作单元"
           —— 也就是 gloss-free 方法里常说的 visual unit / 伪 gloss

    注意：单元编号（单元 1/2/3）是无监督聚类的结果，**不是中文词**。
    要变成真正的词，必须用带 gloss 标注的数据做映射。
"""

from __future__ import annotations

import numpy as np

from .keypoints import SLICE_LEFT, SLICE_RIGHT, validate
from .normalize import CONF_TH, normalize_sequence

WRIST_L = 15          # pose 段里的左腕
WRIST_R = 16
ELBOW_L = 13
ELBOW_R = 14


def _smooth(x: np.ndarray, win: int) -> np.ndarray:
    win = max(1, int(win) | 1)  # 奇数
    if win <= 1 or len(x) < win:
        return x
    k = np.ones(win, dtype=np.float32) / win
    pad = win // 2
    return np.convolve(np.pad(x, pad, mode="edge"), k, mode="valid")


def hand_activity(kps: np.ndarray, fps: float, smooth_sec: float = 0.25) -> np.ndarray:
    """逐帧手部运动能量，单位是"肩宽 / 秒"。与人的远近、站位无关。

    取双手腕的位移（pose 段里的腕点，比 hand 段更稳），
    加上指尖到手腕的开合速度，用来区分"手在动"和"手型在变"。
    """
    kps = validate(kps)
    seq = normalize_sequence(kps)
    T = len(seq)
    if T < 2:
        return np.zeros((T,), dtype=np.float32)

    def disp(idx: int) -> np.ndarray:
        xy = seq[:, idx, :3]
        conf = seq[:, idx, 3]
        ok = conf > CONF_TH
        d = np.zeros(T, dtype=np.float32)
        diff = np.linalg.norm(np.diff(xy, axis=0), axis=-1) * fps
        both = ok[1:] & ok[:-1]
        d[1:] = np.where(both, diff, 0.0)
        return d

    w = np.maximum(disp(WRIST_L), disp(WRIST_R))
    # 手型开合：指尖(中指尖 idx=9/30) 到腕的距离变化速度
    shape = np.zeros(T, dtype=np.float32)
    for base in (SLICE_LEFT.start, SLICE_RIGHT.start):
        tip = seq[:, base + 9, :2]
        wr = seq[:, base, :2]
        cf = (seq[:, base + 9, 3] > CONF_TH) & (seq[:, base, 3] > CONF_TH)
        dist = np.linalg.norm(tip - wr, axis=-1)
        dd = np.abs(np.diff(dist)) * fps
        shape[1:] = np.maximum(shape[1:], np.where(cf[1:] & cf[:-1], dd, 0.0))

    raw = 0.7 * w + 0.3 * shape
    return _smooth(raw.astype(np.float32), int(smooth_sec * fps))


def detect_segments(
    activity: np.ndarray,
    fps: float,
    thr: float | None = None,
    min_dur: float = 0.40,
    max_gap: float = 0.30,
    pad: float = 0.10,
) -> list[dict]:
    """把活动曲线切成片段。thr=None 时用分位数自适应阈值。"""
    a = np.asarray(activity, dtype=np.float32)
    T = len(a)
    if T == 0:
        return []
    if thr is None:
        active = a[a > 1e-6]
        base = float(np.percentile(active, 40)) if active.size else 0.0
        thr = max(0.12, base * 0.85)

    mask = a > thr
    # 合并短空档
    gap = int(max_gap * fps)
    i = 0
    while i < T:
        if not mask[i]:
            j = i
            while j < T and not mask[j]:
                j += 1
            if 0 < i and j < T and (j - i) <= gap:
                mask[i:j] = True
            i = j
        else:
            i += 1

    segs: list[dict] = []
    i = 0
    while i < T:
        if mask[i]:
            j = i
            while j < T and mask[j]:
                j += 1
            s = max(0, i - int(pad * fps))
            e = min(T, j + int(pad * fps))
            if (e - s) / fps >= min_dur:
                segs.append({
                    "start": s / fps,
                    "end": e / fps,
                    "peak": float(a[s:e].max()),
                    "energy": float(a[s:e].mean()),
                })
            i = j
        else:
            i += 1
    return segs


def segment_descriptor(kps: np.ndarray, start: float, end: float, fps: float, n: int = 12) -> np.ndarray | None:
    """把一个片段压成一个定长描述子：手的位置轨迹 + 手型开合。

    只用归一化后的相对坐标，所以和人的体型、站位无关。
    """
    seq = normalize_sequence(validate(kps))
    a, b = int(round(start * fps)), int(round(end * fps))
    a, b = max(0, a), min(len(seq), b)
    if b - a < 3:
        return None
    seg = seq[a:b]

    # 均匀重采样到 n 帧
    idx = np.linspace(0, len(seg) - 1, n).round().astype(int)
    seg = seg[idx]

    feats = []
    for i in (WRIST_L, WRIST_R, ELBOW_L, ELBOW_R):
        feats.append(seg[:, i, :2].reshape(-1))
    for base in (SLICE_LEFT.start, SLICE_RIGHT.start):
        wr = seg[:, base, :2]
        tip = seg[:, base + 9, :2]
        openness = np.linalg.norm(tip - wr, axis=-1, keepdims=True)
        feats.append(wr.reshape(-1))
        feats.append(openness.reshape(-1))
    v = np.concatenate(feats).astype(np.float32)
    # 归一化，避免幅度大的维度主导距离
    s = float(np.linalg.norm(v))
    return v / s if s > 1e-6 else None


def cluster_units(descs: list[np.ndarray | None], k: int = 4, iters: int = 60, seed: int = 0):
    """极简 k-means（不引入 sklearn）。返回 (labels, centers)。"""
    valid = [(i, d) for i, d in enumerate(descs) if d is not None]
    labels = [-1] * len(descs)
    if len(valid) < 2:
        return labels, np.zeros((0, 0), np.float32)
    X = np.stack([d for _, d in valid])
    k = max(1, min(k, len(X)))
    rng = np.random.default_rng(seed)
    # k-means++ 初始化
    centers = [X[rng.integers(len(X))]]
    for _ in range(k - 1):
        d2 = np.min(((X[:, None, :] - np.array(centers)[None]) ** 2).sum(-1), axis=1)
        p = d2 / max(d2.sum(), 1e-9)
        centers.append(X[rng.choice(len(X), p=p)])
    C = np.array(centers, dtype=np.float32)

    lab = np.zeros(len(X), dtype=np.int64)
    for _ in range(iters):
        dist = ((X[:, None, :] - C[None]) ** 2).sum(-1)
        new = dist.argmin(1)
        if np.array_equal(new, lab):
            break
        lab = new
        for j in range(k):
            m = lab == j
            if m.any():
                C[j] = X[m].mean(0)

    for (i, _), l in zip(valid, lab):
        labels[i] = int(l)
    return labels, C


def quantize_units(
    kps: np.ndarray,
    fps: float,
    k: int = 6,
    win_sec: float = 0.8,
    stride_sec: float = 0.2,
    min_active: float = 0.6,
    min_unit_sec: float = 0.35,
    seed: int = 0,
) -> dict:
    """把一段连续手语量化成"单元序列"（visual unit / 伪 gloss）。

    流程：滑窗 -> 每个窗口一个姿态描述子 -> k-means 建码本 -> 逐帧贴标签 -> RLE 合并。
    这是 gloss-free 路线里的标准前置步骤：有了离散单元，后面就能像 NLP 一样建模。

    返回的 unit 编号是**聚类编号，不是中文词**。
    """
    kps = validate(kps)
    T = len(kps)
    act = hand_activity(kps, fps)
    if T < int(win_sec * fps) + 2:
        return {"events": [], "centers": np.zeros((0, 0), np.float32),
                "usage": {}, "n_windows": 0, "thr": 0.0, "mean_dist": 0.0}

    thr = float(np.percentile(act[act > 1e-6], 50)) if (act > 1e-6).any() else 0.0

    win = int(win_sec * fps)
    stride = max(1, int(stride_sec * fps))
    starts, descs = [], []
    for s in range(0, T - win + 1, stride):
        if act[s:s + win].mean() < thr * min_active:
            continue
        d = segment_descriptor(kps, s / fps, (s + win) / fps, fps)
        if d is not None:
            starts.append(s)
            descs.append(d)

    if len(descs) < max(3, k):
        return {"events": [], "centers": np.zeros((0, 0), np.float32),
                "usage": {}, "n_windows": len(descs), "thr": thr, "mean_dist": 0.0}

    labels, C = cluster_units(descs, k=k, seed=seed)
    labels = np.asarray(labels, dtype=np.int64)
    X = np.stack(descs)
    dist = np.linalg.norm(X - C[labels], axis=1)

    # 帧级贴标签：每个窗口覆盖 [s, s+stride)，后到的窗口覆盖前一个的尾巴
    frame_lab = np.full(T, -1, dtype=np.int64)
    for s, l in zip(starts, labels):
        frame_lab[s:s + stride] = l
    # 窗口之间的小空隙用前一帧标签补齐，避免序列被切碎
    for i in range(1, T):
        if frame_lab[i] < 0 and frame_lab[i - 1] >= 0:
            frame_lab[i] = frame_lab[i - 1]

    # RLE：连续相同单元合并成事件
    events: list[dict] = []
    i = 0
    while i < T:
        if frame_lab[i] < 0:
            i += 1
            continue
        j = i
        while j < T and frame_lab[j] == frame_lab[i]:
            j += 1
        if (j - i) / fps >= min_unit_sec:
            events.append({
                "unit": int(frame_lab[i]),
                "start": round(i / fps, 3),
                "end": round(j / fps, 3),
                "dist": float(np.mean(dist[labels == frame_lab[i]])) if (labels == frame_lab[i]).any() else 0.0,
            })
        i = j

    usage = {int(u): int((labels == u).sum()) for u in set(labels.tolist())}
    return {
        "events": events,
        "centers": C,
        "usage": usage,
        "n_windows": len(descs),
        "thr": thr,
        "mean_dist": float(dist.mean()),
        "activity": act,
        "frame_lab": frame_lab,
    }
