"""虚拟手语者：用几何方式合成"人"的 73 点关键点，并把它画成一张可被 MediaPipe 检测的图像。

为什么需要它：
    本机没有摄像头、也没有可公开使用的真人手语视频。为了演示"视频 -> gloss"的端到端链路，
    这里用程序生成一个比例接近真人的虚拟人，渲染成视频，再让真实的 MediaPipe 去提骨架。
    这样 demo 走的是和生产环境完全一致的路径（解码 -> 检测 -> 归一化 -> 模型 -> 流式解码）。

坐标：像素坐标 (x 向右, y 向下)，画布 640x720。
注意左右语义：面向镜头的人，其右手出现在画面左侧。MediaPipe 的 left/right 也是按"人的左右"命名，
所以画面右侧那只手在 MP 里是 left_hand。这里统一按"画布左右"生成，映射由 extractor 的索引决定，
训练与推理都用同一份映射，不会错。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from signflow.keypoints import NUM_POINTS, SLICE_LEFT, SLICE_POSE, SLICE_RIGHT

W, H = 640, 720
L_UPPER, L_FORE = 120.0, 112.0


@dataclass
class Body:
    shoulder_l: tuple[float, float]
    shoulder_r: tuple[float, float]
    hip_l: tuple[float, float]
    hip_r: tuple[float, float]
    head: tuple[float, float]
    head_r: float
    knee_l: tuple[float, float]
    knee_r: tuple[float, float]
    ankle_l: tuple[float, float]
    ankle_r: tuple[float, float]


def make_body(rng: np.random.Generator, dx: float = 0.0, dy: float = 0.0, scale: float = 1.0) -> Body:
    cx = W / 2 + dx
    sy = 300 + dy

    def p(x, y):
        return (cx + x * scale, sy + y * scale)

    return Body(
        shoulder_l=p(-76, 5),
        shoulder_r=p(76, 5),
        hip_l=p(-46, 172),
        hip_r=p(46, 172),
        head=p(0, -92),
        head_r=46 * scale,
        knee_l=p(-52, 278),
        knee_r=p(52, 278),
        ankle_l=p(-56, 352),
        ankle_r=p(56, 352),
    )


def _ik(shoulder, wrist, l1=L_UPPER, l2=L_FORE, prefer_down=True):
    """二连杆逆运动学，返回肘关节位置。"""
    sx, sy = shoulder
    wx, wy = wrist
    dx, dy = wx - sx, wy - sy
    d0 = math.hypot(dx, dy) or 1e-6
    d = min(max(d0, abs(l1 - l2) + 1e-3), l1 + l2 - 1e-3)
    ux, uy = dx / d0, dy / d0
    a = (l1 * l1 - l2 * l2 + d * d) / (2 * d)
    h = math.sqrt(max(l1 * l1 - a * a, 0.0))
    bx, by = sx + a * ux, sy + a * uy
    nx, ny = -uy, ux
    e1 = (bx + h * nx, by + h * ny)
    e2 = (bx - h * nx, by - h * ny)
    if prefer_down:
        return e1 if e1[1] > e2[1] else e2
    return e1 if e1[1] < e2[1] else e2


def _hand_points(wrist, elbow, scale: float, rng: np.random.Generator, open_ratio: float = 1.0):
    """腕关节处生成 21 个手部点：0=腕，1-4 拇指，5-8 食指，9-12 中指，13-16 无名指，17-20 小指。"""
    wx, wy = wrist
    ex, ey = elbow
    vx, vy = wx - ex, wy - ey
    n = math.hypot(vx, vy) or 1.0
    ux, uy = vx / n, vy / n          # 前臂方向（指向指尖）
    px, py = -uy, ux                 # 垂直方向

    palm = 18 * scale
    f_len = np.array([34, 38, 36, 30], dtype=np.float32) * scale * (0.55 + 0.45 * open_ratio)
    spread = np.array([-0.72, -0.24, 0.24, 0.72]) * scale * 11

    pts = np.zeros((21, 3), dtype=np.float32)
    pts[0] = (wx, wy, 0)
    # 拇指：从腕侧斜伸出
    tb = (wx + px * 0.8 * palm * 0.7, wy + py * 0.8 * palm * 0.7)
    td = (-0.5 * ux - 0.85 * px, -0.5 * uy - 0.85 * py)
    tn = math.hypot(*td) or 1.0
    td = (td[0] / tn, td[1] / tn)
    for k in range(4):
        f = (k + 1) / 4
        pts[1 + k, 0] = tb[0] + td[0] * 26 * scale * f + rng.normal(0, 0.3)
        pts[1 + k, 1] = tb[1] + td[1] * 26 * scale * f + rng.normal(0, 0.3)
    # 四指
    for fi in range(4):
        base = (wx + px * spread[fi] + ux * palm * 0.5,
                wy + py * spread[fi] + uy * palm * 0.5)
        for k in range(4):
            f = (k + 1) / 4
            bend = 1.0 - 0.12 * k * (1.0 - open_ratio)
            pts[5 + fi * 4 + k, 0] = base[0] + ux * f_len[fi] * f * bend + rng.normal(0, 0.35)
            pts[5 + fi * 4 + k, 1] = base[1] + uy * f_len[fi] * f * bend + rng.normal(0, 0.35)
    return pts


def _smooth(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


# ---------------------------------------------------------------- 手语动作
def _gesture(label: int, s: float):
    """s in [0,1] 为动作进度，返回 (腕 x, 腕 y, 张开度)。坐标系：画布右侧那只手（x > W/2）。"""
    cx = W / 2
    if label == 0:      # idle：双手垂在身侧
        return cx + 122, 492, 0.42
    if label == 1:      # 你好：抬到头部侧方，左右摆动两次
        up = _smooth(min(1.0, s / 0.34))
        wy = 492 + (252 - 492) * up
        wx = cx + 122 + (cx + 96 - (cx + 122)) * up
        if s > 0.34:
            ph = (s - 0.34) / 0.66
            wx += 40 * math.sin(2 * math.pi * 2.0 * ph) * math.sin(math.pi * ph)
        return wx, wy, 0.95
    if label == 2:      # 谢谢：手在下巴前，向前下方点两下
        ph = max(0.0, min(1.0, (s - 0.12) / 0.76))
        pulse = abs(math.sin(2 * math.pi * 3.0 * ph))
        enter = _smooth(min(1.0, s / 0.12))
        wx = cx + 10 + 30 * pulse
        wy = (492 + (330 - 492) * enter) + 56 * (1 - pulse) * (ph > 0)
        return wx, wy, 0.5 + 0.45 * pulse
    # 3: 再见：举过头顶，小幅快摆三次
    up = _smooth(min(1.0, s / 0.28))
    wy = 492 + (158 - 492) * up
    wx = cx + 122 + (cx + 92 - (cx + 122)) * up
    if s > 0.28:
        ph = (s - 0.28) / 0.72
        wx += 26 * math.sin(2 * math.pi * 3.0 * ph)
    return wx, wy, 0.9


def make_clip(label: int, frames: int = 58, rng: np.random.Generator | None = None, **body_kw) -> np.ndarray:
    """生成一段关键点序列 [T, 73, 4]，坐标是归一化图像坐标（0~1）。"""
    rng = rng or np.random.default_rng(0)
    body = make_body(rng, **body_kw)
    kps = np.zeros((frames, NUM_POINTS, 4), dtype=np.float32)

    sl, sr = body.shoulder_l, body.shoulder_r
    hx, hy = body.head
    face = {
        0: (hx, hy + 2),
        1: (hx - 16, hy - 8), 2: (hx + 16, hy - 8),
        3: (hx - 27, hy - 4), 4: (hx + 27, hy - 4),
        5: (hx - 39, hy - 14), 6: (hx + 39, hy - 14),
        7: (hx - 42, hy + 2), 8: (hx + 42, hy + 2),
        9: (hx - 12, hy + 26), 10: (hx + 12, hy + 26),
    }
    static = {**face, 11: sl, 12: sr, 23: body.hip_l, 24: body.hip_r}
    for i, p in static.items():
        kps[:, i, 0] = p[0] / W
        kps[:, i, 1] = p[1] / H
        kps[:, i, 3] = 1.0

    t = np.linspace(0.0, 1.0, frames)
    for fi, s in enumerate(t):
        s_act = min(max((s - 0.10) / 0.80, 0.0), 1.0)
        wx, wy, op = _gesture(label, s_act)

        lw = (body.shoulder_l[0] - 50, 486 + 3 * math.sin(2 * math.pi * 0.3 * s))
        rw = (wx + rng.normal(0, 0.7), wy + rng.normal(0, 0.7))
        le = _ik(sl, lw)
        re = _ik(sr, rw)

        for base, elbow, wrist, hand_sl, open_r in (
            (13, le, lw, SLICE_LEFT, 0.42),
            (14, re, rw, SLICE_RIGHT, op),
        ):
            kps[fi, base, 0], kps[fi, base, 1] = elbow[0] / W, elbow[1] / H
            kps[fi, base + 2, 0], kps[fi, base + 2, 1] = wrist[0] / W, wrist[1] / H
            kps[fi, base, 3] = kps[fi, base + 2, 3] = 1.0
            hp = _hand_points(wrist, elbow, 1.22, rng, open_r)
            kps[fi, hand_sl, 0] = hp[:, 0] / W
            kps[fi, hand_sl, 1] = hp[:, 1] / H
            kps[fi, hand_sl, 3] = 1.0
            # 17-22 掌指/指尖，Pose 布局里是手根位置
            for k, j in enumerate((17, 19, 21)):
                px_, py_ = hp[0, :2] + (hp[1 + k * 5, :2] - hp[0, :2]) * 0.5
                kps[fi, base + 4 + (k if base == 13 else k), 0] = px_ / W
                kps[fi, base + 4 + k, 1] = py_ / H
                kps[fi, base + 4 + k, 3] = 1.0
    return np.clip(kps, 0.0, 1.0)


# ---------------------------------------------------------------- 渲染
SKIN = (176, 198, 236)
SKIN_D = (150, 172, 210)
SHIRT = (86, 74, 60)
TROUSER = (54, 48, 44)
HAIR = (30, 34, 42)


def render_figure(kps: np.ndarray) -> np.ndarray:
    """把一帧关键点画成一个"人"。"""
    import cv2

    img = np.zeros((H, W, 3), dtype=np.uint8)
    grad = np.linspace(0, 1, H, dtype=np.float32)[:, None]
    col = (44 * (1 - grad) + 20 * grad).astype(np.uint8)   # [H,1]
    img[:] = col[:, :, None]
    cv2.ellipse(img, (W // 2, 330), (360, 330), 0, 0, 360, (34, 30, 27), -1)
    cv2.rectangle(img, (0, 640), (W, H), (18, 16, 15), -1)
    cv2.line(img, (0, 640), (W, 640), (74, 64, 56), 1)

    def P(i):
        return (int(kps[i, 0] * W), int(kps[i, 1] * H))

    sh_l, sh_r = P(11), P(12)
    hip_l, hip_r = P(23), P(24)
    head = (int(((kps[7, 0] + kps[8, 0]) / 2) * W), int((kps[0, 1] * H) - 2))
    hr = max(34, int((kps[8, 0] - kps[7, 0]) * W * 0.55))

    # 腿
    for hip, knee, ankle in (
        (hip_l, (hip_l[0] - 6, 578), (hip_l[0] - 10, 652)),
        (hip_r, (hip_r[0] + 6, 578), (hip_r[0] + 10, 652)),
    ):
        cv2.line(img, hip, knee, (18, 15, 14), 40, cv2.LINE_AA)
        cv2.line(img, hip, knee, TROUSER, 34, cv2.LINE_AA)
        cv2.line(img, knee, ankle, (18, 15, 14), 32, cv2.LINE_AA)
        cv2.line(img, knee, ankle, TROUSER, 26, cv2.LINE_AA)
        cv2.ellipse(img, (ankle[0] + 6, ankle[1] + 6), (26, 12), 0, 0, 360, (26, 22, 20), -1, cv2.LINE_AA)

    # 躯干
    torso = np.array([sh_l, sh_r, (hip_r[0] + 6, hip_r[1] + 14), (hip_l[0] - 6, hip_l[1] + 14)], dtype=np.int32)
    cv2.fillConvexPoly(img, torso, SHIRT, lineType=cv2.LINE_AA)
    cv2.polylines(img, [torso], True, (18, 15, 14), 3, cv2.LINE_AA)

    # 脖子 + 头
    neck = ((sh_l[0] + sh_r[0]) // 2, sh_l[1])
    cv2.line(img, (neck[0], neck[1] - 34), neck, SKIN_D, 22, cv2.LINE_AA)
    cv2.circle(img, head, hr, SKIN, -1, cv2.LINE_AA)
    cv2.ellipse(img, (head[0], head[1] - int(hr * 0.52)), (hr, int(hr * 0.64)), 0, 180, 360, HAIR, -1, cv2.LINE_AA)
    for ex in (-int(hr * 0.34), int(hr * 0.34)):
        cv2.circle(img, (head[0] + ex, head[1]), 3, (28, 28, 32), -1, cv2.LINE_AA)
    cv2.ellipse(img, (head[0], head[1] + int(hr * 0.42)), (int(hr * 0.24), int(hr * 0.14)), 0, 0, 180, (86, 80, 130), 2, cv2.LINE_AA)

    # 手臂 + 手
    OUTLINE = (22, 18, 16)
    for sh, elbow_i, wrist_i, hslice in ((sh_l, 13, 15, SLICE_LEFT), (sh_r, 14, 16, SLICE_RIGHT)):
        el, wr = P(elbow_i), P(wrist_i)
        cv2.line(img, sh, el, OUTLINE, 36, cv2.LINE_AA)
        cv2.line(img, sh, el, SHIRT, 30, cv2.LINE_AA)
        cv2.line(img, el, wr, OUTLINE, 24, cv2.LINE_AA)
        cv2.line(img, el, wr, SKIN_D, 18, cv2.LINE_AA)
        pts = [P(hslice.start + i) for i in range(21)]
        palm = np.array([pts[0], pts[5], pts[9], pts[13], pts[17]], dtype=np.int32)
        hull = cv2.convexHull(palm)
        cv2.fillConvexPoly(img, hull, SKIN, lineType=cv2.LINE_AA)
        cv2.polylines(img, [hull], True, OUTLINE, 3, cv2.LINE_AA)
        for a, b in ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
                     (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
                     (15, 16), (13, 17), (17, 18), (18, 19), (19, 20)):
            cv2.line(img, pts[a], pts[b], OUTLINE, 11, cv2.LINE_AA)
            cv2.line(img, pts[a], pts[b], SKIN, 6, cv2.LINE_AA)
        for tip in (4, 8, 12, 16, 20):
            cv2.circle(img, pts[tip], 4, SKIN, -1, cv2.LINE_AA)
        cv2.circle(img, wr, 13, OUTLINE, -1, cv2.LINE_AA)
        cv2.circle(img, wr, 10, SKIN, -1, cv2.LINE_AA)
    return img
