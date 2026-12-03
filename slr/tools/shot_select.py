"""真实新闻素材的镜头分析与"可用镜头"挑选。

电视新闻是剪过的：一个长镜头里打手语，切特写时手就出画了。
所以真实场景下的第一件事不是跑模型，而是**判断这一帧值不值得推理**。

用法：
    python tools/shot_select.py data/real/src_xxx.mp4
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def detect_cuts(video: Path, thresh: float = 0.42) -> tuple[list[float], float]:
    """用灰度直方图差检测镜头切换，返回切换时间点与帧率。"""
    import cv2

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    prev = None
    cuts, idx = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        small = cv2.resize(frame, (64, 36))
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        if prev is not None:
            d = cv2.compareHist(prev, hist, cv2.HISTCMP_BHATTACHARYYA)
            if d > thresh:
                cuts.append(idx / fps)
        prev = hist
        idx += 1
    cap.release()
    return cuts, fps


def shots(cuts: list[float], duration: float) -> list[tuple[float, float]]:
    edges = [0.0] + list(cuts) + [duration]
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]


def main() -> int:
    if len(sys.argv) < 2:
        raise SystemExit("用法: python tools/shot_select.py <video> [pose.npz]")
    video = Path(sys.argv[1])
    pose = Path(sys.argv[2]) if len(sys.argv) > 2 else video.with_suffix(".pose.npz")

    cuts, fps = detect_cuts(video)
    data = np.load(pose)
    kps = data["kps"]
    dur = len(kps) / fps
    print(f"[镜头] {video.name}  {dur:.1f}s  检出 {len(cuts)} 次切换")
    print(" t_start  t_end   时长   骨架   双手")
    for a, b in shots(cuts, dur):
        ia, ib = int(a * fps), min(len(kps), int(b * fps))
        if ib - ia < 5:
            continue
        seg = kps[ia:ib]
        pose_rate = float((seg[:, :25, 3] > 0.3).mean())
        hand_rate = float((((seg[:, 25:46, 3] > 0.3).mean(1)) + ((seg[:, 46:67, 3] > 0.3).mean(1))).mean() / 2)
        flag = "  <= 可用" if (hand_rate > 0.55 and b - a > 3.0) else ""
        print(f" {a:7.2f} {b:7.2f} {b-a:6.2f}  {pose_rate:5.2f}  {hand_rate:5.2f}{flag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
