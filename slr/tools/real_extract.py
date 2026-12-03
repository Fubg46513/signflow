"""把一段真实视频的关键点整段提取出来缓存成 npz，并给出手部活动曲线。

用法：
    python tools/real_extract.py data/real/src_xxx.mp4
输出：
    data/real/<name>.pose.npz   kps [T,73,4] + fps
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from signflow.extractor import PoseExtractor  # noqa: E402


def extract(video: str | Path, stride: int = 1) -> tuple[np.ndarray, float]:
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"打不开视频: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ext = PoseExtractor()
    rows, idx = [], 0
    t0 = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            rows.append(ext(frame, idx / fps))
        idx += 1
        if idx % 200 == 0:
            print(f"  {idx}/{total} 帧  {idx / max(time.time() - t0, 1e-6):.1f} fps", flush=True)
    cap.release()
    ext.close()
    return np.stack(rows), fps / stride


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("用法: python tools/real_extract.py <video> [stride]")
    video = Path(sys.argv[1])
    stride = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    print(f"[提取] {video.name} stride={stride}")
    kps, fps = extract(video, stride)
    out = video.with_suffix(f".pose{'' if stride == 1 else f'_s{stride}'}.npz")
    np.savez_compressed(out, kps=kps, fps=fps)
    print(f"[完成] {kps.shape} -> {out}")


if __name__ == "__main__":
    main()
