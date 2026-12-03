"""数据采集：对着摄像头按词录制关键点。

交互：
    空格  开始录制当前词（3-2-1 倒计时后自动录 duration 秒）
    n     跳过当前词
    r     重录上一个样本
    q     退出

只存关键点（.npy），不存原始视频 —— 体积小一个量级，也不涉及人脸隐私。
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .extractor import PoseExtractor, annotate
from .normalize import pose_quality
from .sources import frame_iter, open_source


def collect(
    words: list[str],
    per_word: int = 10,
    source: str = "0",
    out_dir: str = "data/raw",
    duration: float = 2.5,
    countdown: int = 3,
) -> None:
    import cv2

    cap, info = open_source(source)
    extractor = PoseExtractor()
    root = Path(out_dir)
    print(f"[源] fps={info.fps:.0f} {info.width}x{info.height}")
    print(f"[词表] {words}")

    saved: dict[str, int] = {w: len(list((root / w).glob('*.npy'))) for w in words}

    try:
        wi = 0
        while wi < len(words):
            word = words[wi]
            folder = root / word
            folder.mkdir(parents=True, exist_ok=True)
            recording = False
            state = "idle"
            rec_frames: list[np.ndarray] = []
            rec_start = 0.0
            cd_end = 0.0

            while True:
                ok, frame = cap.read()
                if not ok:
                    print("[警告] 读帧失败，退出采集")
                    return
                now = time.perf_counter()
                kps = extractor(frame)

                hud = frame.copy()
                annotate(hud, kps)
                cv2.putText(hud, f"word: {word}  ({saved[word]}/{per_word})",
                            (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.putText(hud, "SPACE=record  N=next  R=redo  Q=quit",
                            (12, hud.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

                if state == "countdown":
                    left = cd_end - now
                    if left <= 0:
                        state, recording, rec_frames, rec_start = "recording", True, [], now
                    else:
                        cv2.putText(hud, str(int(left) + 1), (hud.shape[1] // 2 - 20, hud.shape[0] // 2),
                                    cv2.FONT_HERSHEY_SIMPLEX, 3.0, (0, 0, 255), 6)
                elif recording:
                    rec_frames.append(kps)
                    pct = (now - rec_start) / duration
                    cv2.rectangle(hud, (12, 44), (int(12 + (hud.shape[1] - 24) * min(pct, 1.0)), 56),
                                  (0, 0, 255), -1)
                    cv2.putText(hud, "REC", (hud.shape[1] - 90, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                    if pct >= 1.0:
                        recording = False
                        arr = np.stack(rec_frames, axis=0)
                        q = pose_quality(arr)
                        if q < 0.3 or len(arr) < 10:
                            print(f"  ! 丢弃（质量过低 q={q:.2f}, frames={len(arr)}），请重录")
                        else:
                            idx = saved[word]
                            path = folder / f"{word}_{idx:03d}.npy"
                            np.save(path, arr.astype(np.float32))
                            saved[word] += 1
                            print(f"  + {path.name}  frames={len(arr)}  q={q:.2f}")
                        state = "idle"
                        if saved[word] >= per_word:
                            break

                cv2.imshow("signflow collect", hud)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    return
                if key == ord("n"):
                    break
                if key == ord(" ") and state == "idle":
                    state, cd_end = "countdown", now + countdown
                if key == ord("r") and saved[word] > 0:
                    last = folder / f"{word}_{saved[word]-1:03d}.npy"
                    if last.exists():
                        last.unlink()
                        saved[word] -= 1
                        print(f"  - 删除 {last.name}")

            wi += 1
            if saved[word] < per_word:
                print(f"[跳过] {word} 只录到 {saved[word]} 条")

    finally:
        cap.release()
        extractor.close()
        cv2.destroyAllWindows()
        print("[汇总]", {w: saved[w] for w in words})


def collect_from_video(video: str, word: str, out_dir: str = "data/raw", stride: int = 1) -> None:
    """把一个视频整体当作一条样本（适合公开数据集转格式）。"""
    cap, info = open_source(video)
    extractor = PoseExtractor()
    folder = Path(out_dir) / word
    folder.mkdir(parents=True, exist_ok=True)
    frames = []
    try:
        for i, _, frame in frame_iter(cap, info, realtime=False):
            if i % stride:
                continue
            frames.append(extractor(frame))
    finally:
        cap.release()
        extractor.close()

    if not frames:
        raise RuntimeError("没有抽到任何帧")
    arr = np.stack(frames, axis=0).astype(np.float32)
    path = folder / f"{word}_{len(list(folder.glob('*.npy'))):03d}.npy"
    np.save(path, arr)
    print(f"保存 {path}  shape={arr.shape}  quality={pose_quality(arr):.2f}")
