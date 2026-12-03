"""把 GloSL 官方 .pose 文件转成 signflow 的 npz 关键点格式。

为什么值得用官方 pose：
    镜像是 mediapipe-holistic 在**已裁剪到说话人**的片段上跑的，实测手部检出率
    是自提的 2~3 倍（同一片段：左手 25% vs 0%，右手 45% vs 20%）。
    而且全量 20654 个文件都是现成的，省掉 2 小时 MediaPipe 提取。

二进制格式（逆向确认，GloSL v0.2）：
    头部 14213 字节，固定结构（543 个点的名字表），字段序：
        f32   version(0.2)
        u16   width, height          <- 坐标是这套像素坐标
        u16   ?, u16 n_components
        逐组件：u16 名长 + 名, u16 布局长 + 布局("XYZC"), u16 A, u16 B, u16 C,
                然后 A 个 (u16 名长 + 点名)
    帧数据：每帧 543 点 × 3 个 float32 = 6516 字节，**没有独立置信度通道**
        - 点的排布：pose(33) -> face(468) -> 左手(21) -> 右手(21)
        - 缺失点写成 (0,0,0)，所以 conf 由"是否全零"推出来（0 或 1）
        - 文件是 40fps（视频 30fps，帧数比恒为 4:3），要重采样到工程用的 15fps
        - 少数文件尾部多出 543 个 [0,1] 的逐点平均置信度，按整除法忽略

用法：
    python tools/pose_convert.py --src /root/autodl-tmp/csl/raw/poses --out data/csl/pose --workers 16
    python tools/pose_convert.py --src ... --limit 200          # 先转 200 个试点
    python tools/pose_convert.py --check data/csl/_meta/x.pose  # 只打印统计
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from signflow.keypoints import FACE_IDX, NUM_POINTS

HDR = 14213          # 固定的头部长度（543 点名字表）
N_ALL = 543          # 官方点数
BYTES_PER_FRAME = N_ALL * 3 * 4

N_POSE_ALL = 33
N_FACE_ALL = 468
OFF_FACE = N_POSE_ALL
OFF_LEFT = N_POSE_ALL + N_FACE_ALL          # 501
OFF_RIGHT = OFF_LEFT + 21                   # 522

# 我们 73 点的取点索引（都落在 0..542 内）
IDX_OUT = (
    list(range(25))                                     # pose 上半身 25 点
    + [OFF_LEFT + i for i in range(21)]                 # 左手
    + [OFF_RIGHT + i for i in range(21)]                # 右手
    + [OFF_FACE + i for i in FACE_IDX]                  # 面部 6 点
)
assert len(IDX_OUT) == NUM_POINTS, len(IDX_OUT)


def parse_pose(path: Path) -> tuple[np.ndarray, int, int]:
    """返回 (frames[T,543,3] float32, width, height)。"""
    d = path.read_bytes()
    if len(d) < HDR + BYTES_PER_FRAME:
        raise ValueError(f"文件过小 {len(d)}")
    if len(d) < 12:
        raise ValueError("头部不完整")
    w, h = np.frombuffer(d, dtype="<u2", count=2, offset=4)
    body = len(d) - HDR
    n = body // BYTES_PER_FRAME
    if n <= 0:
        raise ValueError(f"帧数为 0，长度 {len(d)}")
    arr = np.frombuffer(d, dtype="<f4", count=n * N_ALL * 3, offset=HDR)
    return arr.reshape(n, N_ALL, 3), int(w), int(h)


def convert_one(args: tuple[str, str, dict]) -> tuple[str, int, str]:
    src, dst_dir, meta = args
    src_p = Path(src)
    cid = src_p.stem
    dst = Path(dst_dir) / f"{cid}.npz"
    if dst.exists():
        return cid, -1, "cached"
    try:
        frames, w, h = parse_pose(src_p)
        n_pose = len(frames)
        # 目标帧数：和 extractor --stride 2 一致（原视频每隔一帧取一帧，15fps）
        n_video = meta.get(cid)
        if n_video:
            out_len = (int(n_video) + 1) // 2
            # 视频时间轴 -> pose 时间轴，避免假设固定 40fps
            src_idx = np.round(np.arange(out_len) * 2.0 * n_pose / max(int(n_video), 1)).astype(int)
        else:
            # 没有标注兜底：按 40fps -> 15fps 抽
            out_len = int(n_pose * 15 / 40)
            src_idx = np.round(np.arange(out_len) * 40.0 / 15.0).astype(int)
        src_idx = np.clip(src_idx, 0, n_pose - 1)

        sub = frames[src_idx][:, IDX_OUT, :].astype(np.float32)
        present = np.abs(sub).sum(-1) > 1e-6           # 官方把缺失点写成 (0,0,0)
        kps = np.zeros((len(sub), NUM_POINTS, 4), dtype=np.float32)
        kps[..., 0] = sub[..., 0] / max(w, 1)
        kps[..., 1] = sub[..., 1] / max(h, 1)
        kps[..., 2] = sub[..., 2]
        kps[..., 3] = present.astype(np.float32)
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dst, kps=kps)
        return cid, len(kps), "ok"
    except Exception as e:  # noqa: BLE001
        return cid, 0, f"{type(e).__name__}: {e}"


def load_n_frames(anno: Path) -> dict[str, int]:
    if not anno.exists():
        return {}
    with anno.open(encoding="utf-8") as f:
        return {r["id"]: int(r["n_frames"]) for r in csv.DictReader(f)}


def cmd_check(path: Path) -> None:
    frames, w, h = parse_pose(path)
    n = len(frames)
    present = np.abs(frames).sum(-1) > 1e-6
    print(f"{path.name}")
    print(f"  {w}x{h}  {n} 帧 @40fps ≈ {n / 40:.2f}s   头部 {HDR} 字节")
    for nm, sl in (("躯干", slice(0, 33)), ("面部", slice(33, 501)),
                   ("左手", slice(501, 522)), ("右手", slice(522, 543))):
        p = present[:, sl]
        print(f"  {nm}: 帧级有值 {p.any(1).mean() * 100:5.1f}%   点级 {p.mean() * 100:5.1f}%")
    x, y, z = frames[..., 0], frames[..., 1], frames[..., 2]
    print(f"  x[{x.min():.0f},{x.max():.0f}] y[{y.min():.0f},{y.max():.0f}] z[{z.min():.2f},{z.max():.2f}]")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="", help=".pose 文件或目录（会递归找 *.pose）")
    ap.add_argument("--out", default=str(ROOT / "data" / "csl" / "pose"))
    ap.add_argument("--anno", default=str(ROOT / "data" / "csl" / "annotations.csv"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 个（试点用）")
    ap.add_argument("--check", default="", help="只分析单个文件，不转换")
    args = ap.parse_args()

    if args.check:
        cmd_check(Path(args.check))
        return

    src = Path(args.src)
    if not src.exists():
        sys.exit(f"源路径不存在：{src}")
    files = [src] if src.is_file() else sorted(src.rglob("*.pose"))
    if not files:
        sys.exit(f"{src} 下没有 .pose 文件")
    if args.limit:
        files = files[: args.limit]

    meta = load_n_frames(Path(args.anno))
    print(f"[转换] {len(files)} 个 .pose -> {args.out}   worker={args.workers}  标注 {len(meta)} 条")

    t0 = time.time()
    ok = cached = bad = 0
    fails: list[str] = []
    out = str(Path(args.out))
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(convert_one, (str(f), out, meta)) for f in files]
        for i, fu in enumerate(as_completed(futs), 1):
            cid, n, msg = fu.result()
            if msg == "ok":
                ok += 1
            elif msg == "cached":
                cached += 1
            else:
                bad += 1
                if len(fails) < 10:
                    fails.append(f"{cid} {msg}")
            if i % 200 == 0 or i == len(files):
                el = time.time() - t0
                rate = i / max(el, 1e-6)
                print(f"  [{i}/{len(files)}] 新转 {ok} 跳过 {cached} 失败 {bad}  "
                      f"{el:.0f}s ({rate:.1f}/s, 剩余 {(len(files) - i) / max(rate, 1e-6) / 60:.1f} 分钟)",
                      flush=True)
    print(f"[完成] 新转 {ok} 跳过 {cached} 失败 {bad}  用时 {time.time() - t0:.0f}s")
    if fails:
        print("失败样例：")
        for f in fails:
            print("  ", f)


if __name__ == "__main__":
    main()
