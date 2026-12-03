"""无摄像头自检：用合成数据把"归一化 -> 模型 -> 训练 -> 解码"整条链路跑一遍。

用途有两个：
    1. 交付前验证代码没坏（不需要摄像头，也不需要 mediapipe）
    2. 新人接手时先跑这个，确认环境装对了再碰真数据

    python -m signflow selfcheck
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from .keypoints import NUM_POINTS, SLICE_LEFT, SLICE_RIGHT, mirror
from .normalize import fix_length, normalize_sequence, pose_quality

POSE_ANCHORS = {
    0: (0.50, 0.34),   # nose
    11: (0.42, 0.45),  # 左肩
    12: (0.58, 0.45),  # 右肩
    13: (0.38, 0.60),  # 左肘
    14: (0.62, 0.60),  # 右肘
    15: (0.37, 0.74),  # 左腕
    16: (0.63, 0.74),  # 右腕
}


def synth_clip(label: int, frames: int = 46, rng: np.random.Generator | None = None) -> np.ndarray:
    """造一段"看得出类别差异"的假关键点：不同类别的手掌轨迹不同。"""
    rng = rng or np.random.default_rng(0)
    kps = np.zeros((frames, NUM_POINTS, 4), dtype=np.float32)
    for idx, (x, y) in POSE_ANCHORS.items():
        kps[:, idx, 0] = x + rng.normal(0, 0.004, frames)
        kps[:, idx, 1] = y + rng.normal(0, 0.004, frames)
        kps[:, idx, 3] = 1.0

    tt = np.linspace(0.0, 1.0, frames)
    if label == 0:      # idle：手放在身侧几乎不动
        cx, cy, amp = 0.5, 0.78, 0.01
    elif label == 1:    # 挥手：左右摆动
        cx, cy, amp = 0.5 + 0.14 * np.sin(2 * np.pi * 2 * tt), 0.46, 0.02
    elif label == 2:    # 上举：竖直上升
        cx, cy, amp = 0.5, 0.75 - 0.28 * tt, 0.02
    else:               # 画圈
        cx = 0.5 + 0.12 * np.cos(2 * np.pi * tt)
        cy = 0.55 + 0.12 * np.sin(2 * np.pi * tt)
        amp = 0.02

    cx = np.broadcast_to(np.asarray(cx, dtype=np.float32), (frames,))
    cy = np.broadcast_to(np.asarray(cy, dtype=np.float32), (frames,))
    for sl in (SLICE_LEFT, SLICE_RIGHT):
        for j in range(sl.stop - sl.start):
            ox, oy = rng.normal(0, amp, 2)
            kps[:, sl.start + j, 0] = cx + ox + j * 0.001
            kps[:, sl.start + j, 1] = cy + oy + j * 0.001
            kps[:, sl.start + j, 3] = 1.0
    return kps


def _check(name: str, cond: bool, extra: str = "") -> bool:
    print(f"  {'OK ' if cond else 'FAIL'} {name}{('  ' + extra) if extra else ''}")
    return cond


def run_selfcheck() -> bool:
    print("[1/6] 归一化")
    clip = synth_clip(1)
    norm = normalize_sequence(clip)
    ok1 = _check("形状保持", norm.shape == clip.shape, str(norm.shape))
    ok2 = _check("数值有界", float(np.abs(norm[..., :3]).max()) <= 4.5,
                 f"max={np.abs(norm[..., :3]).max():.2f}")
    ok3 = _check("质量评估可用", pose_quality(clip) > 0.9, f"q={pose_quality(clip):.2f}")

    print("[2/6] 序列工具")
    fixed = fix_length(clip, 40)
    ok4 = _check("fix_length", fixed.shape == (40, NUM_POINTS, 4))
    mir = mirror(normalize_sequence(fixed))
    ok5 = _check("镜像不越界", float(np.abs(mir[..., :3]).max()) <= 6.0)

    print("[3/6] 模型前向")
    import torch

    from .model import build_model, count_params, load_checkpoint, save_checkpoint

    model = build_model(4)
    x = torch.from_numpy(np.transpose(normalize_sequence(fixed), (0, 2, 1))[None]).float()
    logits = model(x)
    ok6 = _check("输出维度", tuple(logits.shape) == (1, 4), f"{tuple(logits.shape)} params={count_params(model)/1e6:.2f}M")

    print("[4/6] 权重存取")
    with tempfile.TemporaryDirectory() as td:
        wpath = Path(td) / "m.pt"
        save_checkpoint(wpath, model, ["<idle>", "a", "b", "c"], meta={"seq_len": 40})
        m2, vocab, meta = load_checkpoint(wpath)
        ok7 = _check("roundtrip", vocab == ["<idle>", "a", "b", "c"] and meta["seq_len"] == 40)

    print("[5/6] 流式解码器")
    from .decoder import StreamingGlossDecoder

    dec = StreamingGlossDecoder(["<idle>", "你好", "谢谢"], threshold=0.5, ema=1.0, min_steps=3, cooldown_sec=0.2)
    seq = []
    t = 0.0
    for _ in range(6):
        seq += dec.update(t, [0.05, 0.9, 0.05]); t += 0.1
    for _ in range(8):
        seq += dec.update(t, [0.95, 0.03, 0.02]); t += 0.1
    for _ in range(6):
        seq += dec.update(t, [0.05, 0.05, 0.9]); t += 0.1
    got = [e.gloss for e in seq]
    ok8 = _check("按预期产出 2 个事件", got == ["你好", "谢谢"], str(got))

    print("[6/6] 训练全链路（合成数据）")
    from .dataset import scan_dataset
    from .train import train

    rng = np.random.default_rng(7)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "raw"
        for label, name in [(0, "_idle"), (1, "wave"), (2, "up"), (3, "circle")]:
            d = root / name
            d.mkdir(parents=True)
            for i in range(6):
                np.save(d / f"{name}_{i:03d}.npy", synth_clip(label, rng=rng))
        vocab, items = scan_dataset(root)
        ok9 = _check("数据集扫描", len(vocab) == 4 and len(items) == 24, f"vocab={vocab}")
        summary = train(data_dir=str(root), out=str(Path(td) / "w.pt"), epochs=15, batch_size=8, seq_len=32)
        ok10 = _check("训练可跑通并保存", Path(summary["weights"]).exists(),
                      f"best_val_acc={summary['best_acc']:.2f}")

    all_ok = all([ok1, ok2, ok3, ok4, ok5, ok6, ok7, ok8, ok9, ok10])
    print("\n=== 自检结果:", "全部通过 ===" if all_ok else "存在失败项，请检查上方 FAIL ===")
    return all_ok


if __name__ == "__main__":
    raise SystemExit(0 if run_selfcheck() else 1)
