"""训练数据集。

目录约定（每个子文件夹 = 一个词）：
    data/raw/
        你好/*.npy
        谢谢/*.npy
        _idle/*.npy      <- 可选，"什么都不做"的负样本，映射到类别 0
每个 .npy 是 [T, 73, 4] 的原始关键点（collect 命令产出，未归一化）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .keypoints import NUM_POINTS, mirror, validate
from .normalize import augment, fix_length, normalize_sequence

IDLE_NAMES = ("_idle", "idle", "<idle>", "背景", "无")


def scan_dataset(root: str | Path) -> tuple[list[str], list[tuple[Path, int]]]:
    """返回 (vocab, [(npy_path, label_idx)])。vocab[0] 固定为 <idle>。"""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"数据目录不存在：{root}")

    folders = sorted([d for d in root.iterdir() if d.is_dir()])
    words, idle_dir = [], None
    for d in folders:
        if d.name in IDLE_NAMES:
            idle_dir = d
        else:
            words.append(d.name)
    if not words:
        raise RuntimeError(f"{root} 下没有找到任何词类子文件夹")

    vocab = ["<idle>"] + words
    index = {w: i + 1 for i, w in enumerate(words)}

    items: list[tuple[Path, int]] = []
    for w in words:
        for p in sorted((root / w).glob("*.npy")):
            items.append((p, index[w]))
    if idle_dir is not None:
        for p in sorted(idle_dir.glob("*.npy")):
            items.append((p, 0))
    return vocab, items


def _tail_window(raw: np.ndarray, seq_len: int, rng: np.random.Generator) -> np.ndarray:
    """随机截取一段"以某个时刻结尾"的窗口，模拟流式推理时看到的输入。

    为什么不用居中裁剪：
        线上推理每帧拿到的是 [t-seq_len, t] 这一段，动作在窗口里的位置随说话人快慢变化。
        如果训练只用居中窗口，模型学到的就是"动作在正中间"，一到线上就失效。
    """
    T = len(raw)
    if T <= seq_len:
        return fix_length(raw, seq_len, mode="center")
    lo = max(int(T * 0.55), seq_len)
    end = int(rng.integers(lo, T + 1))
    return raw[end - seq_len:end]


class ClipDataset:
    """按文件随机切分 train/val，返回固定长度、已归一化的张量。"""

    def __init__(
        self,
        items: list[tuple[Path, int]],
        seq_len: int = 40,
        training: bool = True,
        augment_cfg: dict | None = None,
        cache: bool = True,
        window_mode: str = "tail",
    ) -> None:
        self.items = items
        self.seq_len = seq_len
        self.training = training
        self.aug = augment_cfg or {}
        self._cache: dict[Path, np.ndarray] = {}
        self._use_cache = cache
        self.window_mode = window_mode

    def __len__(self) -> int:
        return len(self.items)

    def _load(self, path: Path) -> np.ndarray:
        if self._use_cache and path in self._cache:
            return self._cache[path]
        arr = validate(np.load(path))
        if self._use_cache:
            self._cache[path] = arr
        return arr

    def __getitem__(self, i: int):
        import torch

        path, label = self.items[i]
        raw = self._load(path)
        rng = np.random.default_rng()
        if self.training and self.window_mode == "tail":
            seq = _tail_window(raw, self.seq_len, rng)
        elif self.window_mode == "tail":
            seq = fix_length(raw, self.seq_len, mode="tail")   # 验证也用线上同款窗口
        else:
            seq = fix_length(raw, self.seq_len, mode="center")
        if self.training:
            seq = augment(seq, rng)
            if rng.random() < self.aug.get("mirror_p", 0.0):
                seq = mirror(seq)
        seq = normalize_sequence(seq)
        x = np.transpose(seq, (0, 2, 1))  # [T, C, P]
        return torch.from_numpy(x), torch.tensor(label, dtype=torch.long)


def split_items(items: list[tuple[Path, int]], val_ratio: float, seed: int = 0):
    """按类别分层切分，避免小样本类别被全部分到一边。"""
    rng = np.random.default_rng(seed)
    buckets: dict[int, list[tuple[Path, int]]] = {}
    for it in items:
        buckets.setdefault(it[1], []).append(it)

    train, val = [], []
    for label, group in buckets.items():
        order = rng.permutation(len(group))
        group = [group[i] for i in order]
        n_val = max(1, int(round(len(group) * val_ratio))) if len(group) > 1 else 0
        val.extend(group[:n_val])
        train.extend(group[n_val:])
    return train, val


def class_distribution(items: list[tuple[Path, int]], vocab: list[str]) -> dict[str, int]:
    counts = {w: 0 for w in vocab}
    for _, label in items:
        counts[vocab[label]] += 1
    return counts
