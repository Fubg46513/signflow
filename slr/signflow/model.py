"""手语识别模型（内置轻量基线 PoseTCN）。

选型说明：
    生产/冲精度建议换成 PYSKL 的 ST-GCN++（图卷积，利用关节点拓扑）。
    但那个要装 mmcv 全家桶，对课程项目是不必要的负担。这里给一个**零额外依赖**
    的时序卷积基线：先把每个关节点投影到隐空间，再用膨胀卷积做多尺度时序建模。
    在 20-30 词的自采数据上，单卡 CPU 几十分钟即可收敛到可演示的水平。

输入：[B, T, 4, 73]   输出：[B, num_classes]
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn

from .keypoints import CHANNELS, NUM_POINTS


class ResidualTCNBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)
        self.drop = nn.Dropout(dropout)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.bn1(self.conv1(x)))
        y = self.drop(y)
        y = self.bn2(self.conv2(y))
        return self.act(x + y)


class PoseTCN(nn.Module):
    def __init__(
        self,
        num_classes: int,
        num_points: int = NUM_POINTS,
        in_channels: int = CHANNELS,
        hidden: int = 192,
        layers: int = 4,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.num_points = num_points
        self.in_channels = in_channels

        self.stem = nn.Sequential(
            nn.Conv1d(in_channels * num_points, hidden, kernel_size=1, bias=False),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
        )
        self.tcn = nn.Sequential(*[ResidualTCNBlock(hidden, 2 ** i, dropout) for i in range(layers)])
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [B, T, C, V] -> [B, C*V, T]
        b, t, c, v = x.shape
        x = x.permute(0, 2, 3, 1).reshape(b, c * v, t)
        x = self.stem(x)
        x = self.tcn(x)
        pooled = torch.cat([x.mean(dim=-1), x.amax(dim=-1)], dim=1)
        return self.head(pooled)


def build_model(num_classes: int, **kwargs) -> PoseTCN:
    return PoseTCN(num_classes=num_classes, **kwargs)


def save_checkpoint(path: str | Path, model: PoseTCN, vocab: list[str], meta: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "vocab": list(vocab),
            "arch": {
                "num_classes": model.num_classes,
                "num_points": model.num_points,
                "in_channels": model.in_channels,
            },
            "meta": meta or {},
        },
        path,
    )


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu"):
    ckpt = torch.load(str(path), map_location=device, weights_only=False)
    arch = ckpt["arch"]
    model = build_model(arch["num_classes"], num_points=arch["num_points"], in_channels=arch["in_channels"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt["vocab"], ckpt.get("meta", {})


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":  # 快速自检
    m = build_model(10)
    out = m(torch.zeros(2, 40, CHANNELS, NUM_POINTS))
    print(json.dumps({"params": count_params(m), "logits": list(out.shape)}))
