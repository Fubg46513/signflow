"""跨平台中文字体查找。

Windows 上是 msyh.ttc（微软雅黑），Linux 服务器上一般只有 Noto Sans CJK /
文泉驿。以前直接写死 `C:/Windows/Fonts/msyh.ttc`，搬到 Linux 会直接
OSError: cannot open resource，把渲染流程整条打断。
"""

from __future__ import annotations

import os
from pathlib import Path

_CANDIDATES_REG = [
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc",
    "/System/Library/Fonts/PingFang.ttc",
]

_CANDIDATES_BOLD = [
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Bold.otf",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Bold.ttc",
    "/System/Library/Fonts/PingFang.ttc",
]


def _pick(cands: list[str]) -> str | None:
    env = os.environ.get("SIGNFLOW_FONT")
    if env and Path(env).exists():
        return env
    for c in cands:
        if Path(c).exists():
            return c
    # 最后兜底：在常见字体目录里找任何含 CJK 的文件
    for d in ("/usr/share/fonts", "/usr/local/share/fonts", "C:/Windows/Fonts"):
        p = Path(d)
        if not p.exists():
            continue
        for f in p.rglob("*"):
            n = f.name.lower()
            if f.suffix.lower() in (".ttc", ".ttf", ".otf") and (
                    "cjk" in n or "wqy" in n or "noto" in n or "hei" in n):
                return str(f)
    return None


def font_path(bold: bool = False) -> str | None:
    """返回可用的中文字体路径；找不到返回 None（调用方退回 PIL 默认字体）。"""
    return _pick(_CANDIDATES_BOLD if bold else _CANDIDATES_REG)
