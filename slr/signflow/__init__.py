"""SignFlow：骨架提取 + 手语识别，流式输出 gloss 序列。

`SignPipeline` / `PipelineConfig` 走惰性导入：它们会拉起 mediapipe，
而只用 CTC 权重跑 demo（`tools/csl_demo.py`）时完全不需要那套东西。
"""

from .keypoints import CHANNELS, NUM_POINTS

__version__ = "0.1.0"
__all__ = ["SignPipeline", "PipelineConfig", "NUM_POINTS", "CHANNELS", "__version__"]


def __getattr__(name: str):
    if name in ("SignPipeline", "PipelineConfig"):
        from .pipeline import PipelineConfig, SignPipeline

        return {"SignPipeline": SignPipeline, "PipelineConfig": PipelineConfig}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
