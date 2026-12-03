"""集成冒烟测试（开发用，不属于交付 API）。

做三件事：
    A. 用桩提取器跑完整流水线，验证"动作 -> gloss 序列"确实能产出
    B. 用真实 mediapipe 跑一段合成视频，验证骨架提取 API 调用正确（无需真人）
    C. 用 TestClient 起一遍 Web 服务，验证 mjpeg / ws / api 端点能响应

    python tools/smoke_stream.py
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from signflow.pipeline import PipelineConfig, SignPipeline  # noqa: E402
from signflow.selfcheck import synth_clip  # noqa: E402


class StubExtractor:
    """按帧号返回预设的关键点序列，模拟"人正在打某个词"。"""

    def __init__(self, plan: list[tuple[int, int]]):
        # plan: [(持续帧数, 类别)]，类别下标同 synth_clip
        self.rows = []
        rng = np.random.default_rng(3)
        for n, label in plan:
            clip = synth_clip(label, frames=n, rng=rng)  # 必须给完整动作轨迹，静态帧没有运动信息
            self.rows.extend(list(clip))
        self.i = 0

    def __call__(self, frame=None, t_sec=None):
        row = self.rows[min(self.i, len(self.rows) - 1)]
        self.i += 1
        return row.copy()

    def close(self):
        pass


def train_tiny_model(tmp: Path) -> Path:
    from signflow.train import train

    root = tmp / "raw"
    rng = np.random.default_rng(11)
    for label, name in [(0, "_idle"), (1, "wave"), (2, "up"), (3, "circle")]:
        d = root / name
        d.mkdir(parents=True, exist_ok=True)
        for i in range(10):
            np.save(d / f"{name}_{i:03d}.npy", synth_clip(label, rng=rng))
    out = tmp / "w.pt"
    train(data_dir=str(root), out=str(out), epochs=40, batch_size=8, seq_len=32)
    return out


def part_a(tmp: Path) -> bool:
    print("\n[A] 流水线集成（桩提取器）")
    weights = train_tiny_model(tmp)

    # idle 25 帧 -> wave 45 帧 -> idle 25 帧 -> up 45 帧 -> idle 25 帧
    plan = [(25, 0), (45, 1), (25, 0), (45, 2), (25, 0)]
    stub = StubExtractor(plan)
    pipe = SignPipeline(
        weights=weights,
        config=PipelineConfig(seq_len=32, stride=1, threshold=0.4, min_steps=3, cooldown_sec=0.2),
        extractor=stub,
    )
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    emitted = []
    for i in range(len(stub.rows)):
        out = pipe.step(frame, i / 25.0)
        for e in out["events"]:
            emitted.append(e.gloss)
    pipe.close()

    print(f"    产出 gloss: {emitted}")
    # 训练有随机性，判定标准放宽为"两个动作都识别到且顺序正确"
    iw = emitted.index("wave") if "wave" in emitted else -1
    iu = emitted.index("up") if "up" in emitted else -1
    ok = iw >= 0 and iu > iw
    print(f"    {'OK ' if ok else 'FAIL'} 应识别出 wave 与 up 且顺序正确")
    return ok


def part_b(tmp: Path) -> bool:
    print("\n[B] 真实 mediapipe 提取（合成视频，画面里没有人）")
    import cv2

    video = tmp / "blank.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25, (320, 240))
    for i in range(50):
        f = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.rectangle(f, (20 + i * 3, 60), (90 + i * 3, 160), (0, 140, 255), -1)
        writer.write(f)
    writer.release()

    try:
        from signflow.extractor import PoseExtractor
        from signflow.pipeline import offline_run
    except Exception as exc:
        print(f"    SKIP 无法导入提取器：{exc}")
        return True

    try:
        ext = PoseExtractor()
        kps = ext(np.zeros((240, 320, 3), np.uint8), 0.0)
        ext.close()
        print(f"    后端={ext.backend}  空帧关键点 shape={kps.shape}  无人体时全零={bool(np.all(kps == 0))}")
    except Exception as exc:
        print(f"    FAIL 提取器初始化/推理出错：{type(exc).__name__}: {exc}")
        return False

    res = offline_run(str(video), weights=str(tmp / "w.pt"))
    print(f"    整段视频跑完：frames={res['frames']} gloss={res['text'] or '(空，符合预期)'}")
    return res["frames"] > 0


def part_c(tmp: Path) -> bool:
    print("\n[C] Web 服务端点")
    try:
        from fastapi.testclient import TestClient
    except Exception as exc:
        print(f"    SKIP 缺少 httpx/TestClient：{exc}")
        return True

    import cv2

    video = tmp / "web.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25, (320, 240))
    for i in range(80):
        f = np.full((240, 320, 3), 30, dtype=np.uint8)
        cv2.circle(f, (160, 120), 20 + i % 30, (200, 200, 200), -1)
        writer.write(f)
    writer.release()

    from signflow.server import create_app

    stub = StubExtractor([(80, 1)])
    app = create_app(source=str(video), weights=str(tmp / "w.pt"), extractor=stub)
    with TestClient(app) as client:
        time.sleep(0.6)
        h = client.get("/api/health")
        r = client.get("/api/result")
        page = client.get("/")
        print(f"    /api/health -> {h.status_code} {h.json()}")
        print(f"    /api/result -> {r.status_code} gloss={r.json().get('gloss')}")
        print(f"    /            -> {page.status_code} bytes={len(page.content)}")
        ok = h.status_code == 200 and page.status_code == 200 and "SignFlow" in page.text
        print(f"    {'OK ' if ok else 'FAIL'} 端点可用")
        return ok


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        results = [part_a(tmp), part_b(tmp), part_c(tmp)]
    print("\n=== 冒烟测试:", "全部通过 ===" if all(results) else "有失败项 ===")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
