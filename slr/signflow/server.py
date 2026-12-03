"""Web 服务：浏览器看原始画面 + 骨架叠加 + 实时 gloss 序列。

三个端点：
    GET /            演示页面
    GET /stream.mjpg MJPEG 视频流（无需 WebRTC，够用且简单）
    WS  /ws          实时 JSON：当前候选、已确认的 gloss、检测质量
    GET /api/result  下载本次 session 的 gloss JSON

注意：采集线程在服务端跑（摄像头要插在跑服务的机器上）。如果摄像头在浏览器那端，
把前端改成 WebRTC 送帧、后端换成从队列取帧即可，其余逻辑不变。
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path

import numpy as np

from .extractor import annotate
from .pipeline import PipelineConfig, SignPipeline
from .sources import frame_iter, open_source


class Runner:
    """后台采集 + 推理线程，只维护"最新一帧 + 最新状态"。"""

    def __init__(self, source: str = "0", weights: str | None = None, jpeg_quality: int = 70,
                 extractor=None):
        self.pipe = SignPipeline(weights=weights, config=PipelineConfig(), extractor=extractor)
        self.cap, self.info = open_source(source)
        self.jpeg_quality = jpeg_quality
        self.jpeg: bytes | None = None
        self.frame_id = 0
        self.events: list[dict] = []
        self.state: dict = {}
        self.quality = 0.0
        self.error: str | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        import cv2

        try:
            for _idx, t, frame in frame_iter(self.cap, self.info, realtime=True):
                if self._stop.is_set():
                    break
                out = self.pipe.step(frame, t)
                for e in out["events"]:
                    self.events.append(e.to_dict())
                self.state = out.get("state") or {}
                self.quality = out.get("quality", 0.0)

                vis = annotate(frame, out["kps"])
                self._draw_hud(vis, cv2)
                ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
                if ok:
                    self.jpeg = buf.tobytes()
                    self.frame_id += 1
        except Exception as exc:  # 线程里不能静默死掉
            self.error = f"{type(exc).__name__}: {exc}"
        finally:
            self.cap.release()
            self.pipe.close()

    def _draw_hud(self, vis, cv2) -> None:
        h, w = vis.shape[:2]
        words = [e["gloss"] for e in self.events[-6:]]
        text = "  ".join(words) if words else "(等待手语...)"
        cv2.rectangle(vis, (0, h - 46), (w, h), (16, 16, 16), -1)
        cv2.putText(vis, text, (10, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 220, 120), 2)
        cand = self.state.get("candidate")
        if cand:
            cv2.putText(vis, f"{cand} {self.state.get('conf', 0):.2f}", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 180, 255), 2)

    def snapshot(self, since: int = -1) -> dict:
        return {
            "frame": self.frame_id,
            "changed": self.frame_id != since,
            "state": self.state,
            "quality": round(float(self.quality), 3),
            "events": self.events,
            "gloss": [e["gloss"] for e in self.events],
            "text": " ".join(e["gloss"] for e in self.events),
            "error": self.error,
        }

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)


def create_app(source: str = "0", weights: str | None = None, extractor=None):
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

    runner = Runner(source=source, weights=weights, extractor=extractor)
    runner.start()

    app = FastAPI(title="SignFlow")
    web_dir = Path(__file__).resolve().parent.parent / "web"

    @app.get("/")
    def index():
        page = web_dir / "index.html"
        if not page.exists():
            return JSONResponse({"error": "web/index.html 缺失"}, status_code=500)
        return FileResponse(str(page))

    @app.get("/api/result")
    def result():
        return JSONResponse(runner.snapshot())

    @app.get("/api/health")
    def health():
        return {"ok": runner.error is None, "frame": runner.frame_id, "fps": runner.info.fps,
                "error": runner.error, "classes": len(getattr(runner.pipe, "vocab", []) or [])}

    @app.get("/stream.mjpg")
    def stream():
        async def gen():
            last = -1
            while True:
                if runner.jpeg is not None and runner.frame_id != last:
                    last = runner.frame_id
                    payload = runner.jpeg
                    yield (
                        b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                        + str(len(payload)).encode()
                        + b"\r\n\r\n"
                        + payload
                        + b"\r\n"
                    )
                await asyncio.sleep(0.02)

        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await sock.accept()
        last = -1
        try:
            while True:
                snap = runner.snapshot(since=last)
                if snap["changed"]:
                    last = snap["frame"]
                    await sock.send_json(snap)
                await asyncio.sleep(0.1)
        except WebSocketDisconnect:
            pass
        except Exception:
            pass

    @app.on_event("shutdown")
    def _shutdown():
        runner.stop()

    app.state.runner = runner
    return app


def serve(source: str = "0", weights: str | None = None, host: str = "127.0.0.1", port: int = 8000) -> None:
    import uvicorn

    app = create_app(source, weights)
    print(f"[服务] http://{host}:{port}  (源={source}, 权重={weights or '未加载'})")
    uvicorn.run(app, host=host, port=port, log_level="warning")
