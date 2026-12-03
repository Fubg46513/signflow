"""最小 HTTP 服务：把 seq2seq 挂到你们的系统里（给前端/字幕/TTS 用的接口）。

只依赖标准库，方便队友直接 `curl` 或浏览器 fetch 调通；生产环境再换 FastAPI。

  POST /translate
    {"tokens": [{"gloss": "公司", "conf": 0.92, "dur": 0.46}, ...],
     "beam": 4, "mode": "final"}
    -> {"text": "公司离家很远。", "ms": 37.2, "mode": "final"}

  GET /health -> {"ok": true, "params_M": 19.4, "beam_max": 5}

接口设计上要守住的两条契约（报告 §4.2.3 / §7.2）：
  * mode="draft" 用 beam=1，前端高频刷新；mode="final" 用 beam=4，只给 TTS 消费。
  * 服务端不保存 token 文本；前端关闭页面后不保留任何内容（隐私要求，报告 §7.3）。
"""

from __future__ import annotations

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .stream import make_translator


def serve(ckpt: str, host: str, port: int, device: str) -> None:
    translate, ck = make_translator(ckpt, device=device)
    n_par = round(sum(len(v) for v in [ck.get("vocab_src", []), ck.get("vocab_tgt", [])]) + 0, 1)

    class Handler(BaseHTTPRequestHandler):
        def _json(self, code: int, obj: dict) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:  # CORS 预检
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "content-type")
            self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
            self.end_headers()

        def do_GET(self) -> None:
            if self.path.startswith("/health"):
                self._json(200, {"ok": True, "ckpt": ckpt, "vocab": n_par,
                                 "epoch": ck.get("meta", {}).get("epoch")})
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if not self.path.startswith("/translate"):
                self._json(404, {"error": "not found"})
                return
            try:
                n = int(self.headers.get("Content-Length", 0))
                req = json.loads(self.rfile.read(n) or b"{}")
                tokens = req.get("tokens", [])
                mode = req.get("mode", "final")
                beam = int(req.get("beam", 4 if mode == "final" else 1))
                if not tokens:
                    self._json(400, {"error": "tokens 为空"})
                    return
                items = [{"gloss": t["gloss"], "conf": t.get("conf", 1.0),
                          "dur": t.get("dur", t.get("end", 0) - t.get("start", 0)) or 0.45}
                         for t in tokens]
                t0 = time.perf_counter()
                text = translate(items, beam)
                ms = (time.perf_counter() - t0) * 1000
                self._json(200, {"text": text, "ms": round(ms, 1), "mode": mode, "beam": beam})
            except Exception as e:  # 前端联调时把异常原样返回，便于定位
                self._json(500, {"error": str(e)})

        def log_message(self, fmt: str, *args) -> None:  # 安静一点
            return

    srv = ThreadingHTTPServer((host, port), Handler)
    print(f"[serve] http://{host}:{port}/translate  ckpt={ckpt}")
    srv.serve_forever()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/e3_mix/best.pt")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    serve(args.ckpt, args.host, args.port, args.device)


if __name__ == "__main__":
    main()
