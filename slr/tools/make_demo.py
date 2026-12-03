"""生成一段演示视频：虚拟手语者打手语 -> 实时输出 gloss 序列。

做的事：
    1. 用 virtual_signer 合成 4 个词（_idle / 你好 / 谢谢 / 再见）的训练数据
    2. 训练一个 PoseTCN（CPU 几十秒）
    3. 把一段连续表演逐帧送进 SignPipeline，边推理边录屏，输出 1280x720 的 mp4

全程走的是真实代码路径：normalize -> PoseTCN -> StreamingGlossDecoder。
唯一被替代的是"摄像头 + MediaPipe 提取"这一步（本机没有摄像头），
由虚拟手语者的真值关键点 + 检测噪声代替，视频画面也是由同一份关键点渲染的。

    python tools/make_demo.py                 # 全流程
    python tools/make_demo.py --skip-train    # 用已有权重重录
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from virtual_signer import H as CH  # noqa: E402
from virtual_signer import W as CW  # noqa: E402
from virtual_signer import make_clip, render_figure  # noqa: E402

from signflow.pipeline import PipelineConfig, SignPipeline  # noqa: E402

WORDS = [(0, "_idle"), (1, "你好"), (2, "谢谢"), (3, "再见")]
# 字体目录按平台查找（Windows 微软雅黑 / Linux Noto CJK）
from signflow.fonts import font_path  # noqa: E402

def _font(path, size):
    """字体缺失时退回 PIL 默认字体，不让渲染整条流程崩掉。"""
    if not path:
        return ImageFont.load_default()
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


_FONT_REG = font_path(False)
_FONT_BOLD = font_path(True) or _FONT_REG


# --------------------------------------------------------------------- 数据
def build_dataset(root: Path, per_class: int = 30, frames: int = 44) -> None:
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2024)
    for label, name in WORDS:
        d = root / name
        d.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            kps = make_clip(
                label,
                frames=frames,
                rng=rng,
                dx=float(rng.uniform(-22, 22)),
                dy=float(rng.uniform(-10, 10)),
                scale=float(rng.uniform(0.94, 1.06)),
            )
            np.save(d / f"{name}_{i:03d}.npy", kps)
    print(f"[数据] 生成到 {root}（{per_class} 条/类 × {len(WORDS)} 类）")


class SimExtractor:
    """模拟检测器：真值关键点 + 抖动 + 慢漂移，冒充 MediaPipe 的输出。"""

    def __init__(self, rows: np.ndarray, noise: float = 0.0018):
        self.rows = rows
        self.i = 0
        self.noise = noise
        self.rng = np.random.default_rng(7)

    def __call__(self, frame=None, t_sec=None):
        row = self.rows[min(self.i, len(self.rows) - 1)].copy()
        self.i += 1
        t = t_sec or 0.0
        drift = np.array([0.006 * np.sin(2 * np.pi * 0.11 * t), 0.004 * np.cos(2 * np.pi * 0.09 * t), 0.0])
        row[:, :3] += drift
        row[:, :3] += self.rng.normal(0, self.noise, size=(row.shape[0], 3))
        return row

    def close(self):
        pass


# --------------------------------------------------------------------- 渲染
class Canvas:
    def __init__(self, width: int = 1280, height: int = 720):
        from PIL import ImageFont

        self.w, self.h = width, height
        self.f_title = _font(_FONT_BOLD, 34)
        self.f_sub = _font(_FONT_REG, 16)
        self.f_big = _font(_FONT_BOLD, 52)
        self.f_mid = _font(_FONT_BOLD, 23)
        self.f_body = _font(_FONT_REG, 19)
        self.f_small = _font(_FONT_REG, 15)
        self.f_subtitle = _font(_FONT_BOLD, 27)
        self.f_label = _font(_FONT_REG, 14)

    # 颜色
    BG = (14, 17, 22)
    PANEL = (22, 27, 34)
    PANEL2 = (17, 21, 27)
    BORDER = (38, 46, 57)
    TEXT = (230, 237, 243)
    MUTED = (139, 148, 158)
    ACCENT = (76, 194, 255)
    OK = (63, 185, 80)

    def frame(self, img_rgb: np.ndarray, t: float, state: dict) -> np.ndarray:
        from PIL import Image, ImageDraw

        from virtual_signer import render_figure  # noqa: F401  (仅为可读性)

        cv = Image.new("RGB", (self.w, self.h), self.BG)
        d = ImageDraw.Draw(cv)

        # ---------------- 左侧：摄像头画面
        px, py, pw, ph = 24, 24, 584, 672
        d.rounded_rectangle((px, py, px + pw, py + ph), 14, fill=self.PANEL2, outline=self.BORDER, width=1)
        cam = Image.fromarray(img_rgb).resize((pw - 8, ph - 8), Image.LANCZOS)
        cv.paste(cam, (px + 4, py + 4))
        d.rounded_rectangle((px, py, px + pw, py + ph), 14, outline=self.BORDER, width=1)

        # 摄像头 HUD
        d.ellipse((px + 16, py + 16, px + 26, py + 26), fill=(240, 68, 68))
        d.text((px + 32, py + 14), "REC", font=self.f_label, fill=(240, 120, 120))
        d.text((px + 74, py + 14), "CAM 01  ·  640×720  ·  25 FPS", font=self.f_label, fill=self.MUTED)
        ts = f"{int(t // 60):02d}:{t % 60:06.3f}"
        d.text((px + pw - 18, py + 14), ts, font=self.f_label, fill=self.TEXT, anchor="ra")
        d.text((px + 16, py + ph - 30), "虚拟手语者（本机无摄像头，合成数据演示）",
               font=self.f_label, fill=self.MUTED)

        # ---------------- 右侧：识别结果
        x0 = 632
        x1 = self.w - 24
        d.text((x0, 26), "SignFlow", font=self.f_title, fill=self.TEXT)
        tw = self.f_title.getlength("SignFlow")
        d.text((x0 + tw + 16, 40), "实时手语识别 · 骨架 → gloss", font=self.f_sub, fill=self.MUTED)
        d.text((x1, 34), "CPU 推理 · 无 GPU 依赖", font=self.f_small, fill=self.MUTED, anchor="ra")
        d.line((x0, 78, x1, 78), fill=self.BORDER, width=1)

        # 当前候选
        d.text((x0, 92), "当前候选", font=self.f_label, fill=self.MUTED)
        cand = state.get("candidate") or ""
        conf = state.get("conf") or 0.0
        if cand:
            d.text((x0, 112), cand, font=self.f_big, fill=self.ACCENT)
            d.text((x1, 128), f"{conf*100:4.1f}%", font=self.f_mid, fill=self.ACCENT, anchor="ra")
        else:
            d.text((x0, 128), "等待动作…", font=self.f_mid, fill=(90, 99, 110))

        # 候选保持进度条（min_steps 的进度可视化）
        steps, need = state.get("steps", 0), state.get("min_steps", 4)
        bar_y = 182
        d.rounded_rectangle((x0, bar_y, x1, bar_y + 7), 4, fill=(32, 39, 48))
        if steps:
            frac = min(1.0, steps / max(1, need))
            d.rounded_rectangle((x0, bar_y, x0 + int((x1 - x0) * frac), bar_y + 7), 4, fill=self.ACCENT)

        # 概率分布 top3
        probs = state.get("probs") or []
        vocab = state.get("vocab") or []
        y = 204
        if probs and vocab:
            order = np.argsort(probs)[::-1][:3]
            for rank, idx in enumerate(order):
                p = float(probs[idx])
                name = vocab[idx]
                is_idle = name.startswith("<") or name.startswith("_")
                c = self.MUTED if is_idle else self.TEXT
                d.text((x0, y), name, font=self.f_body, fill=c)
                bx = x0 + 96
                d.rounded_rectangle((bx, y + 8, bx + 210, y + 16), 4, fill=(32, 39, 48))
                wbar = int(210 * min(1.0, p))
                if wbar > 0:
                    d.rounded_rectangle((bx, y + 8, bx + wbar, y + 16), 4,
                                        fill=self.ACCENT if rank == 0 else (58, 110, 150))
                d.text((x1, y), f"{p*100:4.1f}", font=self.f_body, fill=c, anchor="ra")
                y += 30

        # 已识别序列
        y = 316
        d.line((x0, y - 12, x1, y - 12), fill=self.BORDER, width=1)
        d.text((x0, y), "gloss 序列", font=self.f_label, fill=self.MUTED)
        d.text((x1, y), f"{len(state.get('events', []))} 个事件", font=self.f_label, fill=self.MUTED, anchor="ra")
        y += 28
        evs = state.get("events", [])[-3:]
        if not evs:
            d.text((x0, y + 6), "等待识别…", font=self.f_body, fill=(90, 99, 110))
        for i, e in enumerate(evs):
            newest = i == len(evs) - 1
            row_h = 44
            if newest:
                d.rounded_rectangle((x0 - 8, y - 4, x1, y + row_h - 10), 8, fill=(26, 40, 52))
            d.text((x0 + 4, y + 4), f"{e['start']:5.2f}s", font=self.f_small, fill=self.MUTED)
            d.text((x0 + 76, y), e["gloss"], font=self.f_mid, fill=self.ACCENT if newest else self.TEXT)
            d.text((x1 - 6, y + 4), f"{e['conf']*100:.0f}%", font=self.f_small, fill=self.MUTED, anchor="ra")
            y += row_h

        # 字幕
        sub_y = 490
        d.rounded_rectangle((x0, sub_y, x1, sub_y + 84), 10, fill=self.PANEL, outline=self.BORDER, width=1)
        d.text((x0 + 14, sub_y + 8), "字幕", font=self.f_label, fill=self.MUTED)
        text = " ".join(e["gloss"] for e in state.get("events", [])[-8:]) or "……"
        lines = self._wrap(text, self.f_subtitle, x1 - x0 - 28, 2)
        for i, line in enumerate(lines):
            d.text((x0 + 14, sub_y + 30 + i * 34), line, font=self.f_subtitle, fill=self.TEXT)

        # 状态栏
        fy = sub_y + 98
        d.line((x0, fy - 6, x1, fy - 6), fill=self.BORDER, width=1)
        status = state.get("status", "")
        d.text((x0, fy), status, font=self.f_small, fill=self.MUTED)
        d.text((x1, fy), "PoseTCN 1.02M · seq_len 40 · stride 2", font=self.f_small,
               fill=self.MUTED, anchor="ra")
        d.text((x0, fy + 40), "合成数据演示（本机无摄像头）· 事件含 start/end，可直接对接 seq2seq / TTS",
               font=self.f_small, fill=(96, 105, 116))
        return np.array(cv)

    @staticmethod
    def _wrap(text: str, font, max_w: int, max_lines: int) -> list[str]:
        lines, cur = [], ""
        for ch in text:
            if font.getlength(cur + ch) > max_w:
                lines.append(cur)
                cur = ch
                if len(lines) == max_lines:
                    break
            else:
                cur += ch
        else:
            if cur:
                lines.append(cur)
        return lines[:max_lines]


class VideoSink:
    """优先用 ffmpeg 编 H.264（浏览器可直接播放），没有就退回 OpenCV mp4v。"""

    def __init__(self, path: Path, width: int, height: int, fps: int = 25):
        self.path = path
        self.mode = "cv2"
        self.proc = None
        self.vw = None
        try:
            import subprocess

            import imageio_ffmpeg

            exe = imageio_ffmpeg.get_ffmpeg_exe()
            cmd = [
                exe, "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
                "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
            ]
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            self.mode = "ffmpeg"
        except Exception:
            import cv2 as _cv2

            self.vw = _cv2.VideoWriter(str(path), _cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    def write(self, bgr: np.ndarray) -> None:
        if self.mode == "ffmpeg":
            self.proc.stdin.write(np.ascontiguousarray(bgr).tobytes())
        else:
            self.vw.write(bgr)

    def close(self) -> None:
        if self.mode == "ffmpeg":
            self.proc.stdin.close()
            self.proc.wait()
        else:
            self.vw.release()


def _overlay_skeleton(img_bgr: np.ndarray, kps: np.ndarray, neck: bool = True) -> np.ndarray:
    """在画面上叠一层细骨架。

    kps[i,3] 是置信度；真实素材里手常常出画（特写镜头），
    这一步必须按置信度跳过缺失点，否则会连出一条指向左上角的假线。
    """
    import cv2

    h, w = img_bgr.shape[:2]
    out = img_bgr.copy()

    def ok(i: int) -> bool:
        return float(kps[i, 3]) > 0.3

    def pt(i):
        return int(kps[i, 0] * w), int(kps[i, 1] * h)

    CY = (255, 214, 96)          # BGR
    overlay = out.copy()
    pose_edges = ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16)) if not neck else \
        ((0, 11), (0, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16))
    for a, b in pose_edges:
        if ok(a) and ok(b):
            cv2.line(overlay, pt(a), pt(b), CY, 2, cv2.LINE_AA)
    edges = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
             (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
             (15, 16), (13, 17), (17, 18), (18, 19), (19, 20))

    def imputed(i: int) -> bool:
        """补齐出来的点：坐标可用但不是真观测（conf 约 0.1）。"""
        return 0.05 < float(kps[i, 3]) <= 0.3

    for base in (25, 46):
        for a, b in edges:
            ia, ib = base + a, base + b
            if ok(ia) and ok(ib):
                cv2.line(overlay, pt(ia), pt(ib), (255, 186, 120), 1, cv2.LINE_AA)
            elif (imputed(ia) and imputed(ib)):
                # 暗色细线：告诉观众这只手是"按腕点补齐的估计值"，不是实测
                cv2.line(overlay, pt(ia), pt(ib), (120, 110, 96), 1, cv2.LINE_AA)
    for i in (11, 12, 13, 14, 15, 16):
        if ok(i):
            cv2.circle(overlay, pt(i), 3, CY, -1, cv2.LINE_AA)
    mask = np.zeros(img_bgr.shape[:2], dtype=np.uint8)
    for a, b in pose_edges:
        if ok(a) and ok(b):
            cv2.line(mask, pt(a), pt(b), 255, 3, cv2.LINE_AA)
    for base in (25, 46):
        for a, b in edges:
            if ok(base + a) and ok(base + b):
                cv2.line(mask, pt(base + a), pt(base + b), 255, 2, cv2.LINE_AA)
    m = (mask[..., None] > 0).astype(np.float32) * 0.55
    return (out * (1 - m) + overlay * m).astype(np.uint8)


# --------------------------------------------------------------------- 主流程
def render(weights: Path, out_path: Path, timeline_path: Path) -> dict:
    import cv2

    # 表演脚本：idle -> 你好 -> idle -> 谢谢 -> idle -> 再见 -> idle
    # 单个词控制在 40 帧（1.6s）以内，正好落进 seq_len=40 的滑窗
    plan = [(0, 28)]
    for label in (1, 2, 3):
        plan += [(label, 40), (0, 22)]
    plan.append((0, 34))

    rng = np.random.default_rng(5)
    body_kw = dict(dx=-6.0, dy=0.0, scale=1.0)
    rows = []
    for label, n in plan:
        rows.append(make_clip(label, frames=n, rng=rng, **body_kw))
    rows = np.concatenate(rows, axis=0)
    total = len(rows)

    stub = SimExtractor(rows)
    pipe = SignPipeline(
        weights=str(weights),
        config=PipelineConfig(seq_len=40, stride=2, threshold=0.5, ema=0.5, min_steps=4, cooldown_sec=1.0),
        extractor=stub,
    )
    canvas = Canvas()
    writer = VideoSink(out_path, canvas.w, canvas.h, 25)
    print(f"[编码] {writer.mode}")
    events = []
    last_probs = None
    last_q = 0.0
    t0 = time.time()

    for i in range(total):
        t = i / 25.0
        kps = rows[i]
        fig = _overlay_skeleton(render_figure(kps), kps)
        out = pipe.step(fig, t)
        if out["probs"]:
            last_probs = out["probs"]
            last_q = out["quality"]
        for e in out["events"]:
            events.append(e.to_dict())
            print(f"  [{e.start:5.2f}-{e.end:5.2f}s] {e.gloss}  conf={e.conf:.2f}")

        state = {
            "candidate": out["state"].get("candidate", ""),
            "conf": out["state"].get("conf", 0.0),
            "steps": out["state"].get("steps", 0),
            "min_steps": 4,
            "probs": last_probs,
            "vocab": pipe.vocab,
            "events": events,
            "status": f"frame {i+1:03d}/{total}  ·  质量 {last_q:.2f}  ·  gloss {len(events)}",
        }
        frame_bgr = cv2.cvtColor(canvas.frame(fig, t, state), cv2.COLOR_RGB2BGR)
        writer.write(frame_bgr)

    writer.close()
    pipe.close()
    elapsed = time.time() - t0

    payload = {
        "video": str(out_path),
        "frames": total,
        "duration_sec": round(total / 25.0, 2),
        "render_sec": round(elapsed, 1),
        "gloss": events,
        "text": " ".join(e["gloss"] for e in events),
    }
    timeline_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "demo_raw"))
    ap.add_argument("--weights", default=str(ROOT / "weights" / "demo.pt"))
    ap.add_argument("--out", default=str(ROOT / "demo" / "signflow_demo.mp4"))
    ap.add_argument("--per-class", type=int, default=30)
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()

    data_dir = Path(args.data)
    weights = Path(args.weights)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    weights.parent.mkdir(parents=True, exist_ok=True)

    if not args.skip_train:
        if not (data_dir / "你好").exists():
            build_dataset(data_dir, per_class=args.per_class)
        from signflow.train import train

        summary = train(data_dir=str(data_dir), out=str(weights), epochs=args.epochs,
                        batch_size=16, seq_len=40)
        print(f"[训练] 最佳验证准确率 {summary['best_acc']*100:.2f}%  vocab={summary['vocab']}")

    payload = render(weights, out, out.with_suffix(".json"))
    size_mb = out.stat().st_size / 1e6
    print(f"\n[完成] {out}  {payload['duration_sec']}s  {payload['frames']} 帧  {size_mb:.2f}MB")
    print(f"[完成] gloss = {payload['text']}")
    print(f"[完成] 事件 {len(payload['gloss'])} 个：")
    for e in payload["gloss"]:
        print(f"        {e['start']:5.2f} - {e['end']:5.2f}s  {e['gloss']}  {e['conf']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
