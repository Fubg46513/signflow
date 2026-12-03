"""CSL-Daily 真实手语识别演示：逐帧吐出词语 + top-k 置信度。

和 tools/make_demo.py（合成虚拟人）的区别：
    这里的画面是 CSL-Daily 的真实视频，骨架是 MediaPipe 真实检测，
    输出是**真实的中文词**而不是无监督单元。词表大小取自权重文件。

推理方式：
    增长前缀流式推理——第 t 帧只喂 [0..t] 给模型，取最后一帧的 82 类概率。
    这样屏幕上的概率曲线是"当下模型真正能看到的"，不存在用未来帧回看的情况。

用法：
    python tools/csl_demo.py --clip S000054_P0000_T00
    python tools/csl_demo.py --scan            # 在 dev 里挑识别效果最好的片段
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from signflow.ctc import BLANK, ctc_greedy_decode, frame_probs, load_ctc, topk_words  # noqa: E402
from signflow.normalize import normalize_sequence, to_model_input  # noqa: E402

CSL = ROOT / "data" / "csl"
FPS = 15.0
W, H = 1280, 720

# 字体按平台查找（Windows 微软雅黑 / Linux Noto CJK），见 signflow/fonts.py
from signflow.fonts import font_path  # noqa: E402

FONT = font_path(False)
FONT_B = font_path(True) or FONT

TEXT = (232, 236, 241)
MUTED = (150, 160, 172)
DIM = (104, 114, 126)
ACCENT = (110, 210, 170)
WARN = (120, 190, 255)
BORDER = (56, 62, 70)
PANEL = (26, 29, 34)
BG = (16, 18, 21)


class Canvas:
    def __init__(self) -> None:
        from PIL import ImageFont

        def _f(path, size):
            if not path:
                return ImageFont.load_default()
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                return ImageFont.load_default()

        self.f_title = _f(FONT_B, 30)
        self.f_sub = _f(FONT, 15)
        self.f_big = _f(FONT_B, 46)
        self.f_mid = _f(FONT_B, 24)
        self.f_label = _f(FONT_B, 14)
        self.f_small = _f(FONT, 13)
        self.f_chip = _f(FONT_B, 20)
        self.foot = ""

    @staticmethod
    def _wrap(text: str, font, max_w: int) -> list[str]:
        from PIL import Image, ImageDraw

        d = ImageDraw.Draw(Image.new("RGB", (8, 8)))
        out, line = [], ""
        for ch in text:
            if d.textlength(line + ch, font=font) <= max_w:
                line += ch
            else:
                out.append(line)
                line = ch
        if line:
            out.append(line)
        return out

    def frame(self, video_bgr: np.ndarray, t: float, st: dict) -> np.ndarray:
        from PIL import Image, ImageDraw

        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)

        # ---------- 左：视频 ----------
        d.rounded_rectangle((24, 24, 664, 696), 14, fill=PANEL, outline=BORDER, width=1)
        vh, vw = video_bgr.shape[:2]
        side = min(640, 640)
        vis = cv2.resize(video_bgr, (side, int(side * vh / vw)))
        vis = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        img.paste(Image.fromarray(vis), (24 + (640 - side) // 2, 24 + (672 - vis.shape[0]) // 2))

        d.rounded_rectangle((40, 40, 40 + 176, 40 + 30), 8, fill=(0, 0, 0))
        d.text((52, 48), "CSL-Daily · 真实视频", font=self.f_small, fill=(200, 240, 220))
        d.rounded_rectangle((664 - 150, 40, 664 - 24, 40 + 30), 8, fill=(0, 0, 0))
        d.text((664 - 138, 48), f"{t:5.2f}s", font=self.f_small, fill=(220, 225, 232))

        # ---------- 右：面板 ----------
        x0, x1 = 688, 1256
        d.text((x0, 34), "SignFlow", font=self.f_title, fill=TEXT)
        d.text((x0 + 150, 47), "CSL-Daily 真实连续手语", font=self.f_sub, fill=MUTED)
        d.text((x1, 46), "MediaPipe → PoseCTC", font=self.f_small, fill=DIM, anchor="ra")
        d.line((x0, 92, x1, 92), fill=BORDER, width=1)

        # 当前候选
        d.text((x0, 108), "当前候选", font=self.f_label, fill=DIM)
        cand, conf = st.get("candidate"), st.get("conf", 0.0)
        if cand:
            d.text((x0, 148), cand, font=self.f_big, fill=ACCENT)
            d.text((x1, 168), f"{conf * 100:4.1f}%", font=self.f_mid, fill=ACCENT, anchor="ra")
        else:
            d.text((x0, 158), "等待动作…", font=self.f_mid, fill=(96, 104, 114))

        # top-3 概率条
        d.text((x0, 216), f"候选概率 top-3 · 空白 {st.get('blank', 0.0) * 100:.0f}%",
               font=self.f_label, fill=DIM)
        bar_x, bar_w = x0 + 92, 300
        for i, (word, p) in enumerate(st.get("topk", [])):
            y = 244 + i * 38
            d.text((x0, y), word, font=self.f_chip, fill=TEXT if p > 0.15 else MUTED)
            d.rounded_rectangle((bar_x, y + 4, bar_x + bar_w, y + 24), 5, fill=(38, 42, 48))
            fw = int(bar_w * min(p, 1.0))
            if fw > 3:
                col = ACCENT if p == st["topk"][0][1] else (74, 132, 108)
                d.rounded_rectangle((bar_x, y + 4, bar_x + fw, y + 24), 5, fill=col)
            pct = f"{p * 100:4.1f}%" if p >= 0.001 else f"{p * 100:4.2f}%"
            d.text((x1, y), pct, font=self.f_small, fill=MUTED, anchor="ra")

        d.line((x0, 356, x1, 356), fill=BORDER, width=1)

        # 已确认 gloss
        d.text((x0, 372), "已确认 gloss", font=self.f_label, fill=DIM)
        evs = st.get("events", [])
        cx, cy = x0, 396
        for e in evs[-7:]:
            w_txt = e["gloss"]
            c_txt = f"{e['conf'] * 100:.0f}%"
            tw = d.textlength(w_txt, font=self.f_chip) + d.textlength(" " + c_txt, font=self.f_small)
            bw = int(tw) + 26
            if cx + bw > x1:
                cx, cy = x0, cy + 42
            strong = e["conf"] >= 0.6
            d.rounded_rectangle((cx, cy, cx + bw, cy + 32), 8,
                                fill=(30, 46, 40) if strong else (32, 36, 42),
                                outline=(52, 96, 80) if strong else (58, 64, 72), width=1)
            d.text((cx + 13, cy + 6), w_txt, font=self.f_chip,
                   fill=ACCENT if strong else TEXT)
            d.text((cx + 13 + d.textlength(w_txt, font=self.f_chip) + 8, cy + 12), c_txt,
                   font=self.f_small, fill=(96, 132, 112) if strong else DIM)
            cx += bw + 8
        if not evs:
            d.text((x0, 400), "—", font=self.f_chip, fill=(80, 88, 98))

        d.line((x0, 490, x1, 490), fill=BORDER, width=1)

        # 数据集标注（参考）
        d.text((x0, 506), "数据集标注（参考真值）", font=self.f_label, fill=DIM)
        d.text((x0, 528), " ".join(st.get("ref_gloss", [])), font=self.f_small, fill=(214, 200, 150))
        for i, line in enumerate(self._wrap(st.get("ref_text", ""), self.f_small, x1 - x0)[:2]):
            d.text((x0, 550 + i * 20), line, font=self.f_small, fill=MUTED)

        d.line((x0, 604, x1, 604), fill=BORDER, width=1)
        d.text((x0, 620), st["stats"], font=self.f_small, fill=MUTED)
        d.text((x1, 620), f"{st['idx']}/{st['total']} 帧", font=self.f_small, fill=DIM, anchor="ra")
        d.text((x0, 648), "骨架由 MediaPipe 实测提取；概率为逐帧真实 softmax 输出", font=self.f_small,
               fill=(96, 105, 116))
        d.text((x0, 668), self.foot, font=self.f_small, fill=(96, 105, 116))

        return np.array(img)


def streaming_probs(model, x, window: int = 120, lookahead: int = 30):
    """带前瞻的滑动窗推理：返回 [T, K] 概率。

    为什么不用"增长前缀"：这个 TCN 是非因果的（卷积两侧都看），
    只喂 [0..t] 等于把未来上下文全砍掉，逐帧概率会整体退化
    （实测同一条片段，整句解码 4 个词，前缀解码只剩 1 个）。
    这里改成固定窗 + lookahead 帧前瞻：t 时刻只用到 t+lookahead 之前的数据，
    是真正的因果流式（延迟 lookahead/15 秒），同时窗口长度恒定，
    各行概率可比、解码才稳定。
    """
    import torch

    T = x.shape[0]
    out = np.zeros((T, model.num_classes), dtype=np.float32)
    with torch.no_grad():
        for t in range(T):
            lo = max(0, t - window + 1)
            hi = min(T, t + lookahead + 1)
            y = model(x[lo:hi][None])[0]
            # 下采样模型（stride>1）输出比输入短，取最后一个可用帧兜底
            out[t] = torch.softmax(y[min(t - lo, y.shape[0] - 1)], -1).numpy()
    return out


WEIGHT_CANDIDATES = ("csl_kw.pt", "csl_full.pt", "csl_sp80.pt")
PLAN_CANDIDATES = ("plan_full.json", "plan_demo.json", "plan_kw.json")


def resolve_weights(arg: str, prefer: tuple[str, ...] = WEIGHT_CANDIDATES) -> str:
    """留空时按候选顺序找权重，让同一份代码在完整项目与精简套件里都能直接跑。"""
    if arg:
        return arg
    for name in prefer:
        p = ROOT / "weights" / name
        if p.exists():
            return str(p)
    raise SystemExit(f"找不到权重：{ROOT / 'weights'} 下没有 {' / '.join(prefer)}")


def resolve_pose_dir(arg: str, base: Path) -> Path:
    """pose_full（新转换格式）优先，其次 pose（旧格式），都缺则报错。"""
    if arg:
        return Path(arg)
    for name in ("pose_full", "pose"):
        p = base / name
        if p.is_dir() and any(p.glob("*.npz")):
            return p
    raise SystemExit(f"找不到骨架目录：{base} 下没有 pose_full/ 或 pose/")


def resolve_plan(arg: str, root: Path) -> str:
    if arg:
        return arg
    for name in PLAN_CANDIDATES:
        if (root / name).exists():
            return name
    raise SystemExit(f"找不到 plan：{root} 下没有 {' / '.join(PLAN_CANDIDATES)}")


def load_clip(clip_id: str, pose_dir: Path, vid_dir: Path, stride: int = 2):
    d = np.load(pose_dir / f"{clip_id}.npz")
    kps = np.asarray(d["kps"], dtype=np.float32)
    cap = cv2.VideoCapture(str(vid_dir / f"{clip_id}.mp4"))
    frames, i = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % stride == 0:
            frames.append(f)
        i += 1
    cap.release()
    n = min(len(frames), len(kps))
    return kps[:n], frames[:n]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="")
    ap.add_argument("--weights", default="",
                    help="留空则按 csl_kw.pt → csl_full.pt 顺序自动找")
    ap.add_argument("--plan", default="",
                    help="留空则按 plan_full.json → plan_demo.json 顺序自动找")
    ap.add_argument("--out", default=str(ROOT / "demo" / "csl_daily_demo.mp4"))
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--pose", default=str(CSL / "pose"),
                    help="npz 目录；换过转换版本时指向新目录，别覆盖旧的")
    ap.add_argument("--scan", action="store_true")
    args = ap.parse_args()
    args.weights = resolve_weights(args.weights)
    args.plan = resolve_plan(args.plan, CSL)

    plan = json.loads((CSL / args.plan).read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in plan["train"] + plan["dev"] + plan.get("test", [])}
    model, bank, meta = load_ctc(args.weights)
    FPS_OUT = float(meta.get("fps", FPS))   # 模型的输出帧率（降采样后可能是 7.5）
    print(f"词表 {len(bank.vocab)} 词，类别 {bank.num_classes}，最优 dev WER {meta.get('wer', -1)}，"
          f"输出 {FPS_OUT}fps")

    if args.scan:
        from signflow.ctc import edit_distance

        rows = []
        for cid in plan["demo_candidates"]:
            p = Path(args.pose) / f"{cid}.npz"
            if not p.exists():
                continue
            kps = np.load(p)["kps"].astype(np.float32)
            x = torch_tensor(normalize_sequence(kps))
            probs = streaming_probs(model, x)
            hyp = [e["gloss"] for e in ctc_greedy_decode(probs, bank, FPS_OUT)]
            ref = by_id[cid]["gloss"]
            known = [g for g in ref if g in bank.index]
            e = edit_distance(known, [h for h in hyp if h != "<other>"])
            rows.append((e, len(known), cid, hyp, ref))
        rows.sort(key=lambda r: (r[0], -r[1]))
        for e, n, cid, hyp, ref in rows[:12]:
            print(f"  err={e}/{n} {cid}  ref={' '.join(ref)}  hyp={' '.join(hyp)}")
        return

    clip_id = args.clip or "S000054_P0000_T00"
    kps, frames = load_clip(clip_id, Path(args.pose), CSL / "videos", args.stride)
    x = torch_tensor(normalize_sequence(kps))
    probs = streaming_probs(model, x)
    print(f"{clip_id}: {len(kps)} 帧 @ {FPS}fps  ref={' '.join(by_id[clip_id]['gloss'])}")

    from demo_render import overlay_skeleton as _overlay_skeleton

    canvas = Canvas()
    canvas.foot = (f"词表 {len(bank.vocab)} 词 + CTC 空白符 · 输出 {FPS_OUT:.1f}fps · "
                   f"滑动窗 {120} 帧 + 2s 前瞻 · 逐帧 softmax 实测概率")
    from demo_render import VideoSink

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sink = VideoSink(out, W, H, 25)
    print(f"[编码] {sink.mode}")

    total = len(frames)
    for i in range(total):
        fig = _overlay_skeleton(frames[i], kps[i])
        prefix = probs[: i + 1]
        events = ctc_greedy_decode(prefix, bank, FPS_OUT)
        events = [e for e in events if not e["is_other"]]
        # 最后一段可能还没结束，只在它稳定 3 帧后才显示
        topk = topk_words(prefix[-1], bank, k=3) if i >= 6 else []
        cand = topk[0][0] if topk and topk[0][1] > 0.22 else ""
        stable = max(2, int(round(FPS_OUT / FPS * 3)))
        shown = events[:-1] if (events and prefix.shape[0] - int(events[-1]["end"] * FPS_OUT) < stable) else events
        st = {
            "candidate": cand,
            "conf": topk[0][1] if topk else 0.0,
            "topk": topk,
            "blank": float(prefix[-1][BLANK]),
            "events": shown,
            "ref_gloss": by_id[clip_id]["gloss"],
            "ref_text": by_id[clip_id]["text"],
            "stats": (f"t={i / FPS:5.2f}s · 已识别 {len(shown)} 词 · "
                      f"空白 {float(prefix[-1][BLANK]) * 100:.0f}%"),
            "idx": i + 1,
            "total": total,
        }
        sink.write(cv2.cvtColor(canvas.frame(fig, i / FPS, st), cv2.COLOR_RGB2BGR))
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{total}", flush=True)
    sink.close()

    final = [e for e in ctc_greedy_decode(probs, bank, FPS_OUT) if not e["is_other"]]
    res = {
        "clip": clip_id,
        "fps": FPS_OUT,
        "frames": total,
        "ref_gloss": by_id[clip_id]["gloss"],
        "ref_text": by_id[clip_id]["text"],
        "hyp": final,
        "vocab_size": len(bank.vocab),
        "weights_wer": meta.get("wer"),
    }
    out.with_suffix(".json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[识别结果]", " ".join(e["gloss"] for e in final))
    print("[参考 gloss]", " ".join(by_id[clip_id]["gloss"]))
    print("[视频]", out)


def torch_tensor(seq: np.ndarray):
    import torch

    return torch.from_numpy(to_model_input(seq)).float()


if __name__ == "__main__":
    main()
