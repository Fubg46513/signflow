"""把多段 CSL-Daily 实录拼成一条 showcase 视频。

结构：片头 → 每段（章节卡 → 实录逐帧识别 → 交叉淡出）→ 片尾汇总。
和 `csl_demo.py` 的区别：单段渲染只讲清"这一句怎么被认出来"，showcase 要有
节奏对比（章节卡停顿）和收尾（逐段对错一览），所以这里自己做卡片和转场，
但复用 csl_demo 的 Canvas、裁剪窗推理和 demo_render 的编码/骨架叠加。

  python tools/csl_showcase.py --out demo/csl_showcase.mp4
  python tools/csl_showcase.py --clips S004755_P0000_T00,S000020_P0008_T00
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

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import csl_demo as D  # noqa: E402
from demo_render import VideoSink, overlay_skeleton  # noqa: E402
from signflow.ctc import (  # noqa: E402
    BLANK, ctc_greedy_decode, edit_distance, load_ctc, topk_words,
)
from signflow.normalize import normalize_sequence  # noqa: E402

CSL = D.CSL
W, H = D.W, D.H
FPS_SRC, FPS_OUT_VIDEO = 15.0, 25

# 默认选择：1 段全对 + 4 段各错 1 个（含插入、最小对比对、丢词三种典型错误）
DEFAULT_CLIPS = [
    "S004755_P0000_T00",   # 书 封面 内容 足够 多        全对
    "S000020_P0008_T00",   # 他 今天 年龄 4 -> 多少      数字/疑问词混淆
    "S003826_P0002_T00",   # 登记 -> 报名               近义最小对比
    "S000433_P0008_T00",   # 这 你 上网 一直 不行        句首插入
    "S004633_P0000_T00",   # 你 今天 健康 情况 多 好      丢词
]


def _font(size: int, bold: bool = False):
    path = D.FONT_B if bold else D.FONT
    if not path:
        return ImageFont.load_default()
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


F_TITLE = _font(78, True)
F_SUB = _font(24)
F_HUGE = _font(120, True)
F_NUM = _font(52, True)
F_CHAPTER = _font(30, True)
F_BODY = _font(20)
F_SMALL = _font(15)
F_LABEL = _font(14, True)


def _blank_canvas() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (W, H), D.BG)
    return img, ImageDraw.Draw(img)


def _hairline(d, y: int) -> None:
    d.line((80, y, W - 80, y), fill=D.BORDER, width=1)


def slate_intro(n: int, facts: dict) -> np.ndarray:
    img, d = _blank_canvas()
    d.text((80, 168), "SignFlow", font=F_TITLE, fill=D.TEXT)
    d.text((82, 268), "CSL-Daily 连续手语识别 · 骨架到 gloss 的逐帧解码", font=F_SUB, fill=D.MUTED)
    _hairline(d, 330)

    cols = [
        ("词表", str(facts["vocab"]), "词 + CTC 空白符"),
        ("dev WER", f"{facts['wer'] * 100:.1f}%", f"最佳轮次 ep{facts['epoch']}"),
        ("规模", f"{facts['params']:.2f}M", "参数 · 3 层膨胀 TCN"),
    ]
    for i, (label, value, note) in enumerate(cols):
        x = 80 + i * 250
        d.text((x, 372), label, font=F_LABEL, fill=D.DIM)
        d.text((x, 396), value, font=F_NUM, fill=D.ACCENT)
        d.text((x, 462), note, font=F_SMALL, fill=D.MUTED)

    d.text((80, 560), f"接下来 {n} 段真实实录：MediaPipe 骨架 → PoseCTC → 逐帧 softmax → CTC 解码",
           font=F_BODY, fill=D.TEXT)
    d.text((80, 594), "画面右侧为模型在该时刻的真实输出，不是事后补录的结果", font=F_SMALL, fill=D.DIM)
    d.text((80, 668), "CSL-Daily（中国科学技术大学）· 学术研究用途", font=F_SMALL, fill=D.DIM)
    return np.array(img)


def slate_chapter(k: int, n: int, rec: dict, frames: int) -> np.ndarray:
    img, d = _blank_canvas()
    d.text((80, 146), f"{k:02d}", font=F_HUGE, fill=D.ACCENT)
    d.text((80 + int(d.textlength(f"{k:02d}", font=F_HUGE)) + 14, 236), f"/ {n:02d}",
           font=F_CHAPTER, fill=D.DIM)
    d.text((80, 300), rec["id"], font=F_CHAPTER, fill=D.TEXT)
    d.text((80, 342), f"说话人 {rec['id'].split('_')[1]}  ·  片段 {rec['id'].split('_')[2]}",
           font=F_SMALL, fill=D.MUTED)
    _hairline(d, 388)

    d.text((80, 410), "参考 gloss", font=F_LABEL, fill=D.DIM)
    gloss = rec["gloss"]
    x, y = 80, 440
    for g in gloss:
        bw = int(d.textlength(g, font=F_BODY)) + 28
        if x + bw > W - 80:
            x, y = 80, y + 44
        d.rounded_rectangle((x, y, x + bw, y + 36), 8, fill=(28, 33, 30),
                            outline=(48, 74, 62), width=1)
        d.text((x + 14, y + 6), g, font=F_BODY, fill=(214, 200, 150))
        x += bw + 8

    d.text((80, y + 64), rec["text"], font=F_BODY, fill=D.TEXT)
    _hairline(d, y + 128)
    for i, (label, value) in enumerate([
        ("词数", f"{len(gloss)} 个 gloss"),
        ("时长", f"{frames / FPS_SRC:.1f} 秒"),
        ("骨架", f"{frames} 帧 @ {FPS_SRC:.0f} fps"),
    ]):
        cx = 80 + i * 250
        d.text((cx, y + 152), label, font=F_LABEL, fill=D.DIM)
        d.text((cx, y + 176), value, font=F_BODY, fill=D.TEXT)

    d.text((80, 668), "下一段：原视频 + 骨架叠加 + 右侧逐帧识别", font=F_SMALL, fill=D.DIM)
    return np.array(img)


def slate_outro(rows: list[dict], facts: dict) -> np.ndarray:
    img, d = _blank_canvas()
    errs = sum(r["err"] for r in rows)
    refs = sum(r["n_ref"] for r in rows)
    perfect = sum(1 for r in rows if r["err"] == 0)
    d.text((80, 88), "汇总", font=F_CHAPTER, fill=D.TEXT)
    d.text((80 + int(d.textlength("汇总", font=F_CHAPTER)) + 16, 96),
           f"{len(rows)} 段实录 · 每段都是完整句子，不是单帧分类", font=F_SMALL, fill=D.MUTED)
    _hairline(d, 146)

    y = 178
    for i, r in enumerate(rows, 1):
        ok = r["err"] == 0
        d.text((80, y + 4), f"{i:02d}", font=F_SMALL, fill=D.DIM)
        d.text((118, y), f"{r['n_ref'] - r['err']}/{r['n_ref']}", font=F_BODY,
               fill=D.ACCENT if ok else D.WARN)
        d.text((190, y), " ".join(r["ref"]), font=F_BODY, fill=D.TEXT)
        hyp_txt = "与参考完全一致" if ok else (" ".join(r["hyp"]) if r["hyp"] else "—")
        d.text((190, y + 26), "模型：" + hyp_txt, font=F_SMALL, fill=D.MUTED if ok else D.DIM)
        y += 62

    _hairline(d, 512)
    d.text((80, 536), f"词级错误 {errs} / 参考 {refs} 词  →  {100 * (1 - errs / max(refs, 1)):.1f}% 词正确",
           font=F_BODY, fill=D.TEXT)
    d.text((80, 570), f"整句全对 {perfect} / {len(rows)}", font=F_BODY, fill=D.TEXT)
    d.text((80, 620), f"全集口径：dev 1077 段 WER {facts['wer'] * 100:.1f}% · 这 {len(rows)} 段是从 60 个候选里"
                      f"按识别质量挑的，不代表平均难度", font=F_SMALL, fill=D.DIM)
    d.text((80, 668), "greedy CTC 解码，无语言模型后处理，错误类型均为真实模型输出", font=F_SMALL, fill=D.DIM)
    return np.array(img)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="",
                    help="留空则按 csl_full.pt → csl_kw.pt 顺序自动找")
    ap.add_argument("--plan", default="",
                    help="留空则按 plan_full.json → plan_demo.json 顺序自动找")
    ap.add_argument("--pose", default="", help="留空则用 data/csl/pose_full，缺失时退回 pose")
    ap.add_argument("--clips", default=",".join(DEFAULT_CLIPS))
    ap.add_argument("--out", default=str(ROOT / "demo" / "csl_showcase.mp4"))
    ap.add_argument("--stride", type=int, default=2)
    args = ap.parse_args()
    args.weights = D.resolve_weights(args.weights, ("csl_full.pt", "csl_kw.pt"))
    args.plan = D.resolve_plan(args.plan, CSL)
    args.pose = str(D.resolve_pose_dir(args.pose, CSL))

    plan = json.loads((CSL / args.plan).read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in plan["train"] + plan["dev"] + plan.get("test", [])}
    clips = [c.strip() for c in args.clips.split(",") if c.strip()]

    model, bank, meta = load_ctc(args.weights)
    FPS_OUT = float(meta.get("fps", FPS_SRC))
    params = sum(p.numel() for p in model.parameters()) / 1e6
    facts = {"vocab": len(bank.vocab), "wer": float(meta.get("wer", 0)), "epoch": meta.get("epoch", 0),
             "params": params}
    print(f"词表 {facts['vocab']} 词 · dev WER {facts['wer'] * 100:.1f}% @ ep{facts['epoch']} · "
          f"{params:.2f}M 参数 · {len(clips)} 段")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sink = VideoSink(out, W, H, FPS_OUT_VIDEO)
    print(f"[编码] {sink.mode}")

    def emit(rgb: np.ndarray) -> None:
        sink.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    def crossfade(a: np.ndarray, b: np.ndarray, n: int) -> None:
        for i in range(1, n + 1):
            emit((a * (1 - i / n) + b * (i / n)).astype(np.uint8))

    n_total = len(clips)
    intro = slate_intro(n_total, facts)
    black = np.zeros((H, W, 3), np.uint8)
    crossfade(black, intro, 16)
    for _ in range(44):
        emit(intro)

    canvas = D.Canvas()
    canvas.foot = (f"词表 {facts['vocab']} 词 + CTC 空白符 · 输出 {FPS_OUT:.1f}fps · "
                   f"滑动窗 120 帧 + 2s 前瞻 · 逐帧 softmax 实测概率")
    rows: list[dict] = []
    prev = intro

    for k, cid in enumerate(clips, 1):
        rec = by_id[cid]
        kps, frames = D.load_clip(cid, Path(args.pose), CSL / "videos", args.stride)
        n = min(len(frames), len(kps))
        kps, frames = kps[:n], frames[:n]
        probs = D.streaming_probs(model, D.torch_tensor(normalize_sequence(kps)))

        final = [e for e in ctc_greedy_decode(probs, bank, FPS_OUT) if not e["is_other"]]
        hyp = [e["gloss"] for e in final]
        rows.append({"id": cid, "ref": rec["gloss"], "hyp": hyp, "n_ref": len(rec["gloss"]),
                     "err": edit_distance(rec["gloss"], hyp)})
        print(f"  {k}/{n_total} {cid}  {n} 帧  err={rows[-1]['err']}/{rows[-1]['n_ref']}  "
              f"hyp={' '.join(hyp)}")

        canvas.foot = (f"第 {k}/{n_total} 段 · 词表 {facts['vocab']} 词 · 输出 {FPS_OUT:.1f}fps · "
                      f"滑动窗 120 帧 + 2s 前瞻")
        chapter = slate_chapter(k, n_total, rec, n)
        crossfade(prev, chapter, 12)
        for _ in range(22):
            emit(chapter)

        first = None
        for i in range(n):
            fig = overlay_skeleton(frames[i], kps[i])
            prefix = probs[: i + 1]
            events = [e for e in ctc_greedy_decode(prefix, bank, FPS_OUT) if not e["is_other"]]
            topk = topk_words(prefix[-1], bank, k=3) if i >= 6 else []
            cand = topk[0][0] if topk and topk[0][1] > 0.22 else ""
            stable = max(2, int(round(FPS_OUT / FPS_SRC * 3)))
            shown = events[:-1] if (events and prefix.shape[0] - int(events[-1]["end"] * FPS_OUT) < stable) else events
            st = {
                "candidate": cand, "conf": topk[0][1] if topk else 0.0, "topk": topk,
                "blank": float(prefix[-1][BLANK]), "events": shown,
                "ref_gloss": rec["gloss"], "ref_text": rec["text"],
                "stats": (f"t={i / FPS_SRC:5.2f}s · 已识别 {len(shown)} 词 · "
                          f"空白 {float(prefix[-1][BLANK]) * 100:.0f}%"),
                "idx": i + 1, "total": n,
            }
            rgb = canvas.frame(fig, i / FPS_SRC, st)
            if first is None:
                crossfade(chapter, rgb, 10)
                first = rgb
            emit(rgb)
        prev = rgb

    outro = slate_outro(rows, facts)
    crossfade(prev, outro, 14)
    for _ in range(78):
        emit(outro)
    crossfade(outro, black, 12)
    sink.close()

    errs = sum(r["err"] for r in rows)
    refs = sum(r["n_ref"] for r in rows)
    print(f"[汇总] 词级错误 {errs}/{refs} → {100 * (1 - errs / max(refs, 1)):.1f}% 词正确 · "
          f"整句全对 {sum(1 for r in rows if r['err'] == 0)}/{len(rows)}")
    print("[视频]", out)


if __name__ == "__main__":
    main()
