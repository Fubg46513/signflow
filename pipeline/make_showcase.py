"""三段式展示片：手语 → gloss → 中文句子 → 语音。

和 `csl_showcase.py` 的区别：那条只讲"识别"，右侧面板到 gloss 就结束。
这条要把后两段也演出来，所以每段拆成两个阶段：

    实录  原视频 + 骨架叠加 + 逐帧 softmax → gloss 链（和 csl_showcase 一样）
    朗读  画面定格、句子定稿、波形随音频推进（新增）

音频不是在整片后面统一配音，而是**按段落在时间轴上就位**：先算出每个
朗读段的起始帧，再把 Piper 的 wav 写进对应位置，最后用 ffmpeg 合轨。
这样"句子出现的那一刻"和"声音响起的那一刻"由同一套帧号保证，不会漂移。

  python pipeline/make_showcase.py
  python pipeline/make_showcase.py --clips S000708_P0008_T00,S000201_P0008_T00
"""

from __future__ import annotations

import argparse
import io
import time
import json
import subprocess
import sys
import wave
from pathlib import Path

import cv2
import numpy as np

SUITE = Path(__file__).resolve().parent.parent
SLR, G2T, TTS = SUITE / "slr", SUITE / "g2t", SUITE / "tts"
sys.path.insert(0, str(SLR))
sys.path.insert(0, str(SLR / "tools"))
sys.path.insert(0, str(G2T))

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import csl_demo as D  # noqa: E402
from demo_render import VideoSink, overlay_skeleton  # noqa: E402
from signflow.ctc import BLANK, ctc_greedy_decode, edit_distance, load_ctc, topk_words  # noqa: E402
from signflow.normalize import normalize_sequence  # noqa: E402

CSL = D.CSL
W, H = D.W, D.H
FPS_SRC = 15.0
FPS_VIDEO = 25

TEXT, MUTED, DIM = D.TEXT, D.MUTED, D.DIM
ACCENT, WARN, BORDER, PANEL, BG = D.ACCENT, D.WARN, D.BORDER, D.PANEL, D.BG
SENT_COL = (150, 205, 255)      # 句子用偏冷色，和 gloss 的暖黄区分开
WAVE_DONE = (98, 200, 160)
WAVE_TODO = (58, 66, 74)


def char_dist(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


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
F_NUM = _font(50, True)
F_HUGE = _font(120, True)
F_CHAPTER = _font(30, True)
F_BODY = _font(21)
F_SENT = _font(26, True)
F_SMALL = _font(15)
F_LABEL = _font(14, True)


def _blank():
    img = Image.new("RGB", (W, H), BG)
    return img, ImageDraw.Draw(img)


def _hairline(d, y, x0=80, x1=W - 80):
    d.line((x0, y, x1, y), fill=BORDER, width=1)


def _chip(d, x, y, text, font, fg, bg, border):
    bw = int(d.textlength(text, font=font)) + 24
    d.rounded_rectangle((x, y, x + bw, y + 32), 8, fill=bg, outline=border, width=1)
    d.text((x + 12, y + 5), text, font=font, fill=fg)
    return bw


def valid_len(kps: np.ndarray) -> int:
    """第一个"关键点全零"帧的位置。

    pose_full 里每段尾部约 25% 的帧，73 个点全部是 (0.001, 0.001, 1.0)
    ——上游提取在这一段没出数据、被填了占位值。这些帧喂给模型等于静默，
    识别不受影响，但画面上的骨架会整段消失。展示片截到第一个无效帧为止。
    """
    for i in range(kps.shape[0]):
        if float(np.abs(kps[i, :, :2]).max()) < 0.01:
            return i
    return kps.shape[0]


def wave_envelope(samples: np.ndarray, buckets: int = 88) -> np.ndarray:
    """把一段音频压成 buckets 个 0..1 的柱高（取每段峰值，比 RMS 更有起伏）。"""
    if samples.size == 0:
        return np.zeros(buckets, dtype=np.float32)
    a = np.abs(samples.astype(np.float32))
    edges = np.linspace(0, a.size, buckets + 1).astype(int)
    env = np.array([a[edges[i]:max(edges[i] + 1, edges[i + 1])].max() for i in range(buckets)],
                   dtype=np.float32)
    peak = float(env.max()) or 1.0
    return np.clip(env / peak, 0, 1)


class ChainCanvas:
    """左视频 + 右面板。面板比 csl_showcase 多出「翻译」和「波形」两块。"""

    X0, X1 = 688, 1256

    def __init__(self) -> None:
        self.f_title = _font(30, True)
        self.f_sub = _font(15)
        self.f_big = _font(42, True)
        self.f_mid = _font(22, True)
        self.f_chip = _font(19, True)
        self.f_sent = F_SENT
        self.f_small = F_SMALL
        self.f_label = F_LABEL
        self.foot = ""

    def frame(self, video_bgr: np.ndarray, t: float, st: dict) -> np.ndarray:
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)

        # ---------------- 左：视频 ----------------
        d.rounded_rectangle((24, 24, 664, 696), 14, fill=PANEL, outline=BORDER, width=1)
        vh, vw = video_bgr.shape[:2]
        vis = cv2.resize(video_bgr, (640, int(640 * vh / vw)))
        vis = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        if st.get("dim"):
            vis = (vis.astype(np.float32) * 0.82).astype(np.uint8)
        img.paste(Image.fromarray(vis), (24, 24 + (672 - vis.shape[0]) // 2))

        d.rounded_rectangle((40, 40, 216, 70), 8, fill=(0, 0, 0))
        d.text((52, 48), "CSL-Daily · 真实视频", font=self.f_small, fill=(200, 240, 220))
        d.rounded_rectangle((514, 40, 640, 70), 8, fill=(0, 0, 0))
        d.text((628, 48), f"{t:5.2f}s", font=self.f_small, fill=(220, 225, 232), anchor="ra")
        if st.get("phase") == "tts":
            d.rounded_rectangle((40, 660, 214, 690), 8, fill=(0, 0, 0))
            d.text((52, 668), "语音播报中", font=self.f_small, fill=(150, 205, 255))

        x0, x1 = self.X0, self.X1
        d.text((x0, 34), "SignFlow", font=self.f_title, fill=TEXT)
        d.text((x0 + 148, 47), "手语 → gloss → 句子", font=self.f_sub, fill=MUTED)
        d.text((x1, 46), "MediaPipe → PoseCTC", font=self.f_small, fill=DIM, anchor="ra")
        _hairline(d, 92, x0, x1)

        # ---------------- 当前候选 ----------------
        d.text((x0, 104), "当前候选", font=self.f_label, fill=DIM)
        cand, conf = st.get("candidate", ""), st.get("conf", 0.0)
        if cand:
            d.text((x0, 130), cand, font=self.f_big, fill=ACCENT)
            d.text((x1, 148), f"{conf * 100:4.1f}%", font=self.f_mid, fill=ACCENT, anchor="ra")
        elif st.get("phase") == "tts":
            d.text((x0, 140), "识别完成", font=self.f_mid, fill=(126, 148, 138))
        elif st.get("events"):
            d.text((x0, 140), "— 词间停顿", font=self.f_mid, fill=(92, 100, 112))
        else:
            d.text((x0, 140), "等待动作…", font=self.f_mid, fill=(96, 104, 114))

        if st.get("phase") == "tts":
            self._panel_stats(d, st)
            _hairline(d, 318, x0, x1)
            self._panel_gloss(d, st)
            _hairline(d, 440, x0, x1)
            self._panel_sentence(d, st)
            _hairline(d, 536, x0, x1)
            self._panel_wave(d, st)
            self._panel_foot(d, st)
            return np.array(img)

        # ---------------- top-3 ----------------
        d.text((x0, 194), f"候选概率 top-3 · 空白 {st.get('blank', 0.0) * 100:.0f}%",
               font=self.f_label, fill=DIM)
        bar_x, bar_w = x0 + 86, 296
        topk = st.get("topk", [])
        for i in range(3):
            y = 218 + i * 32
            if i >= len(topk):
                break
            word, p = topk[i]
            d.text((x0, y), word, font=self.f_chip, fill=TEXT if p > 0.15 else MUTED)
            d.rounded_rectangle((bar_x, y + 3, bar_x + bar_w, y + 22), 5, fill=(38, 42, 48))
            fw = int(bar_w * min(p, 1.0))
            if fw > 3:
                col = ACCENT if i == 0 else (74, 132, 108)
                d.rounded_rectangle((bar_x, y + 3, bar_x + fw, y + 22), 5, fill=col)
            d.text((x1, y - 1), f"{p * 100:4.1f}%", font=self.f_small, fill=MUTED, anchor="ra")

        _hairline(d, 318, x0, x1)

        # ---------------- gloss 链 ----------------
        d.text((x0, 330), "已确认 gloss", font=self.f_label, fill=DIM)
        evs = st.get("events", [])
        cx, cy = x0, 352
        for e in evs[-8:]:
            txt = e["gloss"]
            bw = int(d.textlength(txt, font=self.f_chip)) + 24
            if cx + bw > x1:
                cx, cy = x0, cy + 38
            strong = e.get("conf", 1.0) >= 0.6
            d.rounded_rectangle((cx, cy, cx + bw, cy + 30), 8,
                                fill=(30, 46, 40) if strong else (32, 36, 42),
                                outline=(52, 96, 80) if strong else (58, 64, 72), width=1)
            d.text((cx + 12, cy + 4), txt, font=self.f_chip, fill=ACCENT if strong else TEXT)
            cx += bw + 6
        if not evs:
            d.text((x0, 356), "—", font=self.f_chip, fill=(80, 88, 98))

        _hairline(d, 440, x0, x1)

        # ---------------- 句子 ----------------
        d.text((x0, 452), "Gloss2Text · 语句重组", font=self.f_label, fill=DIM)
        d.text((x1, 452), "18.24M · beam 4", font=self.f_small, fill=DIM, anchor="ra")
        sent = st.get("sent", "")
        shown = st.get("sent_shown", "")
        if shown:
            d.text((x0, 476), shown, font=self.f_sent, fill=SENT_COL)
            if st.get("sent_done") and st.get("ref_text"):
                d.text((x0, 508), "参考：" + st["ref_text"], font=self.f_small, fill=DIM)
        elif sent:
            d.text((x0, 480), "…", font=self.f_sent, fill=(90, 100, 112))
        else:
            d.text((x0, 480), "等待 gloss 定稿…", font=self.f_small, fill=(90, 100, 112))

        _hairline(d, 536, x0, x1)

        # ---------------- 波形 ----------------
        d.text((x0, 546), "Piper TTS · zh_CN-huayan", font=self.f_label, fill=DIM)
        env = st.get("env")
        dur = float(st.get("audio_dur", 0) or 0)
        played = float(st.get("audio_t", 0) or 0)
        if env is not None and dur > 0:
            d.text((x1, 546), f"{played:4.2f} / {dur:.2f}s", font=self.f_small,
                   fill=MUTED if played < dur else ACCENT, anchor="ra")
            n = len(env)
            area_x, area_y, area_w, area_h = x0, 570, x1 - x0, 58
            step = area_w / n
            ratio = min(1.0, played / dur) if dur else 0.0
            cut = int(n * ratio)
            for i, v in enumerate(env):
                hgt = max(2, int(v * area_h))
                bx = area_x + i * step
                col = WAVE_DONE if i < cut else WAVE_TODO
                d.rectangle((bx, area_y + (area_h - hgt) / 2,
                             bx + max(1.0, step - 1.6), area_y + (area_h + hgt) / 2), fill=col)
            px = area_x + int(area_w * ratio)
            d.line((px, area_y - 3, px, area_y + area_h + 3), fill=(235, 240, 246), width=2)
        else:
            d.text((x0, 578), "待语句定稿后合成", font=self.f_small, fill=(90, 100, 112))
            d.line((x0, 606, x1, 606), fill=(40, 45, 52), width=1)

        d.text((x0, 646), st.get("stats", ""), font=self.f_small, fill=MUTED)
        d.text((x1, 646), f"{st.get('idx', 0)}/{st.get('total', 0)} 帧", font=self.f_small,
               fill=DIM, anchor="ra")
        d.text((x0, 670), self.foot, font=self.f_small, fill=(96, 105, 116))
        return np.array(img)

    # ---------------------------------------------------------- 朗读段分块
    # 识别结束后面板上半部分的三块（候选/概率）已经没有信息量，
    # 换成「本段处理耗时」，让观众看到这条链每一环的实际代价。
    def _panel_stats(self, d, st: dict) -> None:
        x0 = self.X0
        d.text((x0, 194), "本段处理", font=self.f_label, fill=DIM)
        n = st.get("n_hyp", 0)
        mc = st.get("mean_conf", 0.0)
        rows = [
            ("识别", f"{n} 词 · 置信度均值 {mc * 100:.0f}% · {st.get('t_asr', 0):.2f}s"),
            ("翻译", f"{st.get('t_g2t', 0) * 1000:.0f} ms · 18.24M · beam 4"),
            ("合成", f"{st.get('t_tts', 0):.2f} s · {st.get('sr', 22050)} Hz · CPU"),
        ]
        for i, (label, value) in enumerate(rows):
            y = 220 + i * 32
            d.text((x0, y), label, font=self.f_small, fill=MUTED)
            d.text((x0 + 44, y - 1), value, font=self.f_small, fill=TEXT)

    def _panel_gloss(self, d, st: dict) -> None:
        x0, x1 = self.X0, self.X1
        d.text((x0, 330), "已确认 gloss", font=self.f_label, fill=DIM)
        cx, cy = x0, 352
        for e in st.get("events", [])[-8:]:
            txt = e["gloss"]
            bw = int(d.textlength(txt, font=self.f_chip)) + 24
            if cx + bw > x1:
                cx, cy = x0, cy + 38
            strong = e.get("conf", 1.0) >= 0.6
            d.rounded_rectangle((cx, cy, cx + bw, cy + 30), 8,
                                fill=(30, 46, 40) if strong else (32, 36, 42),
                                outline=(52, 96, 80) if strong else (58, 64, 72), width=1)
            d.text((cx + 12, cy + 4), txt, font=self.f_chip, fill=ACCENT if strong else TEXT)
            cx += bw + 6

    def _panel_sentence(self, d, st: dict) -> None:
        x0, x1 = self.X0, self.X1
        d.text((x0, 452), "Gloss2Text · 语句重组", font=self.f_label, fill=DIM)
        d.text((x1, 452), "18.24M · beam 4", font=self.f_small, fill=DIM, anchor="ra")
        if st.get("sent"):
            d.text((x0, 476), st["sent"], font=self.f_sent, fill=SENT_COL)
            if st.get("ref_text"):
                d.text((x0, 508), "参考：" + st["ref_text"], font=self.f_small, fill=DIM)

    def _panel_wave(self, d, st: dict) -> None:
        x0, x1 = self.X0, self.X1
        d.text((x0, 546), "Piper TTS · zh_CN-huayan", font=self.f_label, fill=DIM)
        env = st.get("env")
        dur = float(st.get("audio_dur", 0) or 0)
        played = float(st.get("audio_t", 0) or 0)
        if env is None or dur <= 0:
            return
        d.text((x1, 546), f"{played:4.2f} / {dur:.2f}s", font=self.f_small,
               fill=MUTED if played < dur else ACCENT, anchor="ra")
        n = len(env)
        area_x, area_y, area_w, area_h = x0, 570, x1 - x0, 58
        step = area_w / n
        ratio = min(1.0, played / dur) if dur else 0.0
        cut = int(n * ratio)
        for i, v in enumerate(env):
            hgt = max(2, int(v * area_h))
            bx = area_x + i * step
            col = WAVE_DONE if i < cut else WAVE_TODO
            d.rectangle((bx, area_y + (area_h - hgt) / 2,
                         bx + max(1.0, step - 1.6), area_y + (area_h + hgt) / 2), fill=col)
        px = area_x + int(area_w * ratio)
        d.line((px, area_y - 3, px, area_y + area_h + 3), fill=(235, 240, 246), width=2)

    def _panel_foot(self, d, st: dict) -> None:
        x0, x1 = self.X0, self.X1
        d.text((x0, 646), st.get("stats", ""), font=self.f_small, fill=MUTED)
        d.text((x1, 646), f"{st.get('idx', 0)}/{st.get('total', 0)} 帧", font=self.f_small,
               fill=DIM, anchor="ra")
        d.text((x0, 670), self.foot, font=self.f_small, fill=(96, 105, 116))


# ------------------------------------------------------------------ 静态页
def slate_intro(n: int, facts: dict) -> np.ndarray:
    img, d = _blank()
    d.text((80, 120), "SignFlow", font=F_TITLE, fill=TEXT)
    d.text((82, 218), "连续手语识别 · 语句重组 · 语音合成", font=F_SUB, fill=MUTED)
    _hairline(d, 276)

    cols = [
        ("识别 SLR", f"{facts['vocab']} 词", f"dev WER {facts['wer'] * 100:.1f}% · {facts['params']:.2f}M"),
        ("重组 G2T", "18.24M", f"BLEU-4 {facts['bleu']:.2f} · {facts.get('bleu_note', '')}"),
        ("合成 TTS", "22.05 kHz", "Piper 中文女声 · CPU"),
    ]
    for i, (label, value, note) in enumerate(cols):
        x = 80 + i * 280
        d.text((x, 310), label, font=F_LABEL, fill=DIM)
        d.text((x, 332), value, font=F_NUM, fill=ACCENT)
        d.text((x, 394), note, font=F_SMALL, fill=MUTED)
        if i:
            d.line((x - 30, 306, x - 30, 410), fill=BORDER, width=1)

    y = 470
    d.text((80, y), "这一条演示走完整链路，不是三段各自截图：", font=F_BODY, fill=TEXT)
    steps = [("骨架", ACCENT), ("→", DIM), ("gloss 序列", (214, 200, 150)), ("→", DIM),
             ("中文句子", SENT_COL), ("→", DIM), ("语音", (150, 205, 255))]
    x = 80
    for txt, col in steps:
        d.text((x, y + 40), txt, font=F_BODY, fill=col)
        x += int(d.textlength(txt, font=F_BODY)) + 18
    d.text((80, y + 96), f"接下来 {n} 段：每段先看识别过程，定稿后再看翻译和朗读", font=F_SMALL, fill=MUTED)
    d.text((80, 668), "CSL-Daily（中国科学技术大学）· 学术研究用途", font=F_SMALL, fill=DIM)
    return np.array(img)


def slate_chapter(k: int, n: int, rec: dict, frames: int) -> np.ndarray:
    img, d = _blank()
    d.text((80, 130), f"{k:02d}", font=F_HUGE, fill=ACCENT)
    d.text((80 + int(d.textlength(f"{k:02d}", font=F_HUGE)) + 14, 220), f"/ {n:02d}",
           font=F_CHAPTER, fill=DIM)
    d.text((80, 282), rec["id"], font=F_CHAPTER, fill=TEXT)
    d.text((80, 324), f"说话人 {rec['id'].split('_')[1]}  ·  片段 {rec['id'].split('_')[2]}",
           font=F_SMALL, fill=MUTED)
    _hairline(d, 368)

    d.text((80, 388), "参考 gloss", font=F_LABEL, fill=DIM)
    gloss = rec["gloss"]
    x, y = 80, 414
    for g in gloss:
        bw = int(d.textlength(g, font=F_BODY)) + 26
        if x + bw > W - 80:
            x, y = 80, y + 42
        d.rounded_rectangle((x, y, x + bw, y + 34), 8, fill=(28, 33, 30),
                            outline=(48, 74, 62), width=1)
        d.text((x + 13, y + 5), g, font=F_BODY, fill=(214, 200, 150))
        x += bw + 7

    d.text((80, y + 58), "参考译文", font=F_LABEL, fill=DIM)
    d.text((80, y + 80), rec["text"], font=F_BODY, fill=TEXT)
    _hairline(d, y + 122)
    for i, (label, value) in enumerate([
        ("词数", f"{len(gloss)} 个 gloss"),
        ("时长", f"{frames / FPS_SRC:.1f} 秒"),
        ("流程", "识别 → 重组 → 朗读"),
    ]):
        cx = 80 + i * 250
        d.text((cx, y + 142), label, font=F_LABEL, fill=DIM)
        d.text((cx, y + 166), value, font=F_BODY, fill=TEXT)

    d.text((80, 668), "下一段：原视频 + 骨架 + 逐帧识别，定稿后自动朗读", font=F_SMALL, fill=DIM)
    return np.array(img)


def slate_outro(rows: list[dict], facts: dict, audio_total: float) -> np.ndarray:
    img, d = _blank()
    errs = sum(r["err"] for r in rows)
    refs = sum(r["n_ref"] for r in rows)
    perfect = sum(1 for r in rows if r["err"] == 0)
    d.text((80, 74), "汇总", font=F_CHAPTER, fill=TEXT)
    d.text((80 + int(d.textlength("汇总", font=F_CHAPTER)) + 16, 82),
           f"{len(rows)} 段完整链路 · 识别准不准、句子顺不顺、声音有没有", font=F_SMALL, fill=MUTED)
    _hairline(d, 130)

    y = 158
    for i, r in enumerate(rows, 1):
        ok = r["err"] == 0
        d.text((80, y + 2), f"{i:02d}", font=F_SMALL, fill=DIM)
        d.text((116, y - 2), f"{r['n_ref'] - r['err']}/{r['n_ref']}", font=F_BODY,
               fill=ACCENT if ok else WARN)
        d.text((188, y - 2), r["sent"], font=F_BODY, fill=SENT_COL)
        sim = 1 - r["char_rate"]
        sim_txt = f"句子相近 {sim * 100:.0f}%"
        sub = ("识别 " + ("全对" if ok else " ".join(r["hyp"]))) + \
              f"   ·   {sim_txt}   ·   音频 {r['audio_dur']:.1f}s"
        d.text((188, y + 24), sub, font=F_SMALL, fill=MUTED)
        y += 60

    _hairline(d, y + 6)
    d.text((80, y + 30), f"词级错误 {errs} / 参考 {refs} 词  →  {100 * (1 - errs / max(refs, 1)):.1f}% 词正确"
                         f"    整句 gloss 全对 {perfect} / {len(rows)}", font=F_BODY, fill=TEXT)
    avg_sim = sum(1 - r["char_rate"] for r in rows) / max(len(rows), 1)
    d.text((80, y + 62), f"句子与参考平均相近 {avg_sim * 100:.0f}%    合成语音总时长 "
                         f"{audio_total:.1f} 秒（Piper zh_CN-huayan，22050 Hz）",
           font=F_SMALL, fill=MUTED)
    d.text((80, y + 92), f"这 {len(rows)} 段是按「识别错误数 + 句子与参考的字符距离」从候选池里挑的，"
                         f"不代表全集平均；全集 dev WER {facts['wer'] * 100:.1f}%、BLEU-4 {facts['bleu']:.2f}",
           font=F_SMALL, fill=DIM)
    d.text((80, 668), "句子由 gloss 串直接生成，未使用参考译文的任何信息；音频为该句子的真实合成结果",
           font=F_SMALL, fill=DIM)
    return np.array(img)


# ------------------------------------------------------------------ 主流程
def synth_wav(voice, text: str, sr: int) -> np.ndarray:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        voice.synthesize_wav(text, w)
    raw = buf.getvalue()
    with wave.open(io.BytesIO(raw)) as r:
        assert r.getframerate() == sr, f"采样率不一致 {r.getframerate()} != {sr}"
        return np.frombuffer(r.readframes(r.getnframes()), dtype=np.int16).copy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="", help="逗号分隔；留空用内置清单")
    ap.add_argument("--weights", default="")
    ap.add_argument("--plan", default="plan_full.json")
    ap.add_argument("--pose", default=str(D.CSL / "pose_full"))
    ap.add_argument("--videos", default=str(D.CSL / "videos"))
    ap.add_argument("--g2t-root", default="")
    ap.add_argument("--g2t-ckpt", default="")
    ap.add_argument("--piper-model", default="")
    ap.add_argument("--out", default=str(SUITE / "demo" / "chain_showcase.mp4"))
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--stride", type=int, default=2)
    args = ap.parse_args()

    g2t_root = Path(args.g2t_root) if args.g2t_root else G2T
    sys.path.insert(0, str(g2t_root))
    from g2t.stream import make_translator
    from g2t.tts import prepare_text

    args.weights = D.resolve_weights(args.weights, ("csl_full.pt", "csl_kw.pt"))
    plan = json.loads((CSL / args.plan).read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in plan["train"] + plan["dev"] + plan.get("test", [])}
    clips = [c.strip() for c in args.clips.split(",") if c.strip()] or DEFAULT_CLIPS

    model, bank, meta = load_ctc(args.weights)
    FPS_OUT = float(meta.get("fps", FPS_SRC))
    params = sum(p.numel() for p in model.parameters()) / 1e6
    translate, g2t_ck = make_translator(args.g2t_ckpt or str(g2t_root / "model" / "best.pt"),
                                        device="cpu")
    gm = g2t_ck.get("meta", {})
    bleu, bleu_note = float(gm.get("dev_bleu4", 0)), "greedy"
    try:  # 面板写的是 beam 4，片头就用同一口径的正式评测，别混两个数
        m = json.loads((g2t_root / "eval" / "eval_dev.json").read_text(encoding="utf-8"))["metrics"]
        bleu, bleu_note = float(m["BLEU-4"]), f"beam {m['beam']}"
    except Exception:
        pass
    facts = {"vocab": len(bank.vocab), "wer": float(meta.get("wer", 0)),
             "epoch": meta.get("epoch", 0), "params": params,
             "bleu": bleu, "bleu_note": bleu_note}
    print(f"SLR: 词表 {facts['vocab']} · WER {facts['wer'] * 100:.1f}% · {params:.2f}M")
    print(f"G2T: ep{gm.get('epoch')} · dev BLEU-4 {facts['bleu']:.2f}")

    model_path = args.piper_model or str(TTS / "models" / "zh_CN-huayan-medium.onnx")
    from piper import PiperVoice

    voice = PiperVoice.load(model_path)
    SR = voice.config.sample_rate
    print(f"TTS: {Path(model_path).name} · {SR} Hz")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    silent = out.with_name(out.stem + "_silent.mp4")
    sink = VideoSink(silent, W, H, FPS_VIDEO)
    print(f"[编码] {sink.mode} → {silent.name}")

    frames_total = [0]
    audio_track = np.zeros(SR * 2, dtype=np.float32)   # 先留 2 秒底噪位置，末尾再裁

    def emit(rgb: np.ndarray) -> None:
        sink.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        frames_total[0] += 1

    def crossfade(a, b, n):
        for i in range(1, n + 1):
            emit((a * (1 - i / n) + b * (i / n)).astype(np.uint8))

    def place_audio(samples: np.ndarray, at_frame: int) -> None:
        nonlocal audio_track
        start = int(at_frame / FPS_VIDEO * SR)
        end = start + samples.size
        if end > audio_track.size:
            audio_track = np.pad(audio_track, (0, end - audio_track.size + SR))
        audio_track[start:end] += samples.astype(np.float32) / 32768.0

    n_total = len(clips)
    black = np.zeros((H, W, 3), np.uint8)
    intro = slate_intro(n_total, facts)
    crossfade(black, intro, 16)
    for _ in range(46):
        emit(intro)

    canvas = ChainCanvas()
    canvas.foot = (f"{facts['vocab']} 词表 · {FPS_OUT:.0f}fps · 滑动窗 120 帧 + 2s 前瞻 · "
                   f"句子与音频均为真实输出")
    rows: list[dict] = []
    prev = intro

    for k, cid in enumerate(clips, 1):
        rec = by_id[cid]
        kps, frames = D.load_clip(cid, Path(args.pose), Path(args.videos), args.stride)
        n_full = min(len(frames), len(kps))
        n = min(n_full, valid_len(kps[:n_full])) or n_full
        kps, frames = kps[:n], frames[:n]
        if n < n_full:
            print(f"     截掉尾部 {n_full - n} 帧无骨架数据（{n_full} → {n}）")
        t_asr0 = time.perf_counter()
        probs = D.streaming_probs(model, D.torch_tensor(normalize_sequence(kps)))
        t_asr = time.perf_counter() - t_asr0

        ev_all = [e for e in ctc_greedy_decode(probs, bank, FPS_OUT) if not e["is_other"]]
        hyp = [e["gloss"] for e in ev_all]
        ref = rec["gloss"]
        known = [g for g in ref if g in bank.index]
        err = edit_distance(known, hyp)

        items = [{"gloss": e["gloss"], "conf": float(e["conf"]),
                  "dur": max(0.05, e["end"] - e["start"])} for e in ev_all]
        t0 = time.perf_counter()
        sent = translate(items, args.beam) if items else ""
        t_g2t = time.perf_counter() - t0
        text = prepare_text(sent)
        t0 = time.perf_counter()
        pcm = synth_wav(voice, text, SR) if text else np.zeros(0, dtype=np.int16)
        t_tts = time.perf_counter() - t0
        dur = pcm.size / SR
        env = wave_envelope(pcm)

        cr = char_dist(sent, rec["text"]) / max(len(rec["text"]), 1)
        rows.append({"id": cid, "ref": ref, "hyp": hyp, "n_ref": len(known), "err": err,
                     "sent": sent, "ref_text": rec["text"], "audio_dur": dur,
                     "char_rate": cr})
        print(f"  {k}/{n_total} {cid}  {n} 帧  err={err}/{len(known)}  音频 {dur:.2f}s")
        print(f"      gloss: {' '.join(hyp)}")
        print(f"      句子 : {sent}")

        canvas.foot = (f"第 {k}/{n_total} 段 · {facts['vocab']} 词表 · {FPS_OUT:.0f}fps · "
                       f"句子与音频均为真实模型输出")
        chapter = slate_chapter(k, n_total, rec, n)
        crossfade(prev, black, 9)      # 先落黑再起卡：直切会留下上一段的半透明残影
        crossfade(black, chapter, 9)
        for _ in range(20):
            emit(chapter)

        # ---------------- 阶段一：识别 ----------------
        tail_frames = 12          # 末尾这些帧里句子逐字浮出
        first = None
        for i in range(n):
            fig = overlay_skeleton(frames[i], kps[i])
            prefix = probs[: i + 1]
            events = [e for e in ctc_greedy_decode(prefix, bank, FPS_OUT) if not e["is_other"]]
            topk = topk_words(prefix[-1], bank, k=3) if i >= 6 else []
            cand = topk[0][0] if topk and topk[0][1] > 0.22 else ""
            stable = max(2, int(round(FPS_OUT / FPS_SRC * 3)))
            shown = (events[:-1]
                     if (events and prefix.shape[0] - int(events[-1]["end"] * FPS_OUT) < stable)
                     else events)
            left = n - 1 - i
            sent_shown, sent_done = "", False
            if left < tail_frames and sent:
                frac = (tail_frames - left) / tail_frames
                sent_shown = sent[: max(1, int(len(sent) * frac))]
                sent_done = left == 0
            st = {
                "candidate": cand, "conf": topk[0][1] if topk else 0.0, "topk": topk,
                "blank": float(prefix[-1][BLANK]), "events": shown,
                "sent": sent, "sent_shown": sent_shown, "sent_done": sent_done,
                "ref_text": rec["text"], "phase": "asr", "dim": False,
                "env": None, "audio_dur": dur, "audio_t": 0.0,
                "stats": (f"t={i / FPS_SRC:5.2f}s · 已识别 {len(shown)} 词 · "
                          f"空白 {float(prefix[-1][BLANK]) * 100:.0f}%"),
                "idx": i + 1, "total": n,
            }
            rgb = canvas.frame(fig, i / FPS_SRC, st)
            if first is None:
                crossfade(chapter, black, 7)   # 卡片直接淡到视频会留文字重影
                crossfade(black, rgb, 7)
                first = rgb
            emit(rgb)
        prev = rgb

        # ---------------- 阶段二：朗读 ----------------
        hold = max(8, int(round(dur * FPS_VIDEO)))
        audio_start = frames_total[0]
        last_fig = overlay_skeleton(frames[-1], kps[-1])
        last_topk = topk_words(probs[-1], bank, k=3)
        for j in range(hold):
            t_audio = min(dur, (j + 1) / FPS_VIDEO)
            st = {
                "candidate": "", "conf": 0.0, "topk": last_topk,
                "blank": float(probs[-1][BLANK]),
                "events": ev_all,
                "sent": sent, "sent_shown": sent, "sent_done": True,
                "ref_text": rec["text"], "phase": "tts", "dim": True,
                "env": env, "audio_dur": dur, "audio_t": t_audio,
                "stats": (f"识别 {len(hyp)} 词 · 句子 {len(sent)} 字 · "
                          f"音频 {dur:.2f}s"),
                "idx": j + 1, "total": hold,
                "n_hyp": len(hyp),
                "mean_conf": (sum(e["conf"] for e in ev_all) / len(ev_all)) if ev_all else 0.0,
                "t_asr": t_asr, "t_g2t": t_g2t, "t_tts": t_tts, "sr": SR,
            }
            rgb = canvas.frame(last_fig, (n - 1) / FPS_SRC, st)
            emit(rgb)
        prev = rgb
        place_audio(pcm, audio_start)
        print(f"      音频落在第 {audio_start} 帧（{audio_start / FPS_VIDEO:.2f}s）")

    outro = slate_outro(rows, facts, sum(r["audio_dur"] for r in rows))
    crossfade(prev, outro, 14)
    for _ in range(84):
        emit(outro)
    crossfade(outro, black, 14)
    sink.close()

    # ---------------- 合轨 ----------------
    total_sec = frames_total[0] / FPS_VIDEO
    need = int(total_sec * SR) + SR // 2
    if audio_track.size < need:
        audio_track = np.pad(audio_track, (0, need - audio_track.size))
    audio_track = audio_track[:need]
    peak = float(np.abs(audio_track).max())
    if peak > 0:
        audio_track = audio_track / max(1.0, peak / 0.92)      # 只在过载时压，不整体增益
    wav_path = out.with_name(out.stem + "_audio.wav")
    with wave.open(str(wav_path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(audio_track, -1, 1) * 32767).astype(np.int16).tobytes())

    import imageio_ffmpeg

    exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [exe, "-y", "-loglevel", "error", "-i", str(silent), "-i", str(wav_path),
           "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest",
           "-movflags", "+faststart", str(out)]
    subprocess.run(cmd, check=True)
    silent.unlink(missing_ok=True)

    errs = sum(r["err"] for r in rows)
    refs = sum(r["n_ref"] for r in rows)
    print(f"\n[汇总] {frames_total[0]} 帧 / {total_sec:.1f}s · "
          f"词级错误 {errs}/{refs} → {100 * (1 - errs / max(refs, 1)):.1f}% 词正确 · "
          f"音频 {sum(r['audio_dur'] for r in rows):.1f}s")
    print("[视频]", out)
    out.with_suffix(".json").write_text(json.dumps(
        {"frames": frames_total[0], "seconds": total_sec, "fps": FPS_VIDEO,
         "facts": facts, "segments": rows, "audio": str(wav_path)}, ensure_ascii=False, indent=1),
        encoding="utf-8")


DEFAULT_CLIPS = [
    "S000708_P0008_T00",   # 我们 公交车 去 学校 → 我们坐公交车回学校。      识别全对
    "S006995_P0000_T00",   # 我 自己 愿意 参加 组 → 我自愿参加组织。        识别全对
    "S000468_P0004_T00",   # 这 裤子 怎么样      → 这条裤子的怎么样？      多一个"的"
    "S000201_P0008_T00",   # 我 每天 早 6 起床   → 我每天早点起床。        "六点"丢了
    "S001509_P0008_T00",   # 今天 阴 大概 会 下雨 → 今天是阴天大，会下雨。    句式散
]

if __name__ == "__main__":
    main()
