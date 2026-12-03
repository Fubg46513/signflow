"""真实手语素材的识别演示：骨架提取 -> 活动分段 -> 码本量化（单元序列）。

和 tools/make_demo.py 的区别：
    make_demo 用合成虚拟人，因为本机没摄像头；
    这个脚本用**真实发布会/新闻素材**：关键点全部由 MediaPipe 在真实画面上提取，
    没有注入任何真值。能看到什么，就是 MediaPipe 实际给出了什么。

    电视新闻是剪过的：切特写时手会出画（人类不打手语时也在说话）。
    所以这里用 --runs 指定"双手在画面"的连续镜头，拼成一段演示剪辑，
    时间轴上会标出剪辑点。每个片段独立量化，避免滑窗跨越切点。

    gloss 词表映射不在本脚本范围内——真实素材没有 gloss 标注。
    这里输出的是无监督聚类得到的"单元序列"（visual units），
    要变成中文词必须用带标注的数据训练分类头。

用法：
    python tools/real_demo.py --runs 0:10.5,27:36,59.5:70.5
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

from make_demo import Canvas, VideoSink, _overlay_skeleton  # noqa: E402

from signflow.segments import quantize_units  # noqa: E402

UNIT_COLORS = [
    (76, 194, 255),
    (139, 212, 80),
    (255, 194, 75),
    (255, 122, 156),
    (168, 139, 255),
    (75, 224, 192),
]


def _unit_color(u: int):
    return UNIT_COLORS[u % len(UNIT_COLORS)]


class RealCanvas(Canvas):
    def __init__(self, source_line: str, notes: list[str], k: int, duration: float,
                 cut_marks: list[float]):
        super().__init__()
        self.source_line = source_line
        self.notes = notes
        self.k = k
        self.duration = duration
        self.cut_marks = cut_marks

    def frame(self, img_bgr: np.ndarray, t: float, st: dict) -> np.ndarray:
        import cv2
        from PIL import Image, ImageDraw

        cv = Image.new("RGB", (self.w, self.h), self.BG)
        d = ImageDraw.Draw(cv)

        # ---------------- 左：真实画面
        px, py, pw, ph = 24, 24, 736, 414
        d.rounded_rectangle((px, py, px + pw, py + ph), 14, fill=self.PANEL2,
                            outline=self.BORDER, width=1)
        cam = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)).resize(
            (pw - 8, ph - 8), Image.LANCZOS)
        cv.paste(cam, (px + 4, py + 4))
        d.rounded_rectangle((px, py, px + pw, py + ph), 14, outline=self.BORDER, width=1)

        d.ellipse((px + 16, py + 16, px + 25, py + 25), fill=(240, 188, 68))
        d.text((px + 31, py + 14), "真实素材", font=self.f_label, fill=(240, 200, 110))
        d.text((px + 94, py + 14), self.source_line, font=self.f_label, fill=self.MUTED)
        d.text((px + pw - 18, py + 14), f"{int(t // 60):02d}:{t % 60:06.3f}",
               font=self.f_label, fill=self.TEXT, anchor="ra")

        # ---------------- 活动曲线
        ay, ah = py + ph + 20, 50
        d.text((px, ay - 2), "手部运动能量（肩宽/秒）", font=self.f_label, fill=self.MUTED)
        d.text((px + pw, ay - 2), f"阈值 {st['thr']:.1f}", font=self.f_label,
               fill=self.MUTED, anchor="ra")
        d.rounded_rectangle((px, ay + 15, px + pw, ay + 15 + ah), 8, fill=self.PANEL2,
                            outline=self.BORDER, width=1)
        act = st["activity"]
        n = len(act)
        top = float(np.percentile(act, 97)) or 1.0
        pts = [(px + 4 + (pw - 8) * i / max(1, n - 1),
                ay + 15 + ah - 4 - (ah - 8) * min(1.0, float(act[i]) / top)) for i in range(n)]
        if pts:
            d.line(pts, fill=(86, 152, 200), width=1)
        thr_y = ay + 15 + ah - 4 - (ah - 8) * min(1.0, st["thr"] / top)
        for x in range(px + 6, px + pw - 6, 10):
            d.line((x, thr_y, x + 5, thr_y), fill=(120, 96, 70), width=1)
        cx = px + 4 + (pw - 8) * min(1.0, t / max(1e-6, self.duration))
        d.line((cx, ay + 17, cx, ay + 13 + ah), fill=self.ACCENT, width=2)

        # ---------------- 单元时间轴
        ty = ay + 15 + ah + 28
        d.text((px, ty - 19), "单元序列（无监督码本量化）", font=self.f_label, fill=self.MUTED)
        bar_h = 26
        d.rounded_rectangle((px, ty, px + pw, ty + bar_h), 6, fill=(28, 34, 42))
        for e in st["events"]:
            x0 = px + pw * e["start"] / max(1e-6, self.duration)
            x1 = px + pw * e["end"] / max(1e-6, self.duration)
            d.rounded_rectangle((x0, ty + 2, max(x0 + 2, x1 - 1), ty + bar_h - 2), 3,
                                fill=_unit_color(e["unit"]))
        for c in self.cut_marks:            # 剪辑点
            xx = px + pw * c / max(1e-6, self.duration)
            d.line((xx, ty - 4, xx, ty + bar_h + 4), fill=(235, 120, 90), width=2)
        d.line((cx, ty - 2, cx, ty + bar_h + 2), fill=(255, 255, 255), width=2)

        ly = ty + bar_h + 12
        lx = px
        for u in range(self.k):
            cnt = st["usage"].get(u, 0)
            d.rounded_rectangle((lx, ly + 3, lx + 10, ly + 13), 3, fill=_unit_color(u))
            label = f"单元{u} ×{cnt}"
            d.text((lx + 15, ly), label, font=self.f_label, fill=self.MUTED)
            lx += 22 + int(self.f_label.getlength(label)) + 12
        d.text((px + pw, ly), "红竖线 = 剪辑点", font=self.f_label, fill=(235, 120, 90), anchor="ra")

        # ---------------- 右栏
        x0 = 784
        x1 = self.w - 24
        d.text((x0, 26), "SignFlow", font=self.f_title, fill=self.TEXT)
        tw = self.f_title.getlength("SignFlow")
        d.text((x0 + tw + 14, 40), "真实素材 · 骨架 → 单元序列", font=self.f_sub, fill=self.MUTED)
        d.text((x1, 62), "MediaPipe 真实提取 · 无真值注入", font=self.f_small, fill=self.OK, anchor="ra")
        d.line((x0, 86, x1, 86), fill=self.BORDER, width=1)

        cur = st.get("current")
        d.text((x0, 96), "当前单元", font=self.f_label, fill=self.MUTED)
        if cur is not None:
            c = _unit_color(cur)
            d.text((x0, 114), f"单元 {cur}", font=self.f_big, fill=c)
            d.text((x1, 130), f"已持续 {st.get('current_dur', 0):.1f}s", font=self.f_body,
                   fill=c, anchor="ra")
            d.text((x0, 174), f"码本距离 {st.get('current_dist', 0):.3f}   ·   "
                              f"双手检出 {st['hand_rate']*100:.0f}%",
                   font=self.f_small, fill=self.MUTED)
        else:
            d.text((x0, 130), "静默 / 未在打手语", font=self.f_mid, fill=(90, 99, 110))

        y = 212
        d.line((x0, y - 12, x1, y - 12), fill=self.BORDER, width=1)
        d.text((x0, y), "单元序列", font=self.f_label, fill=self.MUTED)
        d.text((x1, y), f"{len(st['events'])} 个单元", font=self.f_label,
               fill=self.MUTED, anchor="ra")
        y += 26
        shown = [e for e in st["events"] if e["start"] <= t][-5:]
        if not shown:
            d.text((x0, y + 4), "等待…", font=self.f_body, fill=(90, 99, 110))
        for i, e in enumerate(shown):
            newest = i == len(shown) - 1
            if newest:
                d.rounded_rectangle((x0 - 8, y - 4, x1, y + 33), 8, fill=(26, 40, 52))
            d.text((x0 + 2, y + 3), f"{e['start']:5.2f}s", font=self.f_small, fill=self.MUTED)
            c = _unit_color(e["unit"])
            d.rounded_rectangle((x0 + 74, y + 2, x0 + 86, y + 14), 3, fill=c)
            d.text((x0 + 94, y), f"单元 {e['unit']}", font=self.f_mid,
                   fill=c if newest else self.TEXT)
            d.text((x1 - 4, y + 4), f"{e['end'] - e['start']:.1f}s", font=self.f_small,
                   fill=self.MUTED, anchor="ra")
            y += 37

        ny = 462
        d.rounded_rectangle((x0, ny, x1, ny + 146), 10, fill=self.PANEL,
                            outline=self.BORDER, width=1)
        d.text((x0 + 14, ny + 10), "这份结果怎么读", font=self.f_label, fill=(240, 200, 110))
        yy = ny + 36
        for line in self.notes:
            for sub in self._wrap(line, self.f_small, x1 - x0 - 30, 2):
                d.text((x0 + 14, yy), sub, font=self.f_small, fill=self.MUTED)
                yy += 20

        fy = ny + 164
        d.line((x0, fy - 6, x1, fy - 6), fill=self.BORDER, width=1)
        d.text((x0, fy), st["stats"], font=self.f_small, fill=self.MUTED)
        d.text((x1, fy), f"{st['idx']}/{st['total']} 帧", font=self.f_small,
               fill=(96, 105, 116), anchor="ra")
        return np.array(cv)


def _parse_runs(spec: str) -> list[tuple[float, float]]:
    runs = []
    for part in spec.split(","):
        a, b = part.split(":")
        runs.append((float(a), float(b)))
    return runs


def render(video: Path, pose_npz: Path, runs: list[tuple[float, float]],
           out_path: Path, k: int = 6) -> dict:
    import cv2

    data = np.load(pose_npz)
    kps, fps = data["kps"], float(data["fps"])

    # 逐片段量化：滑窗绝不跨越剪辑点
    t0 = time.time()
    acts, all_events, usage, offsets, thr_all, dists = [], [], {}, [], [], []
    total_dur = 0.0
    n_windows = 0
    for ri, (ts, te) in enumerate(runs):
        a, b = int(ts * fps), min(len(kps), int(te * fps))
        q = quantize_units(kps[a:b], fps, k=k)
        dur = (b - a) / fps
        acts.append(q["activity"])
        thr_all.append(q["thr"])
        n_windows += q["n_windows"]
        dists.append(q["mean_dist"])
        for u, c in q["usage"].items():
            usage[u] = usage.get(u, 0) + c
        for e in q["events"]:
            all_events.append({**e, "start": round(e["start"] + total_dur, 3),
                               "end": round(e["end"] + total_dur, 3), "run": ri})
        offsets.append(total_dur)
        total_dur += dur
    activity = np.concatenate(acts)
    thr = float(np.mean(thr_all)) if thr_all else 0.0
    cut_marks = offsets[1:]
    print(f"[量化] {len(runs)} 个片段 → {n_windows} 窗口 → {len(all_events)} 个单元事件"
          f"（{time.time()-t0:.1f}s）")
    for e in all_events:
        print(f"    {e['start']:5.2f}-{e['end']:5.2f}s  单元{e['unit']}  (片段{e['run']+1})")

    # 真实检出率
    hand_runs, pose_runs = [], []
    for ts, te in runs:
        a, b = int(ts * fps), min(len(kps), int(te * fps))
        seg = kps[a:b]
        hand_runs.append(float((((seg[:, 25:46, 3] > 0.3).mean(1)) +
                                ((seg[:, 46:67, 3] > 0.3).mean(1))).mean() / 2))
        pose_runs.append(float((seg[:, :25, 3] > 0.3).mean()))
    hand_rate = float(np.mean(hand_runs))
    pose_rate = float(np.mean(pose_runs))

    stats = (f"骨架 {pose_rate*100:.0f}% · 双手 {hand_rate*100:.0f}% · "
             f"{n_windows} 窗口 → {k} 码本")
    notes = [
        "单元编号来自无监督聚类，不是中文词。",
        "映射成 gloss 需用带标注的真实手语数据训练。",
        "骨架为 MediaPipe 实际输出，未注入真值。",
        "合成数据训的 4 词分类头在此全部误判 → 已停用。",
    ]
    canvas = RealCanvas(
        source_line="北京市疫情防控发布会 · 手语翻译（公开素材）",
        notes=notes, k=k, duration=total_dur, cut_marks=cut_marks,
    )
    writer = VideoSink(out_path, canvas.w, canvas.h, 25)
    print(f"[编码] {writer.mode}")

    cap = cv2.VideoCapture(str(video))
    total = 0
    for ri, (ts, te) in enumerate(runs):
        a, b = int(ts * fps), min(len(kps), int(te * fps))
        cap.set(cv2.CAP_PROP_POS_FRAMES, a)
        for i in range(b - a):
            ok, frame = cap.read()
            if not ok:
                break
            fig = _overlay_skeleton(frame, kps[a + i])
            gt = offsets[ri] + i / fps
            cur_ev = None
            for e in all_events:
                if e["start"] <= gt < e["end"]:
                    cur_ev = e
                    break
            if cur_ev is None:      # 片段之间/事件间隙：沿用最近一个单元
                prev = [e for e in all_events if e["end"] <= gt]
                cur_ev = prev[-1] if prev else None
            st = {
                "activity": activity,
                "thr": thr,
                "events": all_events,
                "usage": usage,
                "current": cur_ev["unit"] if cur_ev else None,
                "current_dur": (cur_ev["end"] - cur_ev["start"]) if cur_ev else 0.0,
                "current_dist": (cur_ev["dist"] if cur_ev else 0.0),
                "hand_rate": hand_runs[ri],
                "stats": stats,
                "idx": total + 1,
                "total": int(round(total_dur * 25)),
            }
            bgr = cv2.cvtColor(canvas.frame(fig, gt, st), cv2.COLOR_RGB2BGR)
            writer.write(bgr)
            total += 1
    cap.release()
    writer.close()

    return {
        "video": str(out_path),
        "source": str(video),
        "runs": runs,
        "duration_sec": round(total_dur, 2),
        "frames": total,
        "k": k,
        "codebook": {"windows": n_windows, "mean_dist": round(float(np.mean(dists)), 4),
                     "thr": round(thr, 3), "usage": usage},
        "detection": {"pose_rate": round(pose_rate, 3), "hand_rate": round(hand_rate, 3)},
        "units": all_events,
        "note": "单元是无监督聚类编号，非中文词；gloss 映射需真实标注数据",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=str(ROOT / "data" / "real" / "src_Ltld_DYRHW8.mp4"))
    ap.add_argument("--pose", default="")
    ap.add_argument("--runs", default="7.9:10.4,27.4:36.2,60.6:70.4")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--out", default=str(ROOT / "demo" / "real_cctv_demo.mp4"))
    args = ap.parse_args()

    video = Path(args.video)
    pose = Path(args.pose) if args.pose else video.with_suffix(".pose.npz")
    if not pose.exists():
        raise SystemExit(f"缺少关键点缓存 {pose}，先跑 python tools/real_extract.py {video}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    payload = render(video, pose, _parse_runs(args.runs), out, k=args.k)
    out.with_suffix(".json").write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
    size_mb = out.stat().st_size / 1e6
    print(f"\n[完成] {out}  {payload['duration_sec']}s  {payload['frames']} 帧  {size_mb:.2f}MB")
    print(f"[完成] 双手检出 {payload['detection']['hand_rate']*100:.0f}%  "
          f"骨架 {payload['detection']['pose_rate']*100:.0f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
