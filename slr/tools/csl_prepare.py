"""CSL-Daily 数据准备：选样本 / 下载视频 / 提关键点。

数据源：huggingface.co/datasets/pedroodb/glosl-csldaily
    CSL-Daily（Zhou et al., CVPR 2021）的一个公开镜像，含官方 train/dev/test 划分与 gloss 标注。
    官方原始数据需签协议申请，这里用的是公开镜像，仅作研究与演示。

用法：
    python tools/csl_prepare.py select                      # 选样本，生成 plan.json
    python tools/csl_prepare.py download [--workers 12]     # 并发下载视频
    python tools/csl_prepare.py extract  [--procs 4]        # 多进程提关键点 -> data/csl/pose/<id>.npz
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSL = ROOT / "data" / "csl"
ANNO = CSL / "annotations.csv"
HF = "https://huggingface.co/datasets/pedroodb/glosl-csldaily/resolve/main/"

NUM_TARGET = 80
TRAIN_N = 2400
DEV_N = 260
MAX_FRAMES = 320


def cmd_select(args: argparse.Namespace) -> None:
    rows = list(csv.DictReader(ANNO.open(encoding="utf-8")))
    freq = Counter(g for r in rows for g in r["gloss"].split())

    # 词表：取最高频的非纯数字 gloss（数字手形彼此接近，做演示意义不大）
    vocab: list[str] = []
    for w, _ in freq.most_common(400):
        if len(vocab) >= args.num_target:
            break
        if w.isdigit():
            continue
        vocab.append(w)

    def usable(r: dict) -> bool:
        return int(r["n_frames"]) <= args.max_frames

    def pack(r: dict) -> dict:
        glosses = r["gloss"].split()
        return {
            "id": r["id"],
            "split": r["split"],
            "text": r["text"],
            "gloss": glosses,
            "signer": r["signer"],
            "n_frames": int(r["n_frames"]),
            "fps": float(r["fps"]),
            "video": r["video_file"],
        }

    import random

    rng = random.Random(20261129)
    tr = [r for r in rows if r["split"] == "train" and usable(r)]
    dv = [r for r in rows if r["split"] == "dev" and usable(r)]
    # 优先短句：省提取时间，也让 CTC 更易学
    tr.sort(key=lambda r: (len(r["gloss"].split()), rng.random()))
    dv.sort(key=lambda r: (len(r["gloss"].split()), rng.random()))

    train = [pack(r) for r in tr[: args.train_n]]
    dev = [pack(r) for r in dv[: args.dev_n]]
    # dev 里挑一句长度适中、词都在词表内的做演示
    V = set(vocab)
    # 演示只要求句子里有足够多的词在词表内（其余词模型会输出 <other>，不参与展示）
    demo = [d for d in dev if 4 <= len(d["gloss"]) <= 8
            and sum(1 for g in d["gloss"] if g in V) >= 3]
    plan = {
        "vocab": vocab,
        "other": "<other>",
        "train": train,
        "dev": dev,
        "demo_candidates": [d["id"] for d in demo[:40]],
    }
    (CSL / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
    inst = sum(len(t["gloss"]) for t in train)
    print(f"词表 {len(vocab)} 个（覆盖训练实例 "
          f"{sum(1 for t in train for g in t['gloss'] if g in V) / max(inst,1) * 100:.0f}%）")
    print(f"train {len(train)} 条 / {inst} 词实例   dev {len(dev)} 条   演示候选 {len(demo)}")
    print("词表:", " ".join(vocab[:20]), "...")


def _fetch_one(rec: dict, out_dir: Path) -> tuple[str, bool, str]:
    import urllib.request

    dst = out_dir / f"{rec['id']}.mp4"
    if dst.exists() and dst.stat().st_size > 20000:
        return rec["id"], True, "cached"
    url = HF + rec["video"]
    tmp = dst.with_suffix(".part")
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "signflow/1.0"})
            with urllib.request.urlopen(req, timeout=90) as r, tmp.open("wb") as f:
                while True:
                    chunk = r.read(1 << 16)
                    if not chunk:
                        break
                    f.write(chunk)
            if tmp.stat().st_size < 20000:
                raise IOError("too small")
            tmp.replace(dst)
            return rec["id"], True, "ok"
        except Exception as e:  # noqa: BLE001
            if attempt == 3:
                tmp.unlink(missing_ok=True)
                return rec["id"], False, f"{type(e).__name__}: {e}"
            time.sleep(0.6 * (attempt + 1))
    return rec["id"], False, "unknown"


def cmd_download(args: argparse.Namespace) -> None:
    plan = json.loads((CSL / "plan.json").read_text(encoding="utf-8"))
    out = CSL / "videos"
    out.mkdir(parents=True, exist_ok=True)
    todo = plan["train"] + plan["dev"]
    t0 = time.time()
    ok = bad = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_fetch_one, rec, out) for rec in todo]
        for i, f in enumerate(as_completed(futs), 1):
            rid, good, msg = f.result()
            ok += good
            bad += not good
            if i % 100 == 0 or not good:
                el = time.time() - t0
                print(f"  [{i}/{len(todo)}] ok={ok} fail={bad} {el:.0f}s "
                      f"({i/el:.1f}/s, 预计剩余 {(len(todo)-i)/max(i/el,1e-6)/60:.1f} 分钟)"
                      + ("" if good else f" ← {rid} {msg}"), flush=True)
    print(f"下载完成 ok={ok} fail={bad} 用时 {time.time()-t0:.0f}s")


def _extract_chunk(ids: list[str], stride: int) -> list[tuple[str, int]]:
    import cv2
    import numpy as np

    sys.path.insert(0, str(ROOT))
    from signflow.extractor import PoseExtractor

    out = CSL / "pose"
    out.mkdir(parents=True, exist_ok=True)
    ext = PoseExtractor()
    res = []
    for vid in ids:
        dst = out / f"{vid}.npz"
        if dst.exists():
            res.append((vid, -1))
            continue
        cap = cv2.VideoCapture(str(CSL / "videos" / f"{vid}.mp4"))
        if not cap.isOpened():
            res.append((vid, 0))
            continue
        rows, i = [], 0
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        while True:
            good, frame = cap.read()
            if not good:
                break
            if i % stride == 0:
                rows.append(ext(frame, i / fps))
            i += 1
        cap.release()
        if not rows:
            res.append((vid, 0))
            continue
        kps = np.stack(rows)
        np.savez_compressed(dst, kps=kps.astype(np.float16), fps=fps / stride)
        res.append((vid, len(kps)))
    ext.close()
    return res


def cmd_extract(args: argparse.Namespace) -> None:
    plan = json.loads((CSL / "plan.json").read_text(encoding="utf-8"))
    ids = [r["id"] for r in plan["train"] + plan["dev"]
           if (CSL / "videos" / f"{r['id']}.mp4").exists()]
    print(f"待提取 {len(ids)} 段，stride={args.stride}，进程 {args.procs}")
    chunks = [ids[i::args.procs] for i in range(args.procs)]
    t0 = time.time()
    done = frames = 0
    with ProcessPoolExecutor(max_workers=args.procs) as ex:
        futs = [ex.submit(_extract_chunk, c, args.stride) for c in chunks]
        for f in as_completed(futs):
            for vid, n in f.result():
                done += 1
                frames += max(n, 0)
            print(f"  进度 {done}/{len(ids)}  累计帧 {frames}  {time.time()-t0:.0f}s", flush=True)
    print(f"提取完成 {done} 段，{time.time()-t0:.0f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select"); s.add_argument("--num-target", type=int, default=NUM_TARGET)
    s.add_argument("--train-n", type=int, default=TRAIN_N); s.add_argument("--dev-n", type=int, default=DEV_N)
    s.add_argument("--max-frames", type=int, default=MAX_FRAMES); s.set_defaults(fn=cmd_select)
    d = sub.add_parser("download"); d.add_argument("--workers", type=int, default=12); d.set_defaults(fn=cmd_download)
    e = sub.add_parser("extract"); e.add_argument("--procs", type=int, default=4)
    e.add_argument("--stride", type=int, default=2); e.set_defaults(fn=cmd_extract)
    args = ap.parse_args()
    os.environ.setdefault("GLOG_minloglevel", "3")
    args.fn(args)


if __name__ == "__main__":
    main()
