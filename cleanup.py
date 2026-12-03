"""SignFlow-Suite 精简工具（默认只预览，不动任何文件）。

用法：
    python cleanup.py                  # 预览：列出每一项会动多少文件/多少体积
    python cleanup.py --only A1,B1     # 只预览这几项
    python cleanup.py --apply          # 真正执行：移动到 _trash/<时间戳>/，可整体回滚
    python cleanup.py --apply --only C1

设计原则：
  1. 不删，只移动到 `_trash/<时间戳>/`，保留原相对路径，随时能搬回来。
  2. 每一项都有稳定 ID（A1/A2/B1/C1…），由人逐项勾选，脚本不替你做决定。
  3. C 类（videos / pose_full）按 demo/chain_showcase.json 里实际用到的片段保留，
     其余移走；不带 --apply 时只统计。

回滚：
    cd _trash/20261202-2230 && mv -r * ../../   （或直接把子目录搬回原位）
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CSL = ROOT / "slr" / "data" / "csl"
SLR = ROOT / "slr"


def _size(p: Path) -> int:
    if p.is_file():
        return p.stat().st_size
    if not p.exists():
        return 0
    n = 0
    for r, _, fs in p_oswalk(p):
        for f in fs:
            try:
                n += (Path(r) / f).stat().st_size
            except OSError:
                pass
    return n


def p_oswalk(p: Path):
    import os
    return os.walk(p)


def _expand(item: dict) -> list[Path]:
    """把一条规则展开成真实存在的路径列表。"""
    kind = item["kind"]
    out: list[Path] = []
    if kind == "paths":
        out = [ROOT / x for x in item["paths"]]
    elif kind == "glob":
        for pat in item["globs"]:
            out += sorted(ROOT.glob(pat))
    elif kind in ("trim", "keep_split"):
        keep = _used_clips()
        if kind == "keep_split":
            keep |= _split_ids(item["split"])
        sub = item["dir"]
        out = [p for p in (ROOT / sub).iterdir() if p.stem not in keep]
    return [p for p in out if p.exists()]


def _used_clips() -> set[str]:
    j = ROOT / "demo" / "chain_showcase.json"
    if not j.exists():
        return set()
    d = json.loads(j.read_text(encoding="utf-8"))
    return {s["id"] for s in d.get("segments", [])}


def _split_ids(split: str) -> set[str]:
    """从 plan_full.json 取某个 split 的 clip id（本地只有 train 6000 + dev 260 的 npz）。"""
    p = CSL / "plan_full.json"
    if not p.exists():
        return set()
    d = json.loads(p.read_text(encoding="utf-8"))
    return {x["id"] if isinstance(x, dict) else x for x in d.get(split, [])}


ITEMS: list[dict] = [
    # ---------------- A 类：调试残留，任何脚本都不再引用 ----------------
    dict(id="A1", name="slr/bin/ffmpeg.exe（代码走 imageio-ffmpeg，无用）",
         kind="paths", paths=["slr/bin"]),
    dict(id="A2", name="data/csl 探针产物（probe*.jpg / t.mp4 / pose_probe.npz / montage / hand_*）",
         kind="glob", globs=[
             "slr/data/csl/probe.pose", "slr/data/csl/probe_pose.jpg",
             "slr/data/csl/probe_ui.jpg", "slr/data/csl/probe_ui2.jpg",
             "slr/data/csl/t.mp4", "slr/data/csl/pose_probe.npz",
             "slr/data/csl/montage.jpg", "slr/data/csl/hand_*.jpg",
         ]),
    dict(id="A3", name="data/csl/_probe/（3 个手工抽检 npz）",
         kind="paths", paths=["slr/data/csl/_probe"]),
    dict(id="A4", name="slr 根目录散落（_f_*.jpg / scan_dev*.csv / scan_full.log）",
         kind="glob", globs=["slr/_f_*.jpg", "slr/scan_dev*.csv", "slr/scan_full.log"]),
    dict(id="A5", name="tools/_ovf.py、_ovf2.py（一次性调参脚本）",
         kind="paths", paths=["slr/tools/_ovf.py", "slr/tools/_ovf2.py"]),
    dict(id="A6", name="weights 小词表实验（csl_kw/rf29/sp80/v40/demo.pt + history + 训练日志）",
         kind="glob", globs=[
             "slr/weights/csl_kw.pt", "slr/weights/csl_kw.history.json",
             "slr/weights/csl_rf29.pt", "slr/weights/rf29.json",
             "slr/weights/csl_sp80.pt", "slr/weights/csl_sp80.history.json",
             "slr/weights/csl_v40.pt", "slr/weights/csl_v40.history.json",
             "slr/weights/demo.pt", "slr/weights/demo.json",
             "slr/weights/*.log",
         ]),
    dict(id="A7", name="tts/output/playback.wav（试听产物）",
         kind="paths", paths=["tts/output"]),

    # ---------------- B 类：被取代 / 重复 ----------------
    dict(id="B1", name="data/csl/pose/（float16 旧格式，chain.py 只用 pose_full）",
         kind="paths", paths=["slr/data/csl/pose"]),
    dict(id="B2", name="plan.json / plan_kw / plan_sp80 / plan_v40（24~80 词小词表旧实验）",
         kind="glob", globs=[
             "slr/data/csl/plan.json", "slr/data/csl/plan_kw.json",
             "slr/data/csl/plan_sp80.json", "slr/data/csl/plan_v40.json",
         ]),
    dict(id="B3", name="_archive 旧包（demo_old / _ziptest / autodl zip / patch / hf_links）",
         kind="paths", paths=[
             "_archive/demo_old", "_archive/_ziptest",
             "_archive/signflow_autodl.zip", "_archive/signflow_autodl_broken_crlf.zip",
             "_archive/hf_links.zip", "_archive/signflow_patch.tar.gz",
         ]),

    # ---------------- C 类：体积大头，看后续需求 ----------------
    dict(id="C1", name="videos 只留成片用到的 5 段，其余 6255 段移走",
         kind="trim", dir="slr/data/csl/videos"),
    dict(id="C2", name="pose_full 只留成片用到的 5 段（影响：不能再跑 scan_chain 扫 dev）",
         kind="trim", dir="slr/data/csl/pose_full"),
    dict(id="C3", name="data/real（CCTV 实拍 demo）+ data/demo_raw（早期自录）",
         kind="paths", paths=["slr/data/real", "slr/data/demo_raw"]),
    dict(id="C4", name="data/csl/_meta 里的原始 .pose（已被 npz 取代，splits.csv 保留）",
         kind="glob", globs=["slr/data/csl/_meta/*.pose"]),
    # 与 C1/C2 择一：保留本地 dev 子集（260 段），挑片段/重渲还能继续在本机做
    dict(id="C5", name="videos 只留 dev 260 段 + 成片 5 段（与 C1 择一）",
         kind="keep_split", dir="slr/data/csl/videos", split="dev"),
    dict(id="C6", name="pose_full 只留 dev 260 段 + 成片 5 段（与 C2 择一）",
         kind="keep_split", dir="slr/data/csl/pose_full", split="dev"),
]

BY_ID = {it["id"]: it for it in ITEMS}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="逗号分隔的 ID，留空=全部")
    ap.add_argument("--apply", action="store_true", help="真正移动（默认只预览）")
    args = ap.parse_args()

    ids = [x.strip().upper() for x in args.only.split(",") if x.strip()] or [i["id"] for i in ITEMS]
    unknown = [i for i in ids if i not in BY_ID]
    if unknown:
        print(f"[错误] 未知 ID：{unknown}（可选 {list(BY_ID)}）")
        return 2

    stamp = time.strftime("%Y%m%d-%H%M%S")
    trash = ROOT / "_trash" / stamp
    total_n = total_b = 0
    rows = []
    for i in ids:
        it = BY_ID[i]
        paths = _expand(it)
        n, b = len(paths), sum(_size(p) for p in paths)
        total_n += n
        total_b += b
        rows.append((i, it["name"], n, b, paths))

    print(f"{'ID':<4}{'文件数':>8}{'体积':>12}  说明")
    print("-" * 88)
    for i, name, n, b, _ in rows:
        print(f"{i:<4}{n:>8}{b/1e6:>10.1f}MB  {name}")
    print("-" * 88)
    print(f"{'合计':<4}{total_n:>8}{total_b/1e6:>10.1f}MB"
          f"（约 {total_b/1e9:.2f} GB）")

    if not args.apply:
        print(f"\n预览模式，未改动任何文件。确认后执行：python cleanup.py --apply --only {','.join(ids)}")
        return 0

    moved = 0
    for i, name, n, b, paths in rows:
        for p in paths:
            rel = p.relative_to(ROOT)
            dst = trash / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                shutil.move(str(p), str(dst))
                moved += 1
            except Exception as e:  # noqa: BLE001
                print(f"  [跳过] {rel}: {e}")
    print(f"\n已移动 {moved} 项到 {trash.relative_to(ROOT)}，回滚直接把内容搬回原路径。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
