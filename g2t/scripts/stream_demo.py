"""草稿/定稿双通道演示：把一段视频的 token 事件流"喂"进 seq2seq，看字幕如何成形。

两种数据来源：
  --from-corpus data/csl_g2t/dev.jsonl
      用人工 gloss 合成事件（置信度随机、时间按固定节奏），用来演示机制、量延迟。
  --events some_clip.json
      用识别端真实输出（csl_demo.py 的 out.json 或自己导出的 {id, hyp:[...]}），
      这是 E1/E5 实验要的信号：真实噪声 + 真实置信度。

输出是一张时间轴表：每行一个 token 到达，右侧是此刻的草稿；定稿单独标出。
最后给出：草稿次数、回改率、平均单次翻译延迟、最终全文 vs 参考句。

用法：
  python scripts/stream_demo.py --ckpt runs/e3_mix/best.pt --from-corpus data/csl_g2t/dev.jsonl --limit 3
  python scripts/stream_demo.py --ckpt runs/e3_mix/best.pt --events demo_out.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from g2t.stream import SentenceAssembler, StreamCfg, make_translator  # noqa: E402


def events_from_gloss(rng: random.Random, gloss: list[str], t0: float = 0.0) -> list[dict]:
    evs, t = [], t0
    for g in gloss:
        d = rng.uniform(0.35, 0.8)
        evs.append({"gloss": g, "conf": round(rng.uniform(0.5, 0.99), 2), "t0": t, "t1": t + d})
        t += d + rng.uniform(0.0, 0.15)
    return evs


def load_clips(path: str, from_corpus: bool) -> list[dict]:
    p = Path(path)
    if from_corpus:
        rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
        return [{"id": r.get("id", ""), "gloss": r["gloss"], "text": r["text"]} for r in rows]
    d = json.loads(p.read_text(encoding="utf-8"))
    clips = d if isinstance(d, list) else [d]
    out = []
    for c in clips:
        ev = c.get("hyp") or c.get("tokens") or []
        ev = [{"gloss": e["gloss"], "conf": e.get("conf", 0.8),
               "t0": e.get("start", e.get("t0", 0)), "t1": e.get("end", e.get("t1", 0))} for e in ev]
        out.append({"id": c.get("clip") or c.get("id", ""), "events": ev,
                    "text": c.get("ref_text") or c.get("text", ""),
                    "gloss": c.get("ref_gloss") or c.get("gloss", [])})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--from-corpus", default="", help="dev.jsonl 路径")
    ap.add_argument("--events", default="", help="识别端导出的 clip json")
    ap.add_argument("--limit", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--draft-every", type=int, default=3)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    if not args.from_corpus and not args.events:
        raise SystemExit("需要 --from-corpus 或 --events")
    clips = load_clips(args.from_corpus or args.events, bool(args.from_corpus))[: args.limit]
    translate, _ = make_translator(args.ckpt, device=args.device)
    rng = random.Random(args.seed)

    lat, n_calls = [], 0
    orig = translate

    def timed(items, beam=1):
        nonlocal n_calls
        t0 = time.perf_counter()
        r = orig(items, beam)
        lat.append((time.perf_counter() - t0) * 1000)
        n_calls += 1
        return r

    for clip in clips:
        evs = clip.get("events") or events_from_gloss(rng, clip["gloss"])
        print(f"\n=== {clip['id']} ===")
        print(f"  参考 gloss: {' '.join(clip.get('gloss') or [e['gloss'] for e in evs])}")
        print(f"  参考文本  : {clip.get('text', '')}")
        asm = SentenceAssembler(timed, StreamCfg(draft_every=args.draft_every))
        for e in evs:
            res = asm.push([e])
            mark = f"  <<< 定稿: {res['final']}" if res["final"] else ""
            print(f"  t={e['t1']:5.2f}s  +{e['gloss']}({e['conf']:.2f})  "
                  f"草稿[{res['draft']}]{mark}")
        fin = asm.flush()
        if fin:
            print(f"  <<< 收尾定稿: {fin}")
        print(f"  草稿 {len(asm.drafts)} 次，回改 {asm.revisions} 次（回改率 {asm.revision_rate}，"
              f"平均幅度 {asm.revision_mass}）")
        print(f"  最终: {asm.transcript() or fin}")

    if lat:
        lat.sort()
        print(f"\n[延迟] 调用 {n_calls} 次，中位 {lat[len(lat)//2]:.1f}ms，"
              f"P95 {lat[min(len(lat)-1, int(.95*len(lat)))]:.1f}ms（batch=1，不含网络与渲染）")


if __name__ == "__main__":
    main()
