"""命令行入口。

    python -m signflow run     --source 0 --weights weights/model.pt --show
    python -m signflow collect --words 你好,谢谢,再见 --per-word 10
    python -m signflow train   --data data/raw --epochs 60
    python -m signflow serve   --source 0 --weights weights/model.pt
    python -m signflow eval    --video demo.mp4 --weights weights/model.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def cmd_run(args) -> int:
    import cv2

    from .extractor import annotate
    from .pipeline import PipelineConfig, SignPipeline
    from .sources import frame_iter, open_source

    if args.weights and not Path(args.weights).exists():
        print(f"[提示] 找不到权重 {args.weights}，只做骨架预览（不输出 gloss）", file=sys.stderr)

    cap, info = open_source(args.source)
    pipe = SignPipeline(weights=args.weights, config=PipelineConfig(stride=args.stride, threshold=args.thr))
    print(f"[源] {args.source} fps={info.fps:.0f} {info.width}x{info.height} | 类别数={len(pipe.vocab)}")

    writer = None
    if args.save_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.save_video, fourcc, info.fps, (int(info.width), int(info.height)))

    all_events: list[dict] = []
    try:
        for idx, t, frame in frame_iter(cap, info, realtime=True):
            out = pipe.step(frame, t)
            for e in out["events"]:
                all_events.append(e.to_dict())
                print(f"[{e.start:6.2f}s] {e.gloss}  conf={e.conf:.2f}")
                if args.as_jsonl:
                    with open(args.as_jsonl, "a", encoding="utf-8") as f:
                        f.write(json.dumps(e.to_dict(), ensure_ascii=False) + "\n")

            if args.show or writer:
                vis = annotate(frame, out["kps"])
                h, w = vis.shape[:2]
                words = [x["gloss"] for x in all_events[-6:]]
                cv2.rectangle(vis, (0, h - 44), (w, h), (16, 16, 16), -1)
                cv2.putText(vis, "  ".join(words) or "(waiting)", (10, h - 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 220, 120), 2)
                st = out.get("state") or {}
                if st.get("candidate"):
                    cv2.putText(vis, f"{st['candidate']} {st.get('conf', 0):.2f}", (10, 28),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 180, 255), 2)
                if writer:
                    writer.write(vis)
                if args.show:
                    cv2.imshow("signflow", vis)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        break

            if args.max_frames and idx + 1 >= args.max_frames:
                break
    except KeyboardInterrupt:
        print("\n[中断]")
    finally:
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        pipe.close()

    result = {
        "source": str(args.source),
        "gloss": all_events,
        "text": " ".join(e["gloss"] for e in all_events),
    }
    if args.save_json:
        Path(args.save_json).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[保存] {args.save_json}")
    print(f"\n[gloss 序列] {result['text'] or '(空)'}")
    return 0


def cmd_collect(args) -> int:
    from .collect import collect

    words = [w.strip() for w in args.words.split(",") if w.strip()]
    collect(words, per_word=args.per_word, source=args.source, out_dir=args.out_dir,
            duration=args.duration, countdown=args.countdown)
    return 0


def cmd_train(args) -> int:
    from .train import train

    train(
        data_dir=args.data, out=args.out, seq_len=args.seq_len, epochs=args.epochs,
        batch_size=args.batch_size, lr=args.lr, device=args.device,
        mirror_p=args.mirror, patience=args.patience, num_workers=args.workers,
    )
    return 0


def cmd_serve(args) -> int:
    from .server import serve

    serve(source=args.source, weights=args.weights, host=args.host, port=args.port)
    return 0


def cmd_eval(args) -> int:
    from .pipeline import offline_run

    res = offline_run(args.video, args.weights)
    if args.out:
        Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[保存] {args.out}")
    print(json.dumps({k: v for k, v in res.items() if k != "gloss"}, ensure_ascii=False, indent=2))
    print("[gloss 序列]", res["text"] or "(空)")
    return 0


def cmd_selfcheck(args) -> int:
    from .selfcheck import run_selfcheck

    return 0 if run_selfcheck() else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="signflow", description="骨架 + 手语识别流式系统")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="从摄像头/视频读取并实时输出 gloss")
    r.add_argument("--source", default="0", help="0=摄像头, 或视频/RTSP 路径")
    r.add_argument("--weights", default="weights/model.pt")
    r.add_argument("--stride", type=int, default=3, help="每 N 帧推理一次")
    r.add_argument("--thr", type=float, default=0.55, help="判定阈值")
    r.add_argument("--show", action="store_true", help="弹窗预览")
    r.add_argument("--save-video", default=None, help="把带标注的画面写进 mp4")
    r.add_argument("--save-json", default=None)
    r.add_argument("--as-jsonl", default=None, help="事件逐行追加写入 jsonl")
    r.add_argument("--max-frames", type=int, default=0)
    r.set_defaults(func=cmd_run)

    c = sub.add_parser("collect", help="采集关键点样本")
    c.add_argument("--words", required=True, help="逗号分隔，如 你好,谢谢")
    c.add_argument("--per-word", type=int, default=10)
    c.add_argument("--source", default="0")
    c.add_argument("--out-dir", default="data/raw")
    c.add_argument("--duration", type=float, default=2.5)
    c.add_argument("--countdown", type=int, default=3)
    c.set_defaults(func=cmd_collect)

    t = sub.add_parser("train", help="训练识模型")
    t.add_argument("--data", default="data/raw")
    t.add_argument("--out", default="weights/model.pt")
    t.add_argument("--seq-len", type=int, default=40)
    t.add_argument("--epochs", type=int, default=60)
    t.add_argument("--batch-size", type=int, default=16)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--device", default="cpu")
    t.add_argument("--mirror", type=float, default=0.5, help="水平镜像增强概率")
    t.add_argument("--patience", type=int, default=15)
    t.add_argument("--workers", type=int, default=0)
    t.set_defaults(func=cmd_train)

    s = sub.add_parser("serve", help="启动 Web 演示")
    s.add_argument("--source", default="0")
    s.add_argument("--weights", default="weights/model.pt")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(func=cmd_serve)

    e = sub.add_parser("eval", help="离线跑一个视频文件")
    e.add_argument("--video", required=True)
    e.add_argument("--weights", default="weights/model.pt")
    e.add_argument("--out", default=None)
    e.set_defaults(func=cmd_eval)

    sc = sub.add_parser("selfcheck", help="无摄像头自检（合成数据跑通全链路）")
    sc.set_defaults(func=cmd_selfcheck)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
