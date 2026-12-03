"""实验矩阵一键跑：E1 / E2 / E3 / E3b × 多个 seed，跑完自动汇总成一张表。

为什么要脚本而不是手敲：报告 §8.2 要求多组对照、§9.2 要求"多个数据划分报均值和方差"。
手敲 4 组 × 3 seed = 12 次训练 + 12 次评测，漏一个 seed 就要重来。

用法（在 A100 上，E1/E2/E3 全跑约 1~2 小时）：

    # 先干跑一遍，确认命令对不对（不真的训练）
    python scripts/run_matrix.py --data data/csl_g2t --dry-run

    # 正式跑：3 个 seed，E1+E2+E3，并额外跑一次 test
    python scripts/run_matrix.py --data data/csl_g2t \
        --real-noise data/csl_g2t/train_slr.jsonl \
        --seeds 0 1 2 --groups e1 e2 e3 --test

    # 只补跑没跑完的
    python scripts/run_matrix.py --data data/csl_g2t --real-noise data/csl_g2t/train_slr.jsonl \
        --seeds 0 1 2 --groups e3 --skip-existing

跑完会写：
    runs/matrix/{group}_s{seed}/        每次训练的全部产物（best.pt、日志、json）
    runs/matrix/summary.md              论文用的汇总表（均值±标准差）
    runs/matrix/summary.csv
    runs/matrix/status.json             每组每 seed 的退出码与耗时
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from g2t.report import write_report  # noqa: E402

GROUPS = {
    "e1": {"desc": "干净 gloss（E1 基线）", "args": ["--noise", "none"]},
    "e2": {"desc": "合成噪声（E2）", "args": ["--noise", "synth"]},
    "e3": {"desc": "合成+真实噪声（E3，论文主模型）", "args": ["--noise", "mixed"], "needs_real": True},
    "e3b": {"desc": "E3 去掉置信度/时长嵌入（消融）",
            "args": ["--noise", "mixed", "--no-conf", "--no-dur"], "needs_real": True},
    "e4share": {"desc": "字级共享词表（表 6-1 消融）",
                "args": ["--noise", "mixed", "--src-unit", "char", "--share-emb"], "needs_real": True},
}


def run(cmd: list[str], log: Path) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w", encoding="utf-8") as f:
        f.write(" ".join(cmd) + "\n\n")
        f.flush()
        p = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    return p.returncode


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/csl_g2t")
    ap.add_argument("--real-noise", default="")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--groups", nargs="+", default=["e1", "e2", "e3"], choices=list(GROUPS))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-tokens", type=int, default=8000)
    ap.add_argument("--save-root", default="runs/matrix")
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--test", action="store_true", help="额外在 test 上评测一次")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--train-extra", default="", help="追加给训练的参数，如 '--lr 2e-4'")
    args = ap.parse_args()

    data = Path(args.data)
    if not (data / "train.jsonl").exists():
        raise SystemExit(f"{data}/train.jsonl 不存在。先跑 g2t.build_corpus（见 GUIDE §2）。")
    real = Path(args.real_noise) if args.real_noise else None
    save_root = Path(args.save_root)
    status: list[dict] = []
    t_all = time.time()

    for g in args.groups:
        spec = GROUPS[g]
        if spec.get("needs_real") and (real is None or not real.exists()):
            print(f"[跳过] {g}：需要 --real-noise，但没给或文件不存在")
            status.append({"group": g, "seed": None, "status": "skipped_no_real_noise"})
            continue
        for seed in args.seeds:
            save = save_root / f"{g}_s{seed}"
            train_log = save / "train.log"
            eval_json = save / "eval_dev.json"
            if args.skip_existing and eval_json.exists():
                print(f"[已有] {g} seed={seed}，跳过")
                status.append({"group": g, "seed": seed, "status": "exists"})
                continue

            extra = list(spec["args"]) + (["--real-noise", str(real)] if spec.get("needs_real") else [])
            cmd_train = [sys.executable, "-m", "g2t.train", "--data", str(data),
                         "--save", str(save), "--epochs", str(args.epochs), "--seed", str(seed),
                         "--batch-tokens", str(args.batch_tokens), "--amp"] + extra
            if args.train_extra:
                cmd_train += args.train_extra.split()
            cmd_dev = [sys.executable, "-m", "g2t.evaluate", "--ckpt", str(save / "best.pt"),
                       "--data", str(data), "--split", "dev", "--beam", str(args.beam),
                       "--out", str(eval_json)]

            print(f"\n=== {g} seed={seed}｜{spec['desc']} ===")
            print("  " + " ".join(cmd_train))
            if args.dry_run:
                print("  " + " ".join(cmd_dev))
                status.append({"group": g, "seed": seed, "status": "dry_run"})
                continue

            t0 = time.time()
            rc = run(cmd_train, train_log)
            if rc != 0:
                print(f"  [失败] 训练退出码 {rc}，日志：{train_log}")
                status.append({"group": g, "seed": seed, "status": f"train_failed({rc})",
                               "sec": round(time.time() - t0, 1)})
                continue
            rc = run(cmd_dev, save / "eval_dev.log")
            if rc != 0:
                print(f"  [失败] 评测退出码 {rc}")
                status.append({"group": g, "seed": seed, "status": f"eval_failed({rc})",
                               "sec": round(time.time() - t0, 1)})
                continue

            if args.test and (data / "test.jsonl").exists():
                cmd_test = [sys.executable, "-m", "g2t.evaluate", "--ckpt", str(save / "best.pt"),
                            "--data", str(data), "--split", "test", "--beam", str(args.beam),
                            "--out", str(save / "eval_test.json")]
                run(cmd_test, save / "eval_test.log")

            sec = round(time.time() - t0, 1)
            try:
                met = json.loads(eval_json.read_text(encoding="utf-8"))["metrics"]
                print(f"  [完成] dev BLEU-4 {met['BLEU-4']}  chrF {met['chrF']}  "
                      f"ROUGE-L {met['ROUGE-L']}  用时 {sec}s")
                status.append({"group": g, "seed": seed, "status": "ok",
                               "dev_bleu4": met["BLEU-4"], "sec": sec})
            except Exception as e:  # noqa: BLE001
                print(f"  [警告] 读不到评测结果：{e}")
                status.append({"group": g, "seed": seed, "status": "no_metrics", "sec": sec})

    save_root.mkdir(parents=True, exist_ok=True)
    (save_root / "status.json").write_text(json.dumps(
        {"command": " ".join(sys.argv), "elapsed_sec": round(time.time() - t_all, 1),
         "runs": status}, ensure_ascii=False, indent=1), encoding="utf-8")

    if not args.dry_run and any(s["status"] == "ok" for s in status):
        info = write_report(save_root, save_root / "summary.md")
        print(f"\n[汇总] {info['n_runs']} 次评测 → {info['out']}")
        print((save_root / "summary.md").read_text(encoding="utf-8"))
    else:
        print(f"\n[完成] 状态写入 {save_root/'status.json'}")


if __name__ == "__main__":
    main()
