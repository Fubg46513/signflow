"""训练前数据门槛检查：plan 里登记的句子，npz 到底齐不齐。

plan 是静态清单（全量 18401/1077/1176 段），npz 是实际落盘的文件。
只传了一半就开始训会有两个坑，而且都不报错：

  1. dev 为空 -> evaluate() 一个样本都没跑，WER 恒打印 0.0%、输出长度 0.0，
     看上去"完美"，其实什么都没测。
  2. 0.0 < best 初始值，第 1 轮权重立刻被当成"最优"存盘，等于存了个半成品。

所以这里在开训前数一遍，不达标就用非 0 退出码挡住。

  python tools/check_data.py                        # 默认查 data/csl/plan_full.json
  python tools/check_data.py --plan plan_smoke.json --min-ratio 0
  python tools/check_data.py --list 10              # 多列几个缺失 id，方便去核对上传
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SPLITS = ("train", "dev", "test")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default="data/csl/plan_full.json")
    ap.add_argument("--pose", default="data/csl/pose", help="npz 目录")
    ap.add_argument("--min-ratio", type=float, default=0.95,
                    help="train/dev 各自的最低可用比例，低于它就算不合格")
    ap.add_argument("--list", type=int, default=5, help="每类打印几个缺失 id")
    args = ap.parse_args()

    plan_path = Path(args.plan)
    if not plan_path.exists():
        raise SystemExit(f"[不合格] 找不到 {plan_path}，先跑 bash run_all.sh plan")

    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    pose = Path(args.pose)

    stats, missing = {}, {}
    for k in SPLITS:
        rows = plan.get(k, [])
        miss = [r["id"] for r in rows if not (pose / f"{r['id']}.npz").exists()]
        stats[k] = (len(rows) - len(miss), len(rows))
        missing[k] = miss

    total_npz = len(list(pose.glob("*.npz"))) if pose.is_dir() else 0
    registered = sum(v[1] for v in stats.values())
    hit = sum(v[0] for v in stats.values())

    for k in SPLITS:
        have, want = stats[k]
        pct = (have / want * 100) if want else 0.0
        print(f"  {k:5s} 可用 {have:6d}/{want:<6d} {pct:6.1f}%")
    print(f"  目录里共 {total_npz} 个 npz，其中 {hit} 个在 plan 清单内，"
          f"plan 共 {registered} 段")

    for k in SPLITS:
        if missing[k] and args.list > 0:
            head = " ".join(missing[k][:args.list])
            more = "" if len(missing[k]) <= args.list else f" …（共 {len(missing[k])} 个）"
            print(f"  缺 {k}: {head}{more}")

    bad = []
    for k in ("train", "dev"):
        have, want = stats[k]
        if want and have < want * args.min_ratio:
            bad.append(f"{k} {have}/{want}")
    # 多余文件：常见于重传时迅雷/浏览器生成 "xxx(1).npz"，占盘但不影响训练
    extra = total_npz - hit
    if extra > 0:
        print(f"  [注意] 有 {extra} 个 npz 不在 plan 清单内（重复上传或命名带后缀？）")

    if bad:
        print(f"\n[不合格] {'、'.join(bad)} 低于 {args.min_ratio * 100:.0f}%："
              f"数据没传全，先补齐再开训")
        raise SystemExit(1)
    print("\n[通过] 数据完整，可以开训")


if __name__ == "__main__":
    main()
