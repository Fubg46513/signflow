"""环境自检：第一次进容器时跑一下，把该确认的一次性告诉你。

用法（在项目根目录）：
    python scripts/check_env.py

它会检查：Python 版本、PyTorch 与 CUDA、显卡、sacrebleu、数据是否就位，
并直接打印"下一步该跑什么"。任何一项 FAILED 都给了修法。
"""

from __future__ import annotations

import platform
import shutil
import sys
from pathlib import Path

OK, BAD, WARN = "[ OK ]", "[FAIL]", "[WARN]"
ROOT = Path(__file__).resolve().parent.parent


def line(tag: str, title: str, detail: str = "", fix: str = "") -> None:
    print(f"{tag} {title}" + (f"：{detail}" if detail else ""))
    if fix:
        print(f"       → {fix}")


def main() -> int:
    problems = 0
    print("=" * 72)
    print("SignFlow seq2seq 环境自检")
    print("=" * 72)
    line(OK, "当前目录", str(Path.cwd()))
    line(OK, "操作系统", f"{platform.system()} {platform.release()} / {platform.machine()}")

    # ---------------- Python
    v = sys.version_info
    if v >= (3, 9):
        line(OK, "Python", f"{v.major}.{v.minor}.{v.micro}（{sys.executable}）")
    else:
        problems += 1
        line(BAD, "Python", f"{v.major}.{v.minor}（需要 ≥ 3.9）", "换用 python3.10+ 的环境")

    # ---------------- PyTorch
    try:
        import torch

        line(OK, "PyTorch", f"{torch.__version__}")
        if torch.cuda.is_available():
            n = torch.cuda.device_count()
            names = "; ".join(torch.cuda.get_device_name(i) for i in range(n))
            mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
            line(OK, "CUDA 可用", f"{n} 张卡，{names}（每卡约 {mem:.0f} GB）")
        else:
            problems += 1
            line(BAD, "CUDA 不可用", "只能用 CPU 训练（会很慢）",
                 "确认在 GPU 容器里：nvidia-smi；或重装 CUDA 版 torch")
        # AMP 是否可用（4GB 显存和 A100 都建议开）
        if hasattr(torch, "amp") and torch.cuda.is_available():
            line(OK, "混合精度", "可用（训练命令加 --amp）")
    except Exception as e:  # noqa: BLE001
        problems += 1
        line(BAD, "PyTorch 未安装", str(e),
             "python -m pip install torch --index-url https://download.pytorch.org/whl/cu121")

    # ---------------- sacrebleu
    try:
        import sacrebleu

        line(OK, "sacrebleu", sacrebleu.__version__)
    except Exception:
        problems += 0  # 可选依赖，不阻塞
        line(WARN, "sacrebleu 未安装", "评测时会退回内置 BLEU（数字仍可用，但没有官方签名）",
             "python -m pip install sacrebleu")

    # ---------------- 磁盘
    try:
        free = shutil.disk_usage(ROOT).free / 1024**3
        (line(OK, "磁盘剩余", f"{free:.0f} GB") if free > 5
         else line(WARN, "磁盘剩余", f"{free:.0f} GB", "训练权重和日志会占用空间"))
    except Exception:
        pass

    # ---------------- 代码完整性
    need = ["g2t/model.py", "g2t/train.py", "g2t/evaluate.py", "g2t/stream.py",
            "scripts/make_toy_data.py", "scripts/make_slr_noisy_corpus.py"]
    missing = [p for p in need if not (ROOT / p).exists()]
    if missing:
        problems += 1
        line(BAD, "代码不完整", "缺少 " + ", ".join(missing), "重新解压项目包")
    else:
        line(OK, "代码文件", f"{len(need)} 个关键文件齐全")

    # ---------------- 数据
    demo = ROOT / "data" / "demo60" / "dev.jsonl"
    real = ROOT / "data" / "csl_g2t" / "train.jsonl"
    if demo.exists():
        n = sum(1 for _ in demo.open(encoding="utf-8"))
        line(OK, "自检数据 demo60", f"{n} 条（可立即跑 60 条过拟合自检）")
    else:
        line(WARN, "自检数据缺失", "data/demo60 不在",
             "从原始包重新拷贝 data/demo60，或先跑合成数据")
    if real.exists():
        n = sum(1 for _ in real.open(encoding="utf-8"))
        line(OK, "真实训练数据", f"{n} 条（{real}）")
    else:
        line(WARN, "真实训练数据未就位", "没有 data/csl_g2t/train.jsonl", "见下方第 3 步")

    # ---------------- 下一步
    print("-" * 72)
    if problems:
        print(f"有 {problems} 项阻塞问题，先按上面的 → 修掉再继续。")
    else:
        print("环境没问题。建议按这个顺序来：")
    print("""
  1) 60 条自检（约 30 秒，应该看到 dev BLEU-4 = 100）：
     python -m g2t.train --data data/demo60 --save runs/overfit60 --max-steps 300 \\
       --batch-tokens 800 --eval-every 60 --patience 100 --noise none --dropout 0.0 \\
       --lr 3e-3 --d-model 192 --heads 4 --enc-layers 2 --dec-layers 2 --ffn 512

  2) 用合成数据看曲线（约 1 分钟）：
     python scripts/make_toy_data.py --out data/toy --n-train 3000 --n-dev 200
     python -m g2t.train --data data/toy --save runs/toy --epochs 8 --batch-tokens 1000 \\
       --eval-every 4 --d-model 192 --heads 4 --enc-layers 2 --dec-layers 2 --ffn 512

  3) 拿到真实标注后（找队友要完整 plan.json）：
     python -m g2t.build_corpus --plan plan.json --out data/csl_g2t
     python -m g2t.train --data data/csl_g2t --save runs/e1_clean --epochs 60 --noise none --amp

  详细说明见 START_HERE.md 和 docs/GUIDE_如何完成seq2seq模型.md
""")
    return 0 if problems == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
