"""命令行翻译：给一串 gloss token，输出中文句子。

这是交接包里"开箱即用"的最小入口，不需要数据集、不需要 GPU 也能跑。

用法：
    python scripts/translate_cli.py --ckpt model/best.pt --gloss 苹果 买 你
    python scripts/translate_cli.py --ckpt model/best.pt --gloss 公司 房子 远 他 为什么 出租车 不
    python scripts/translate_cli.py --ckpt model/best.pt --gloss 苹果 买 你 --beam 1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="model/best.pt")
    ap.add_argument("--gloss", nargs="+", required=True, help="空格分隔的 gloss token")
    ap.add_argument("--beam", type=int, default=4, help="1=草稿速度，4=定稿质量")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    from g2t.stream import make_translator

    translate, ck = make_translator(args.ckpt, device=args.device)
    items = [{"gloss": g, "conf": 1.0, "dur": 0.45} for g in args.gloss]
    text = translate(items, args.beam)
    print("输入 gloss :", " ".join(args.gloss))
    print("输出句子   :", text)
    meta = ck.get("meta", {})
    if meta:
        print("模型信息   :", {k: meta.get(k) for k in ("epoch", "dev_bleu4") if meta.get(k) is not None})


if __name__ == "__main__":
    main()
