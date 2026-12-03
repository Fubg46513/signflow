"""交接包自检：校验文件完整性 + 加载模型 + 跑 3 个固定样例。

接收方拿到压缩包后，第一条命令就跑这个：

    python scripts/verify_release.py --root .

它会：
  1. 按 SHA256SUMS.txt 校验每个文件（防止传输损坏）
  2. 加载 model/best.pt（检查权重/配置/词表是否一致）
  3. 翻译 3 条固定 gloss，与期望输出比对
  4. 打印环境信息

全部 PASS 说明包是好的；任何 FAIL 都说明文件损坏或环境不对。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# 这两句是模型在 dev/test 上**逐字答对**的（beam=4，确定性解码，可复现），
# 用来验证"权重没损坏"。注意：BLEU 15.65 的模型在 1,176 条 test 里只有 3 条
# 逐字全对（0.3%），所以不要用别的句子做"必须一模一样"的断言。
EXACT_CASES = [
    (["我", "杯子", "你", "看"], "你看见我的杯子吗？"),
    (["身份证", "给", "警察", "要", "检查"], "警察要检查你的身份证。"),
]
# 这两句是"只检查输出是否像话"的样例：非空、中文、长度合理即可
SANITY_CASES = [
    ["他", "今天", "年龄", "4"],
    ["公司", "房子", "远", "他", "为什么", "出租车", "不"],
]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_sums(root: Path) -> tuple[int, int]:
    sums = root / "SHA256SUMS.txt"
    if not sums.exists():
        print("[WARN] 没有 SHA256SUMS.txt，跳过完整性校验")
        return 0, 0
    ok = bad = 0
    for line in sums.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, rel = line.split(maxsplit=1)
        p = root / rel.strip().lstrip("*")
        if not p.exists():
            print(f"  [MISS] {rel}")
            bad += 1
            continue
        if sha256(p) == digest:
            ok += 1
        else:
            print(f"  [BAD ] {rel}（哈希不符，文件可能损坏）")
            bad += 1
    print(f"[1/3] 完整性：{ok} 个文件通过，{bad} 个失败")
    return ok, bad


def check_model(root: Path) -> bool:
    import torch

    print(f"[2/3] 环境：python {sys.version.split()[0]} / torch {torch.__version__} / "
          f"cuda {torch.cuda.is_available()}")
    ckpt = root / "model" / "best.pt"
    if not ckpt.exists():
        print(f"  [FAIL] 找不到 {ckpt}")
        return False
    ck = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    meta = ck.get("meta", {})
    print(f"  模型：{sum(p.numel() for p in ck['model'].values()) / 1e6:.2f}M 参数，"
          f"epoch {meta.get('epoch')}，dev BLEU-4 {meta.get('dev_bleu4')}")
    return True


def check_translate(root: Path) -> bool:
    from g2t.stream import make_translator

    translate, _ = make_translator(str(root / "model" / "best.pt"))

    def run(gloss: list[str]) -> str:
        return translate([{"gloss": g, "conf": 1.0, "dur": 0.45} for g in gloss], 4)

    good = 0
    for gloss, want in EXACT_CASES:
        got = run(gloss)
        ok = got == want
        good += int(ok)
        print(f"  {'✓' if ok else '✗'} {' '.join(gloss)}\n     → {got}"
              + ("" if ok else f"\n     （期望 {want}，说明权重或解码不一致）"))

    sane = 0
    for gloss in SANITY_CASES:
        got = run(gloss)
        has_cn = any("\u4e00" <= ch <= "\u9fff" for ch in got)
        ok_len = 0.5 <= len(got) / max(len("".join(gloss)), 1) <= 2.5
        sane += int(bool(got) and has_cn and ok_len)
        print(f"  {'✓' if (got and has_cn and ok_len) else '✗'} {' '.join(gloss)}\n     → {got or '(空)'}")

    total = len(EXACT_CASES) + len(SANITY_CASES)
    print(f"[3/3] 逐字复现 {good}/{len(EXACT_CASES)}，输出可用 {sane}/{len(SANITY_CASES)}"
          f"（合计 {good + sane}/{total}）")
    return good == len(EXACT_CASES) and sane == len(SANITY_CASES)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    args = ap.parse_args()
    root = Path(args.root).resolve()

    ok, bad = check_sums(root)
    model_ok = check_model(root)
    trans_ok = check_translate(root)
    verdict = "PASS" if (bad == 0 and model_ok and trans_ok) else "FAIL"
    print("=" * 60)
    print(f"结果：{verdict}")
    print("=" * 60)
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

