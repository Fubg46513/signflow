"""核心逻辑的回归测试（不需要 pytest，直接 `python tests/test_core.py` 就行）。

这些用例都是"曾经真出过错"的地方，别删：
  - 中文标点被 NFKC 变成 ASCII → TTS 断句错
  - BLEU 分词时自动补句号 → 偷偷放高分数（100.00 vs 99.76）
  - gloss 数字不转汉字 → 模型白学一个映射
  - 参数量账本和真实模型对不上

约定：没有 torch 也能跑（涉及模型的用例会跳过）。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from g2t.data import normalize_text, num_to_chinese  # noqa: E402
from g2t.metrics import corpus_bleu, tokenize  # noqa: E402
from g2t.tts import prepare_text, split_for_tts  # noqa: E402

FAILED: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    if cond:
        print(f"  ✓ {name}")
    else:
        FAILED.append(name)
        print(f"  ✗ {name}  {detail}")


def test_numbers() -> None:
    print("[数字 → 汉字]")
    cases = {0: "零", 4: "四", 10: "十", 15: "十五", 30: "三十", 100: "一百",
             105: "一百零五", 110: "一百一十", 2026: "二千零二十六"}
    for n, want in cases.items():
        got = num_to_chinese(n)
        check(f"{n} -> {want}", got == want, f"实际 {got}")


def test_normalize() -> None:
    print("[文本规范化]")
    check("补句末标点", normalize_text("他今年四岁") == "他今年四岁。")
    check("全角问号", normalize_text("你买了吗?") == "你买了吗？")
    check("去空格", normalize_text("你 买 了 吗") == "你买了吗。")
    check("半角逗号", "，" in normalize_text("公司很远,她不去"))


def test_tts_text() -> None:
    print("[TTS 文本整理]")
    s = prepare_text("苹果是你买的吗？公司离家很远。")
    check("保留中文标点", "？" in s and "。" in s, s)
    check("不出现半角问号", "?" not in s, s)
    segs = split_for_tts("苹果是你买的吗？公司离家很远，她为什么不打车？")
    check("按问号切分", len(segs) >= 2, str(segs))
    check("每段不太长", all(len(x) <= 30 for x in segs), str([len(x) for x in segs]))
    check("数字转汉字", prepare_text("我2026年去3次") == "我二零二六年去三次。")


def test_bleu() -> None:
    print("[BLEU]")
    hyps = ["他今年四岁。", "苹果是你买的吗？"]
    check("完全相同 = 100", corpus_bleu(hyps, hyps)["bleu4"] == 100.0)
    # 回归用例：少一个句号必须掉分（不能因为分词时补标点而虚高）
    short = ["他今年四岁", "苹果是你买的吗？"]
    got = corpus_bleu(short, hyps)["bleu4"]
    check("少句号要掉分", got < 100.0, f"实际 {got}")
    check("tokenize 不增删字符", tokenize("他今年四岁") == list("他今年四岁"))


def test_model_budget() -> None:
    print("[参数量账本]")
    try:
        from g2t.model import GlossTextTransformer, ModelCfg, count_params, param_report
    except Exception as e:  # noqa: BLE001
        print(f"  - 跳过（没有 torch：{e}）")
        return
    cfg = ModelCfg(src_vocab=2001, tgt_vocab=5002)
    m = GlossTextTransformer(cfg)
    actual, theory = count_params(m), param_report(cfg)["total"]
    diff = abs(actual - theory) / actual
    check("理论值与实测差 <1%", diff < 0.01, f"actual={actual} theory={theory} diff={diff:.4%}")
    check("参数量在 18~20M 之间", 18e6 < actual < 20e6, f"{actual/1e6:.2f}M")


def test_collate() -> None:
    print("[数据管道]")
    try:
        import torch
    except Exception:
        print("  - 跳过（没有 torch）")
        return
    from g2t.data import GlossTextDataset, Vocab, collate
    from g2t.noise import NoiseCfg
    src_v = Vocab(["<pad>", "<unk>", "苹果", "买", "你"], ["<pad>", "<unk>"])
    tgt_v = Vocab(["<pad>", "<bos>", "<eos>", "<unk>"] + list("苹果是你买的吗？。"),
                  ["<pad>", "<bos>", "<eos>", "<unk>"])
    recs = [{"gloss": ["苹果", "买", "你"], "text": "苹果是你买的吗？"}]
    ds = GlossTextDataset(recs, src_v, tgt_v, training=True, noise=NoiseCfg(p_apply=1.0, seed=1))
    item = ds[0]
    check("样本返回 4 元组", len(item) == 4)
    batch = collate([item, item])
    check("collate 返回 6 元组", len(batch) == 6)
    check("tgt_in/out 同形", batch[4].shape == batch[5].shape)
    check("有监督位置数 > 0", int((batch[5] != 0).sum()) > 0)


def main() -> int:
    print("=" * 60)
    print("signflow_g2t 核心回归测试")
    print("=" * 60)
    for fn in (test_numbers, test_normalize, test_tts_text, test_bleu,
               test_model_budget, test_collate):
        fn()
    print("-" * 60)
    if FAILED:
        print(f"[失败] {len(FAILED)} 项：{FAILED}")
        return 1
    print("[全部通过]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
