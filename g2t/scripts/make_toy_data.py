"""生成一个"手语语序 -> 汉语语序"的合成平行语料，用来在真实数据到位前跑通全链路。

为什么要这个东西：
  等你拿到 CSL-Daily 标注可能要几天。但模型代码、增强逻辑、评测脚本的正确性
  必须提前验证。真实数据没来时，用一个人造的小语料（SOV 语序 + 时间词前置 +
  疑问句改写）把整条链路跑通，能立刻发现 90% 的实现 bug。

用法：
  python scripts/make_toy_data.py --out data/toy --n-train 3000 --n-dev 200
  python -m g2t.train --data data/toy --save runs/toy --epochs 20 --batch-tokens 4000

它故意保留了真实任务的三个难点：语序重排、补功能词（"了/吗/会"）、数字与量词。
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

SUBJ = ["我", "他", "你", "老师", "妈妈", "老板", "朋友"]
VERB = ["买", "吃", "看", "写", "去", "喝", "找"]
OBJ = ["苹果", "书", "饭", "电影", "医院", "面条", "手机"]
TIME = ["今天", "昨天", "明天", "下午", "晚上", "早上"]
NUM = ["1", "2", "3", "4", "5"]
CLS = {  # 量词跟着宾语走，模型必须学会它，而不是逐词复制
    "苹果": "个", "书": "本", "饭": "顿", "电影": "场", "医院": "家", "面条": "碗", "手机": "部",
}
CN = "零一二三四五六七八九"


def to_cn(d: str) -> str:
    n = int(d)
    return CN[n] if n < 10 else "十" + (CN[n % 10] if n % 10 else "")


def make_pair(rng: random.Random) -> dict:
    s, v, o, t = rng.choice(SUBJ), rng.choice(VERB), rng.choice(OBJ), rng.choice(TIME)
    q = rng.random() < 0.25
    use_num = rng.random() < 0.35
    gloss = [s, o, v, t]                       # 手语常见语序：主-宾-动-时间
    if use_num:
        num = rng.choice(NUM)
        gloss.insert(2, num)
    if q:
        gloss.append("什么")
        text = f"{t}{s}要{v}什么{CLS[o]}{o}？"
    else:
        if use_num:
            num = gloss[2]
            text = f"{t}{s}{v}了{to_cn(num)}{CLS[o]}{o}。"
        else:
            text = f"{t}{s}{v}了{CLS[o]}{o}。"
    return {"id": "", "signer": "", "gloss": gloss, "text": text}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/toy")
    ap.add_argument("--n-train", type=int, default=3000)
    ap.add_argument("--n-dev", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for split, n, signers in (("train", args.n_train, ["P0000", "P0001", "P0002"]),
                              ("dev", args.n_dev, ["P0008", "P0009"])):
        rows = []
        for i in range(n):
            r = make_pair(rng)
            r["id"] = f"T{signers[i % len(signers)]}_{i:06d}"
            r["signer"] = signers[i % len(signers)]
            rows.append(r)
        with open(out / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[写出] {out / (split + '.jsonl')} {len(rows)} 条")
        for r in rows[:3]:
            print("   ", " ".join(r["gloss"]), "=>", r["text"])
    print("\n注意：合成数据的 BLEU 不能写进论文，只用来自检代码路径。")


if __name__ == "__main__":
    main()
