"""造一份"假 SLR 输出"，用来在没有识别器的情况下测试 E1/混合噪声的数据通路。

真实使用时，这一步换成识别端导出的 out.json / hyp.jsonl（见
scripts/make_slr_noisy_corpus.py 的文件头注释）。
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from g2t.data import read_jsonl  # noqa: E402

SRC = Path("data/demo60/dev.jsonl")
OUT = Path("hyps/demo60_fake_slr.jsonl")
OUT.parent.mkdir(parents=True, exist_ok=True)

rng = random.Random(0)
CONFUSE = {"买": "卖", "看": "见", "今天": "明天", "他": "她", "你": "我", "不": "没",
           "医院": "医生", "房子": "家", "老师": "老板"}

rows = read_jsonl(SRC)
with open(OUT, "w", encoding="utf-8") as f:
    for r in rows:
        gloss = list(r["gloss"])
        # 15% 删除、15% 替换、10% 重复，模拟 CTC 的典型错误
        if rng.random() < 0.15 and len(gloss) > 2:
            gloss.pop(rng.randrange(len(gloss)))
        gloss = [CONFUSE.get(g, g) if rng.random() < 0.15 else g for g in gloss]
        if rng.random() < 0.10:
            i = rng.randrange(len(gloss))
            gloss.insert(i, gloss[i])
        evs, t = [], 0.0
        for g in gloss:
            d = rng.uniform(0.35, 0.8)
            evs.append({"gloss": g, "conf": round(rng.uniform(0.4, 0.98), 2),
                        "start": round(t, 2), "end": round(t + d, 2)})
            t += d + 0.05
        f.write(json.dumps({"id": r["id"], "hyp": evs}, ensure_ascii=False) + "\n")
print(f"[写出] {OUT} {len(rows)} 条")
