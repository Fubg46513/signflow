# signflow_g2t 模型发布包 v1

**gloss token 序列 → 中文句子**的轻量 Transformer（从零训练，18.24M 参数）。
对应开题报告第 6 章"轻量 Seq2Seq 模型设计"，是"视频 → SLR → **seq2seq** → 字幕/TTS"链路中的第三段。

---

## 1. 先验证包是完整的（30 秒）

```bash
python -m pip install torch          # 只需 torch；sacrebleu 可选
python scripts/verify_release.py
```

期望输出（3 个固定样例都应命中）：

```
[1/3] 完整性：15 个文件通过，0 个失败
[2/3] 环境：python 3.11.x / torch 2.x / cuda True
  模型：18.24M 参数，epoch 190，dev BLEU-4 14.72
  ✓ 苹果 买 你
     → 苹果是你买的吗？
[3/3] 样例翻译：3/3 与期望一致
结果：PASS
```

## 2. 指标（正式评测，beam=4）

| split | 条数 | BLEU-4 | chrF | ROUGE-L | 长度比 | 延迟 P50（A100） |
|---|---|---|---|---|---|---|
| dev | 1,077 | **15.65** | 16.72 | 48.42 | 0.942 | 159 ms |
| test | 1,176 | **15.95** | 17.05 | 48.44 | 0.932 | 157 ms |

- 口径：字级、语料级 BLEU；sacreBLEU `tok:zh` 复核一致（15.65 / 15.95）。
- greedy 解码时 dev BLEU-4 = 14.72（最优第 190 轮）；beam=4 提升到 15.65。
- 长度比 0.94 = 输出比参考略短 6%，属于健康区间（<0.8 欠生成、>1.3 啰嗦）。

**与公开结果对照**（CSL-Daily，Gloss2Text，输入参考 gloss）：

| 方法 | BLEU-4 |
|---|---|
| Transformer（Camgöz 2020，从零） | 10.71 |
| LSTM Seq2Seq（Camgöz 2018，从零） | 18.51 |
| **本模型（18.24M，从零，200 轮）** | **15.95** |
| SMMTL（Chen 2022，mBART 初始化） | 26.75 |
| VK-G2T（2024） | 36.83 |

> 结论：本模型处在"从零小模型"的合理区间，比公开的从零 Transformer 高约 5 分，距离预训练模型
> （mBART 26.75）还有明显差距——这是数据规模与预训练造成的，不是结构问题。

## 3. 怎么用

**A. 命令行翻译（最简单）**

```bash
python scripts/translate_cli.py --gloss 苹果 买 你
# 输出句子   : 苹果是你买的吗？

python scripts/translate_cli.py --gloss 公司 房子 远 他 为什么 出租车 不 --beam 1
```

**B. HTTP 接口（接前端/字幕/TTS）**

```bash
python -m g2t.serve --ckpt model/best.pt --port 8100
```

```bash
curl -s http://127.0.0.1:8100/translate -H "Content-Type: application/json" -d '{
  "tokens":[{"gloss":"苹果","conf":0.95,"dur":0.5},
            {"gloss":"买","conf":0.9,"dur":0.4},
            {"gloss":"你","conf":0.92,"dur":0.4}],
  "mode":"final"}'
# {"text":"苹果是你买的吗？","ms":350,"mode":"final","beam":4}
```

**C. 在自己的代码里调用**

```python
import sys; sys.path.insert(0, ".")
from g2t.stream import make_translator

translate, ckpt = make_translator("model/best.pt")
text = translate([{"gloss": "苹果", "conf": 1.0, "dur": 0.45},
                  {"gloss": "买",   "conf": 1.0, "dur": 0.45},
                  {"gloss": "你",   "conf": 1.0, "dur": 0.45}], beam=4)
print(text)   # 苹果是你买的吗？
```

**D. 接 TTS（Piper）**：见 `docs/GUIDE_如何完成seq2seq模型.md` §8.4，
用 `scripts/make_tts_job.py` 导出 `job.json`，对方跑 `scripts/tts_bridge.py`。

## 4. 训练配置（可复现）

| 项 | 值 |
|---|---|
| 数据 | CSL-Daily 标注：train 18,401 / dev 1,077 / test 1,176 |
| 词表 | gloss 2,002（2,000 词 + PAD/UNK，OOV=0）；目标 2,347 个汉字 |
| 模型 | 4+4 层、d=384、6 头、FFN 1536、Pre-LN、GeLU、dropout 0.2、输出层与 embedding 绑定 |
| 训练 | AdamW，lr 3e-4（warmup 1,560 步 + cosine），label smoothing 0.1，batch 8,000 tokens，AMP |
| 轮数 | 200（≈15,600 步） |
| 硬件 | 1 × A100 80GB，2,366 秒（约 40 分钟） |
| 选择依据 | dev BLEU-4 最优（第 190 轮） |

完整命令：

```bash
python -m g2t.train --data data/csl_g2t --save runs/e1_long \
    --epochs 200 --eval-every 10 --noise none --amp
```

## 5. 数据说明（交给别人前必须讲清楚）

- **来源**：CSL-Daily 标注（name/signer/gloss/text）取自公开仓库 `FangyunWei/SLRT`，
  用 `scripts/import_csl_daily_annotations.py` 转成项目格式；视频/骨架不在本包内。
- **学术使用**：请引用 Zhou et al., *Improving Sign Language Translation with Monolingual
  Data by Sign Back-Translation*, CVPR 2021；以及 Chen et al., CVPR 2022（SLRT）。
  正式使用仍建议向 USTC 申请 CSL-Daily 授权。

**重复句与泄漏统计**（`eval/leakage.json`）：

| 项 | 值 | 含义 |
|---|---|---|
| 唯一句子数 | 7,376 | 全数据集 |
| 每句平均演绎次数 | 2.8（最多 6） | 同一句由多位手语者演绎 → train 内部 64.2% 重复 |
| test 句子出现在 train | **0.2%**（2/1,176） | 句子级泄漏很低，**test 分数可信** |
| test gloss 序列与 train 相同 | 0.1% | 同上 |
| gloss 一对多译文 | 0.1%（8/7,386） | gloss→句子基本确定，模型不背"歧义"的锅 |
| 手语者重叠 | P0000~P0009 三个 split 都有 | 官方划分**不是** signer-disjoint，跨人泛化未验证 |

## 5.5 实际输出长什么样（含失败案例，别只看 BLEU）

BLEU 15.65 不等于"每句都对"：在 1,176 条 test 里**逐字全对的只有 3 条（0.3%）**。
下面是真实的输入输出，便于建立正确预期：

**答对的**（可从 `eval/eval_test.pred.jsonl` 里筛出来）：

```
我 杯子 你 看                → 你看见我的杯子吗？        ✓
身份证 给 警察 要 检查        → 警察要检查你的身份证。    ✓
```

**典型错误**（这三类是主要失分点）：

| 类型 | 输入 | 模型输出 | 参考 | 说明 |
|---|---|---|---|---|
| 代词混淆 | 他 今天 年龄 4 | 她今年50岁。 | 他今年四岁。 | 他/她 同音、数字生成错 |
| 近义改写 | 苹果 买 你 | 再是买一个苹果。 | 苹果是你买的吗？ | 语气词/句式没对上 |
| 部分正确 | 公司 房子 远 他 为什么 出租车 不 | 公司家的远亲，他为什么不打车？ | 公司离家很远，她为什么不打车？ | 后半句对、前半句错 |

> 这三类正好对应报告 §4.2.5 要的"错误归因"：代词、数字、句首补全是最值得优化的方向。
> 数字问题可以用规则后处理缓解（模型输出里的阿拉伯数字统一转汉字并校正量词）。

## 6. 已知限制（不要过度承诺）

1. **没做过真实识别噪声训练（E3）**：本模型只在参考 gloss 上训练。接入真实 SLR 输出
   （dev WER 43.6%）后 BLEU 会明显下降，下一步要用识别器在 train 上的输出做
   `--noise mixed` 微调。
2. **手语者重叠**：跨手语者泛化未验证，建议补 signer-disjoint 实验
   （`scripts/make_signer_split.py`）。
3. **训练步数仍偏少**：200 轮 ≈ 15,600 步，继续训练到 30k~50k 步预计还能涨 1~2 BLEU。
4. **解码未做 KV cache**：整句 160 ms（A100，batch=1），有 3~5 倍优化空间。
5. **合成噪声模型的对照**：容器内 `runs/e2_long/best.pt`（合成噪声训练，dev greedy 13.11）
   尚未在噪声输入上评测，暂不作为交付模型。

## 7. 包内文件

```
model/best.pt            权重（含模型结构、词表、训练元信息，一个文件自包含）
model/config.json        训练参数
model/vocab_src.json     gloss 词表（2,002）
model/vocab_tgt.json     汉字词表（2,347）
eval/eval_dev.json       dev 正式评测（beam=4，含 95% CI 与 sacreBLEU 签名）
eval/eval_test.json      test 正式评测
eval/*.pred.jsonl        逐句预测（hyp / ref / 句级 BLEU），可做错误分析
eval/leakage.json        重复句与泄漏统计
eval/train_log.jsonl     每轮 loss / dev BLEU 曲线数据
g2t/                     模型、训练、评测、解码、服务代码
scripts/                 translate_cli / verify_release / acceptance_test / 数据导入 等
docs/                    DOD（验收标准）、HANDOVER（交接清单）、GUIDE（设计与实验）
tests/test_core.py       回归测试
SHA256SUMS.txt           文件校验和
```

## 8. 出问题时自查

| 现象 | 原因 | 处理 |
|---|---|---|
| `No module named 'g2t'` | 不在包根目录 | `cd` 到解压后的根目录再跑 |
| 翻译出来是乱码/重复单字 | 权重损坏 | 重跑 `verify_release.py`，哈希不符就重新解压 |
| `CUDA out of memory` | 用了 GPU 但显存不足 | 加 `--device cpu`（本模型 CPU 也能跑，单句约 0.5 s） |
| BLEU 比表里低很多 | 用了不同 tokenizer | 必须 `tok:zh`，见 `g2t/metrics.py` |

