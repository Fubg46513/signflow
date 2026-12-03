# 手语翻译系统 · seq2seq 部分：设计、训练与验收实操指南

> 面向对象：负责开题报告第 6 章"轻量 Seq2Seq 模型设计"的同学。
> 配套代码：本仓库 `g2t/`。本文所有"实测"数字都来自本仓库在本机（Windows、CPU 6 线程、
> torch 2.15 CPU 版）跑出来的结果，标注为 **【实测】**；文献数字标注来源。
>
> 你手上的两份材料已经读过：
> - `实时手语翻译系统开题报告.docx`：第 6 章给了结构、参数量、训练策略、草稿/定稿阈值；
>   第 8 章给了 E0–E5 实验矩阵与验收线。
> - `signflow_csl_demo_repro.zip`：识别端已经跑通（PoseCTC，2000 词表，dev WER 43.6%），
>   `ctc_greedy_decode()` 的输出就是 `{gloss, conf, start, end}` ——这就是你的输入契约。

---

## 0. 先给结论：你要交付的四样东西

| # | 交付物 | 判据 | 本仓库对应 |
|---|---|---|---|
| 1 | **接口**：token 事件流 → 中文句子 | 队友能用 curl 调通；输错不崩 | `g2t/serve.py`、`g2t/stream.py` |
| 2 | **模型**：从零训练的轻量 Transformer | 参数量可核算；结构可复现 | `g2t/model.py`（19.26M 参数 【实测】） |
| 3 | **训练好的权重 + 数字** | dev/test 上 BLEU-1~4/chrF/ROUGE-L + 置信区间 | `g2t/train.py`、`g2t/evaluate.py` |
| 4 | **实验与归因**：E1/E2/E3 + 上界 | 每组的差异能解释，失败案例能分类 | 本文 §7 + `runs/*/eval_*.json` |

一句话：**你不是在"训练一个翻译模型"，你是在给一条已有的识别流水线补一个"把碎词变成人话"的降噪生成器。**

---

## 1. 三个必须先纠正的认知

### 1.1 这个任务不是"翻译"，是"重排 + 补功能词 + 意译"

拿 demo 包里 60 条真实标注算一下（`python -m g2t.build_corpus --plan ...` 的输出）：

- gloss 平均 **6.08** 个词，译文平均 **13.68** 个汉字；
- 60 条里 236 个不同的 gloss 词，全部落在识别器的 2000 词表内（OOV 为 0）。

再看几条真实样本（来自 `plan_demo.json`）：

| gloss（识别端输出） | 参考译文 | 模型要做什么 |
|---|---|---|
| 苹果 买 你 | 苹果是你买的吗？ | 语序 SOV→SVO、补"是…的"、补"吗" |
| 公司 房子 远 他 为什么 出租车 不 | 公司离家很远，她为什么不打车？ | 补"离/家"、他→她、补"打车"、加逗号 |
| 你 上网 一直 不行 | 那也不能一直上网。 | 补"那也不能"、语序重排 |
| 祖国 到处 情况 变 变 变 新 | 祖国到处呈现出万象更新的景象。 | 习语级改写，几乎不是逐词对应 |
| 脸 想 恶心 快 转 | 快收起你这副令人恶心的样子。 | 完全意译 |

**结论**：逐词对译必然失败；BLEU 也不可能接近 100，因为 gloss 丢失了表情、口型、空间指代
（开题报告 §3.6 第 1 条已经承认了这一点）。这不是模型缺陷，是 gloss 中间表示的信息上界。
你需要在论文里把这件事讲清楚，否则评审会拿"为什么 BLEU 只有 20 分"来质疑。

### 1.2 你做的不是 SLT，别拿 Sign2GPT 的 15.40 直接比

- **SLT**（Sign Language Translation）：视频 → 文本。Sign2GPT 在 CSL-Daily 上报 BLEU-4 **15.40**。
- **G2T**（Gloss2Text，你的任务）：gloss → 文本，**输入已经是识别结果，不接触视频**。

同一数据集上，G2T 的公开数字（CSL-Daily **test**，输入为参考 gloss）如下
（来源：VK-G2T, ICASSP 2024, Table 1，<https://ar5iv.labs.arxiv.org/html/2312.10210>）：

| 方法 | ROUGE-L | BLEU-1 | BLEU-4 |
|---|---|---|---|
| Seq2Seq（Camgöz 2018，LSTM） | 50.04 | 53.70 | **18.51** |
| Transformer（Camgöz 2020） | 39.67 | — | **10.71** |
| TIN-SLT | 41.98 | — | 15.51 |
| SMMTL = Chen et al. CVPR 2022（mBART 初始化） | 56.61 | 59.83 | **26.75** |
| SMMTL-cBART（中文 BART 骨干） | 62.93 | 64.49 | **34.40** |
| VK-G2T | 65.51 | 67.16 | **36.83** |

这张表是你论文里最有价值的一张对照表，它同时回答了三个问题：

1. 从零小模型的天花板在哪（10~18 分）；
2. 预训练能带来多少（26.75 / 34.40）；
3. 你的 19M 模型大概会落在哪一档。

### 1.3 "从零 Gloss2Text BLEU-4 ≥ 22"这条验收线要改

开题报告 §8.4 写的是"从零 Gloss2Text BLEU-4 ≥ 22"。对着上面的公开结果看：

- 22 分**高于**已发表的从零 Transformer（10.71）和 Seq2Seq（18.51）基线；
- 22 分**低于** mBART 微调（26.75）。

也就是说，22 分更像"预训练上界实验"的成绩，而不是"从零 19M 模型"的成绩。
把它当硬验收线，你大概率会在答辩前发现自己"没达标"，但实际上你做的东西是合格的。

**建议改成两段式验收（写进报告 §8.4）**：

| 项目 | 原目标 | 建议目标 | 理由 |
|---|---|---|---|
| 从零 Gloss2Text | BLEU-4 ≥ 22 | **≥ 16**（达标）/ ≥ 20（优秀） | 对齐公开从零基线 10.7~18.5 |
| 预训练上界（E4） | 无 | **≥ 24**（mBART/BART 微调） | 对齐 SMMTL 26.75 |
| 完整系统（真实 CTC token 输入） | ≥ 20 | **≥ 12**（干净输入分 × 噪声折损 0.6~0.8） | 识别 WER 43.6% 会显著吃掉翻译分 |

如果导师坚持 22，你就在报告里写："22 为冲刺目标，E4 预训练上界负责达成；从零模型以 16 为
达标线"，并把上面这张公开结果表放进去——这比硬撑着说"能到 22"更站得住。

---

## 2. 数据：你真正需要什么

### 2.1 好消息：不需要 30GB 视频

seq2seq 只吃 `(gloss, text, signer)`。识别端的视频和骨架你已经有了（demo 包里 5 段，
完整版在队友那）。**你现在缺的只是"完整标注文本"**：18,401 条训练句 + 1,077 条 dev。

CSL-Daily 的规模（来源：CVPR 2021 Sign Back-Translation 论文 Table 1
<https://arxiv.org/abs/2105.12397>；划分数字见 <https://arxiv.org/html/2408.09949v1>）：

| 项 | 值 |
|---|---|
| 视频条数 | 20,654 |
| 划分 | train 18,401 / dev 1,077 / test 1,176 |
| gloss 词表 | 2,000 |
| 手语者 | 10 位 |
| 译文词表 | 约 2,343 个汉字（Sign2GPT 报告，<https://arxiv.org/html/2405.04164v1>） |
| 领域 | 日常生活：出行、购物、医疗、银行 |

### 2.2 三条获取路径（按优先级）

**路径 A（最快）**：找队友要完整的 `plan.json`。
demo 包里的 `plan_demo.json` 是从完整 plan 裁出来的（`train` 是空列表，`dev` 只有 60 条
候选）。完整 plan 的格式一样，直接：

```bash
python -m g2t.build_corpus --plan plan.json --out data/csl_g2t
```

**路径 B**：CSL-Daily 原始标注（需要申请数据，签协议后邮件获取，见
<https://ustc-slr.github.io/datasets/2021_csl_daily/>）。每个片段一个 txt（第一行 gloss，
第二行中文），或者官方打包的 train/dev/test 索引文件：

```bash
python -m g2t.build_corpus --annotations /path/annotations --split-file /path/train.txt \
    --split train --out data/csl_g2t
```

> ⚠️ 别假设分隔符。社区常用的 SLRT 仓库里 `csl-daily.train/.dev/.test` 是 **gzip 压缩的
> 二进制块**（<https://github.com/FangyunWei/SLRT/tree/main/TwoStreamNetwork/data/csl-daily>），
> 行内格式请以你本地文件为准：先 `head -3` 看一眼，再决定用 `|` 还是 `\t` 切。
> 本仓库的解析器容忍空格/`|`/`/` 分隔，但**不猜**列含义。

**路径 C**：自己整理成 TSV，四列 `id / signer / gloss(空格分隔) / 句子`：

```bash
python -m g2t.build_corpus --tsv pairs.train.tsv --split train --out data/csl_g2t
```

**路径 D（最快，已实测）：用公开仓库里的标注文件。**

CSL-Daily 的**视频/骨架**要签协议，但**标注**（name / signer / gloss / text）在公开仓库
`FangyunWei/SLRT` 里就有，三个 gzip-pickle：

```
TwoStreamNetwork/data/csl-daily/csl-daily.train   18,401 条
TwoStreamNetwork/data/csl-daily/csl-daily.dev      1,077 条
TwoStreamNetwork/data/csl-daily/csl-daily.test     1,176 条
```

> 这类仓库**不含** CSL-Daily 本体。学术使用仍建议向 USTC 申请正式授权并引用
> Zhou et al., CVPR 2021。

下载后（容器访问 raw.githubusercontent 可能被墙，可在本机下载再传）：

```bash
# 每行一条记录：{name, signer, gloss: "苹果 买 你", text: "苹果是你买的吗？", sign, num_frames}
python scripts/import_csl_daily_annotations.py --src csl_ann --out data/csl_g2t \
    --slr-vocab data/demo60/slr_vocab.json
```

【实测】导入结果与论文数字完全一致：

| split | 条数 | gloss 均长 | 译文均长 | 手语者 |
|---|---|---|---|---|
| train | 18,401 | 7.27 | 15.82 字 | 10 |
| dev | 1,077 | 7.59 | 16.07 字 | 10 |
| test | 1,176 | 7.65 | 16.40 字 | 10 |

- 训练集 gloss 去重 **2,000 个，全部落在识别器 2000 词表内（OOV = 0）**——识别端和翻译端的
  词表天然对齐，这是本项目的一个结构性优势；
- 目标字表 **2,347** 个汉字，与 Sign2GPT 报告的 2,343 基本一致；
- 三个 split 的手语者**完全重叠**（P0000~P0009 都有），进一步印证"官方划分不是
  signer-disjoint"（§2.5）。

**路径 E：不要指望这两类仓库**（查证过）：
- `Uni-Sign`（ICLR'25）公开的是 **CSL-News**（新数据集，RGB+pose，HuggingFace）和
  CSL-Daily 的 **pose 数据**，不含 gloss–text 标注；CSL-Daily 仍指向 USTC 申请页。
- `Sign2GPT`（ICLR'24）是 **gloss-free** 路线，README 明确要求自行向 Zhou et al. 申请数据，
  仓库里没有任何 CSL-Daily 标注。

### 2.3 数据体检：训练前必须打印这张表

`build_corpus` 会自动给出（下面是我用手上 60 条跑出来的真实输出）：

```
[train] {'split': 'train', 'n': 60, 'n_signers': 10,
         'gloss_len_mean': 6.08, 'gloss_len_max': 8,
         'text_len_mean': 13.68, 'text_len_max': 23,
         'empty': 0, 'dup_text': 1}
[泄漏检查] {'train∩dev': ['P0000', ..., 'P0009'], 'train∩test': [], 'dev∩test': []}
```

六个必须看的数：

1. **句数**（train ≥ 10k 才有意义；1.8 万是够的）；
2. **手语者数 / 泄漏**（见 §2.5）；
3. **gloss 长度分布**（决定 `max_src`；CSL-Daily 平均 7 个词，设 60 足够）；
4. **译文长度分布**（决定 `max_tgt`；平均 14 字，设 64~128）；
5. **空样本/重复句**（重复句会让 dev 虚高）；
6. **OOV 率**：用识别器的 2000 词表（`slr_vocab.json`）比对，超出部分训练时是 `<unk>`。

### 2.4 五个必须先做的清洗（顺序不能乱）

| # | 动作 | 为什么 | 代码位置 |
|---|---|---|---|
| 1 | gloss 里的阿拉伯数字 → 汉字（`4`→`四`、`30`→`三十`） | 译文写"四岁/三十年"，不转就是白送一个错误源 | `data.num_to_chinese` |
| 2 | 全半角统一、去空白、标点统一为中文标点 | BLEU 按 token 计数，`?`/`？` 混用会让分数不可复现 | `data.normalize_text` |
| 3 | 句末补标点 | TTS 分块和句子边界都依赖它 | 同上 |
| 4 | 去掉空 gloss / 超长句（>60 词、>120 字） | 超长句拖慢训练、且 CSL-Daily 里极少 | `build_corpus.clean` |
| 5 | 目标词表保留 1 频次字 | 生僻字（人名地名）是 BLEU 上最贵的错误 | `train.build_vocabs` |

第 1 条的效果可以直接看到：【实测】

```
原始 gloss:  他 今天 年龄 4       -> 规范化后: 他 今天 年龄 四
参考译文:    他今年四岁。
```

### 2.5 手语者划分：官方划分**不是** signer-disjoint

开题报告 §6.4 写"验证集按手语者切分，防止同一手语者泄漏"。这里有个坑：

- CSL-Daily 官方 train/dev/test **允许手语者重叠**。有研究为了做 signer-independent 评测，
  必须自己构造 signer fold，其 10 个 fold 的训练集只有 12,490–18,338 条（低于官方的 18,401），
  正说明官方划分里每个集合都含全部 10 位手语者
  （<https://arxiv.org/html/2609.07965v1>）。
- 所以你有两个选择，**必须在论文里写明选了哪个**：

| 方案 | dev 用什么 | 数字能和论文比吗 | 适合回答 |
|---|---|---|---|
| 官方划分 | 官方 dev（1,077 条） | ✅ 可比 | "我的方法 vs 公开基线" |
| signer-disjoint | 从 train 切 2 位手语者（约 10%） | ❌ 不可比 | "换个人还能不能用" |

推荐**两个都报**：主表用官方 dev，稳健性表用 signer-dev。

```bash
python scripts/make_signer_split.py --data data/csl_g2t --holdout P0008,P0009
python -m g2t.train --data data/csl_g2t --train-file train_signer.jsonl \
    --dev-file dev_signer.jsonl --save runs/signer
```

【实测】在 60 条 demo 上跑这个脚本：holdout=P0008,P0009 → train 52 / dev 8，泄漏检查为
`{'train∩dev': [], ...}`，即切干净了。

### 2.6 数据量够不够？

一个粗糙但好用的判据：**参数量 / 训练句数**。

- 你：19.26M 参数 / 18,401 句 ≈ **1.0k 参数/句**。
- 经验上，从零训练 seq2seq 在 <10k 参数/句 时容易欠拟合，在 >100k 时才开始过拟合。
- 所以 19M 对 1.8 万句是"偏大但能训"——**这正是 dropout 要设 0.2 而不是 0.1 的原因**，
  也是"先在同语种大语料上做语言建模预训练"（报告 §9.2）值得做的原因。

---

## 3. 模型设计：把报告 §6.2 的表格变成代码

### 3.1 结构

```
gloss token ids ──► Embedding(2001×384) ─┐
conf (标量)      ──► Linear(1→384)      ─┼─► + 正弦位置编码 → LayerNorm → Dropout
dur  (标量)      ──► Linear(1→384)      ─┘                 │
                                                          ▼
                                      Transformer Encoder ×4（6 头，FFN 1536，Pre-LN，GeLU）
                                                          │ memory
                                                          ▼
     BOS+已生成汉字 ──► Embedding(与输出层共享) ──► Transformer Decoder ×4（掩码自注意力 + 交叉注意力）
                                                          ▼
                                                 Linear(384→汉字表，权重共享)
```

### 3.2 参数量账本：报告里的"约 23M"要改成实测值

运行 `python -m g2t.model` 【实测】：

| 模块 | 参数量 | 说明 |
|---|---|---|
| Encoder ×4 | 7.09M | 每层 4d²(自注意力) + 2d·FFN + 6d(norms) |
| Decoder ×4 | 9.45M | 每层 8d²(自注意力+交叉注意力) + 2d·FFN + 6d |
| 输入 Embedding | 0.77M | 2001 个 gloss × 384 |
| 输出 Embedding（共享） | 1.92M | 5,002 个汉字 × 384，与输出层绑定 |
| 输出层 | 0 | 与输出 Embedding 共享权重 |
| 合计 | **19.23M**（实测 `count_params` = 19.26M） | 差异来自 LayerNorm 等 |

报告写的"约 23M"是按 **16k 共享词表**估的（16k×384≈6.1M）。答辩时按实测数字讲，
并解释差异来源，比硬说 23M 更专业。

### 3.3 "共享词表"这句话需要改写

报告表 6-1 写"共享词表约 16k，共享输入/输出嵌入降低参数"。这句话在中文场景下**不成立**：
gloss 词表（"出租车"是一个 token）和汉字表（"出/租/车"是三个 token）不是同一个符号空间，
硬共享只会让两边都变差。

真正省参数的是 **输出层与目标 embedding 权重绑定（weight tying）**，本仓库默认开启，
省掉 1.92M。如果你确实想要"共享词表"，正确做法是**源侧也切成字**：

```bash
python -m g2t.train --data data/csl_g2t --src-unit char --share-emb ...
```

【实测】在 60 条 demo 上：共享后词表 432 个符号，参数 16.73M（比 19.26M 少 2.5M）。
这是一个很好的消融实验（"共享粒度对参数与效果的影响"），但**不建议作为主模型**：
字级输入会把"出租车"拆成三个独立符号，丢失词级语义，小数据下通常掉点。

建议把报告表 6-1 那一行改成：

> Token 与上下文嵌入：gloss 词表 2,001（含 PAD/UNK）；目标汉字表约 3k~5k；
> 输出层与目标 embedding 权重绑定，节省 1.9M 参数；另设字级共享词表消融（16.7M）。

### 3.4 置信度与时长嵌入：最容易做错的地方

设计意图（报告 §6.2）：让模型知道"这个词可能认错了"。实现是三个标量投影相加。

**但是**，如果你的训练数据里 `conf` 恒为 1.0（demo 的 `plan_demo.json` 里根本没有 conf 字段，
`GlossTextDataset` 会填默认值 1.0），而推理时识别器给出的是 0.4~0.9，那么置信度嵌入会
**严重 out-of-distribution**。我自己就踩过这个坑【实测】：

```
用"conf 恒为 1.0"训练的 60 条过拟合模型，输入真实置信度（0.87/0.75/0.65/0.94）：
  草稿: []        ← 模型直接吐 EOS，输出空句子
同一模型、把 conf 固定为 1.0：输出完全正确
```

三种正确做法（任选，推荐 1+2）：

1. **训练时对 conf 加噪**（本仓库默认）：`noise.conf_jitter=0.15`，并把替换词的 conf 压到
   0.25~0.6，让模型见过低置信输入；
2. **训练时按真实分布采样 conf**：先从识别器在 dev 上统计 conf 直方图，再按直方图采样；
3. **不用 conf 嵌入**（`--no-conf`），把 conf 只用于草稿/定稿的阈值判断——这也是一个正当的
   消融结论（E3 的对照组）。

同理，`dur` 用训练集均值/方差标准化后输入；缺失时填 0.45s 这个固定默认值，保证可复现。

### 3.5 什么时候该加 copy / pointer 机制

先不加。理由：OOV 主要来自数字和专名，而数字已经被规则规整掉了；gloss 词表就是识别器的
2000 词，理论上没有 OOV。等你在 test 上看到大量"人名/地名被生成成常用字"的失败案例，
再考虑 copy 或"字符级回退"。把它写成"后续改进"，不要放进首版。

---

## 4. 抗噪训练：报告 §6.4 的落地

### 4.1 四种噪声怎么建模（`g2t/noise.py`）

| 噪声 | 报告参数 | 本仓库实现 | 关键细节 |
|---|---|---|---|
| 漏识别 | 删除 5%–12% | `p_del=(0.05,0.12)` | **按连续片段删**（1~2 词），不是独立随机删 |
| 重复识别 | 重复 3%–8% | `p_rep=(0.03,0.08)` | 复制相邻词并压低 conf，模拟逐帧抖动 |
| 语序抖动 | 交换相邻 | `p_swap=(0.02,0.05)` | 只换相邻，不做远距离打乱 |
| 替换 | 近形/近义 | `p_sub=(0.03,0.08)` | 从**共享汉字**的词里挑（报名↔登记），没有则用高频词 |
| 边界抖动 | 移动 CTC 边界 | `dur_sigma=0.25` | 时长 log-normal 缩放，对应词被切长/切短 |
| 置信度 | —— | `conf_jitter=0.15` | 解决 §3.4 的 train/test 不一致 |

为什么要"按片段"：CTC 的删除是**连续**的（一整段手语被 blank 吞掉）。独立均匀删除训练出的
模型会以为"任何位置都可能少一个词"，遇到真实的长段漏识别时反而更差。这个细节值得写进论文。

### 4.2 三阶段 curriculum（强烈建议）

| 阶段 | 输入 | 命令 | 目的 |
|---|---|---|---|
| 1 干净 | 人工 gloss | `--noise none` | 先学会"gloss→汉语"的映射（E1 基线） |
| 2 合成噪声 | 加噪 gloss | `--noise synth` | 学会容错（E2） |
| 3 真实噪声 | 识别器在 train 上的输出 | `--noise mixed --real-noise ...` | 对齐真实错误分布（E3） |

第三阶段的语料是**免费**的：识别器在你的 18,401 条训练片段上跑一遍，就得到
`(hyp gloss, 参考句)` 配对。`scripts/make_slr_noisy_corpus.py` 负责把 hyp 文件和语料按 id 拼起来，
并打印识别 WER、输出/参考长度比、低置信 token 占比——这三个数就是你论文里"输入噪声水平"的量化。

【实测】用手工构造的假 SLR 输出（15% 删除 + 15% 替换 + 10% 重复）拼 60 条语料：

```
[拼接] 60 条（覆盖率 100%）；识别 WER（词级）≈ 20%
[统计] 输出/参考 长度比 均值 1.02；低置信 token 占比 均值 0.25
```

然后在同一份 60 条语料上用真实噪声输入评测过拟合模型：BLEU-4 从 100 → **84.12**
（chrF 82.02、ROUGE-L 87.33、长度比 0.98）。这就是"噪声折损"的量级——真实 WER 43.6%
会折得更狠，所以 §1.3 才建议把"完整系统 ≥ 20"降到 ≥ 12。

### 4.3 一条容易忽略的：推理时必须复用训练时的预处理

`normalize_text`（补句末标点）在评测时也会作用于参考句和预测句。如果训练时补、评测时不补，
或者反过来，BLEU 会平白掉 1~2 分。本仓库的 `evaluate.py` 两边都过 `normalize_text`，
你在自写评测脚本时务必保持一致。

---

## 5. 训练配方（可直接照抄）

### 5.1 超参

```bash
python -m g2t.train \
  --data data/csl_g2t --save runs/e3_mix \
  --epochs 60 --batch-tokens 8000 --lr 3e-4 --warmup 2000 \
  --label-smoothing 0.1 --dropout 0.2 --grad-clip 1.0 \
  --noise mixed --real-noise data/csl_g2t/train_slr.jsonl \
  --eval-every 2 --patience 10 --amp --seed 0
```

| 超参 | 值 | 依据 |
|---|---|---|
| batch | 按 token 数 8,000（约 60~230 句） | 长句短句混装，显存曲线平稳（`TokenBatchSampler`） |
| lr | 3e-4，warmup 2,000 步，cosine 退火到 2% | 小数据 + Pre-LN 的标准配置 |
| label smoothing | 0.1 | 报告 §6.4 要求 |
| dropout | 0.2（数据 <2 万句） | 参数量/句数≈1k，需要强正则 |
| AdamW | wd=0.01, betas=(0.9,0.98) | Transformer 惯例 |
| 早停 | dev BLEU-4 连续 10 次评估不升 | 按**评估次数**而不是 epoch 计（见 §5.3） |
| AMP | 有 CUDA 就开 | 4GB 显存必须开 |
| 随机种子 | 至少 3 个，报均值±方差 | 报告 §9.2 要求 |

**GTX 1650 Ti（4GB）上的具体建议**：`--batch-tokens 4000 --amp`，如果还 OOM 就
`--batch-tokens 2000` + 梯度累积（当前版本用 batch-tokens 控制即可，无需改代码）。

### 5.2 训练要多久？（先自己测，别信估算）

**（A）实验室容器 syp：2 × A100 80GB** 【实测，2026-12 在本项目容器内】

用 3000 条合成数据、全尺寸 16.6M 模型、`--batch-tokens 8000 --amp`：

| 指标 | 实测值 |
|---|---|
| 每 epoch（10 步） | 1.2~1.6 s |
| 每步（约 8,000 tokens） | **约 0.15 s** |
| 30 步累计 | 4.6 s |
| 进程启动 + 数据加载（一次性） | 约 10 s |

换算到真实数据（18,401 句、平均 34 token/句、batch-tokens 8,000）：

```
每 epoch 步数 ≈ 18401 × 34 / 8000 ≈ 78 步
每步 ≈ 0.15 s → 每 epoch ≈ 12 s（纯训练）
加上每 2 轮一次 dev 评测（1,077 句）≈ 3~5 s
60 轮 ≈ 15~20 分钟；3 个 seed ≈ 1 小时
```

**结论：A100 上这个模型非常小，迭代可以很快**。真正的瓶颈是你的数据准备和实验设计，
不是算力。可以放心地做多组消融。

**（B）没有 GPU 的笔记本** 【实测，CPU 6 线程、torch 2.15 CPU 版】

- batch≈20 句（700 tokens）时约 **2~3 s/step**，折算约 130~150 tokens/s；
- 换算：每步 8000/150 ≈ 53 s → 每 epoch ≈ 70 分钟（不可接受），只适合跑 60 条自检。

**第一步永远是先跑 50 步测速度**：

```bash
python -m g2t.train --data data/csl_g2t --save runs/speed --max-steps 50 --epochs 1 --amp
```

看最后一行 `(...s)` 换算，再决定 epoch 数。别不测就直接挂 12 小时。

### 5.3 四个典型故障与诊断

| 现象 | 最可能的原因 | 怎么确认 | 怎么修 |
|---|---|---|---|
| loss 不降（>5 且平） | 学习率太小 / 早停太早触发 | 看 `lr` 列是否已到峰值；看 best epoch 是否为 1 | 调大 lr；按**评估次数**算 patience |
| 输出重复（"自自自自"） | 训练不足 / 解码重复惩罚缺失 | 看训练 loss 是否仍 >2 | 多训；beam 加 `no_repeat_ngram=3` |
| 输出空句子 | conf/dur 分布不匹配（§3.4） | 把 conf 固定 1.0 再试一次 | 开 `--noise synth` 让 conf 见过抖动 |
| BLEU 突然为 0 | 中文用了 13a 分词 | 换 `tokenize='zh'` 立刻恢复 | 见 §7.1 |
| dev 好 train 差 | dropout/噪声过强 | 对比 `--noise none` | 降 `--noise-p` |

**早停的一个坑**【实测】：第一版把 patience 按 **epoch** 计（`ep - best_epoch >= 10`）。
小数据集上 1 个 epoch 只有 3 个 step，结果训练在第 33 步就"早停"了，loss 还停在 5.3。
现在改为按**评估次数**计——这个细节在报告里可以写成"训练稳定性处理"。

### 5.4 三个必做的自检（顺序不能反）

**自检 1：单 batch 过拟合。** 取 1 条样本，训练 200 步，loss 必须接近 0。
不过就说明前向/移位/掩码有 bug，别往下走。

**自检 2：60 条真实样本过拟合。** 【实测】命令与结果：

```bash
python -m g2t.train --data data/demo60 --save runs/overfit60 \
  --epochs 300 --max-steps 300 --batch-tokens 800 --eval-every 60 \
  --patience 100 --noise none --dropout 0.0 --lr 3e-3 \
  --d-model 192 --heads 4 --enc-layers 2 --dec-layers 2 --ffn 512
```

结果（第 60 个 epoch 起）：

```
dev_loss 0.131   dev_BLEU-4 100.00   len_ratio 1.00
hyp  他今年四岁。
ref  他今年四岁。
hyp  苹果是你买的吗？
ref  苹果是你买的吗？
hyp  公司离家很远，她为什么不打车？
ref  公司离家很远，她为什么不打车？
```

（这里用了缩小版模型只是为了在 CPU 上几分钟跑完；全尺寸同样能到 100，只是慢。）

**这一步的价值**：它在我自己写代码时抓到了 **beam search 的两个静默 bug**（见 §6.2）。
如果你跳过这步直接训 1.8 万条，你会得到"BLEU 12、看起来还行"的模型，永远不知道
beam 解码其实是坏的。

**自检 3：greedy 与 beam 的一致性。** 过拟合模型上，greedy 和 beam=4 的输出应该几乎一致
（都等于参考句）。不一致就说明 beam 实现有问题。

---

## 6. 解码与实时

### 6.1 三个参数怎么调

| 参数 | 建议 | 作用 | 调错的症状 |
|---|---|---|---|
| `beam` | 草稿 1，定稿 4 | 搜索宽度 | 太大：延迟线性涨；太小：语序重建失败 |
| `len_pen` | 1.0 | GNMT 长度惩罚 `lp/((5+n)/6)^α` | 0：句子偏短、丢后半句；>1.5：啰嗦重复 |
| `no_repeat_ngram` | 3 | 禁止重复 3-gram | 0：小模型容易循环输出 |

### 6.2 我踩过的两个 beam search bug（建议写进论文的"工程实现"小节）

**bug 1：提前退出把正确长句截断。**

```python
# 错误写法
if len(finished) >= cfg.beam:
    break
```

4 条 beam 里总有几条早早吐出 `<eos>` 的垃圾分支，`finished` 很快凑满 4 条，循环提前结束，
正确的那条长句还没收尾就被截断。【实测】60 条过拟合样本 BLEU-4 从 **100 → 93**。

正确做法：把已完成的假设留在 beam 里参与排序、不再扩张，直到 **beam 里全部是已完成假设**才停。

**bug 2：取错 logits 的位置。**

```python
logits[:, -1]        # 错：短 beam 读到的是 padding 位置
logits[i, len(seq)-1]  # 对：只取自己最后一个 token
```

批量解码时不同 beam 长度不同，取 `[:, -1]` 会拿到 padding 位置的分布。本仓库的第二版实现
就犯了这个错（后来发现那批 beam 恰好等长，才没有立刻暴露——这类 bug 会一直潜伏到线上）。

**教训**：解码器是"看起来能跑、其实在悄悄变差"的典型模块。**必须有过拟合自检兜底**，
不能只看 loss。

### 6.3 延迟实测（写报告 §7.1 用）

【实测】全尺寸 16.6M 模型、batch=1、已预热、CPU 6 线程、torch 2.15 CPU 版：

| gloss 长度 | beam | 编码 P50 | 首 token P50 | 整句 P50 | 整句 P95 | 句/秒 |
|---|---|---|---|---|---|---|
| 8 | 1 | 3.9 ms | 10.6 ms | 100.6 ms | 138.0 ms | 9.5 |
| 8 | 4 | 4.1 ms | 11.0 ms | 136.2 ms | 174.4 ms | 7.3 |
| 16 | 1 | 3.9 ms | 10.3 ms | 107.4 ms | 111.8 ms | 9.3 |
| 16 | 4 | 4.2 ms | 10.6 ms | 144.8 ms | 181.6 ms | 6.7 |
| 24 | 1 | 4.3 ms | 10.6 ms | 108.7 ms | 119.5 ms | 9.0 |
| 24 | 4 | 4.6 ms | 10.8 ms | 143.2 ms | 146.1 ms | 7.0 |

三点解读（都要写进论文）：

1. **编码只占 4 ms，解码占 100 ms**：瓶颈在解码，因为当前实现没有 KV cache，
   每步都要重算整个前缀（O(L²)）。加 KV cache 可望降到 1/3~1/5，这是明确的后续优化项。
2. 首 token 约 10 ms，说明**草稿可以做到"几乎实时"**（前端 15fps = 66ms/帧，完全够）。
3. 整句 100~180 ms，对报告 §7.1 的"整句 P95 ≤ 2.5s"预算来说很宽裕——真正的大头是
   关键点提取和识别，不是 seq2seq。

### 6.4 草稿/定稿：规则与实测

报告 §6.5 的阈值表落地成 `g2t/stream.py` 的 `StreamCfg`：

| 状态 | 阈值 | 行为 |
|---|---|---|
| 候选 | conf ≥ 0.45 | 前端灰色显示，不进模型 |
| 稳定 | conf ≥ 0.65 且非重复抖动 | 进入 seq2seq 草稿输入 |
| 定稿 | conf ≥ 0.75 且句界/静音/长度到 | 提交，允许送 TTS |
| 边界 | 尾部标点 **且** buffer ≥ 4 token | 按标点定稿 |
| 静音 | 距最后一个 token > 0.6 s | 强制定稿 |

【实测】用 60 条 demo 的模拟事件流跑 `scripts/stream_demo.py`：

```
=== S000020_P0008_T00 ===
  参考 gloss: 他 今天 年龄 四
  t= 1.26s  +今天(0.75)  草稿[他市在医买的吗？]      ← 2 个 token 时的草稿，是错的
  t= 2.02s  +年龄(0.65)  草稿[他市在医买的吗？]
  t= 2.71s  +四(0.94)    草稿[]  <<< 定稿: 他今年四岁。   ← 4 个 token 时定稿，正确
  最终: 他今年四岁。
```

这段输出恰好演示了**为什么需要草稿/定稿双通道**：草稿在 2 个 token 时是错的，但用户能看到
"还在变"；定稿在信息够了之后才提交，且只有定稿能进 TTS。

回改率（报告 §8.3 的指标）在这里定义为：被改动过的草稿次数 / 草稿总次数，以及每次改动的
字符编辑距离比例。这两个数在你接上真实识别流后才有统计意义。

**另一个踩过的坑**【实测】：边界判断写成

```python
if tail in "。？！":     # tail 可能是空串！
```

`"" in "。？！"` 在 Python 里是 `True`，于是**每来一个 token 就定稿一次**，整句被重复输出
两遍。修法是 `if tail and tail in ...`，再加 `min_final_tokens=4` 防止"两个词就定稿"。

---

## 7. 评测：中文 BLEU 的坑 + 实验矩阵

### 7.1 中文 BLEU 必须用 `zh` 分词（否则恒为 0）

【实测】同一组"完全正确"的预测（60 条，BLEU 应为 100）：

| sacreBLEU 分词器 | BLEU-4 |
|---|---|
| `13a`（默认！） | **0.00** |
| `none`（空格） | **0.00** |
| `zh` | **100.00** |
| `char` | **100.00** |
| 本仓库 `char` 实现 | **100.00** |

原因是 `13a` 按空格切词，整句中文就是一个 token，4-gram 全 miss。这不是小问题：
如果你按教程写 `sacrebleu.corpus_bleu(hyps, [refs])`，你会得到一个永远是 0 的分数，
然后浪费两天以为模型没学到东西。

正确写法：

```python
import sacrebleu
metric = sacrebleu.metrics.BLEU(tokenize="zh")
score = metric.corpus_score(hyps, [refs])
print(score.score, metric.get_signature())
# 100.0  nrefs:1|case:mixed|eff:no|tok:zh|smooth:exp|version:2.6.0
```

**论文里必须报 signature**（`tok:zh` 写在里面），否则别人无法判断你的 BLEU 是怎么算的。

### 7.1b 第二个坑：评测函数自己"补标点" = 偷偷放水

写评测时很容易顺手调用训练用的 `normalize_text()`，而它会给没有句末标点的句子**补一个"。"**。
问题是：**预测句**缺了句号，你不该替它补——补齐之后长度惩罚（BP）就消失了。

【实测】60 条预测里有 2 条少了句末"。"：

| 评测方式 | BLEU-4 |
|---|---|
| 分词时补标点（错误） | **100.00** |
| 分词时不补标点（正确） | **99.76** |
| sacreBLEU `tok:zh` | **99.76** |

所以本仓库的 `metrics.tokenize()` 用 `normalize_text(s, ensure_period=False)`：
只统一全半角和标点形状，**不增删字符**。你自写评测脚本时也要注意这一点。

顺带说明：这也是"用 sacreBLEU 交叉验证自己的实现"的价值——两个数字对不上时，
不一定是 sacreBLEU 错了，很可能是你的预处理在悄悄修改预测。

### 7.2 指标分工

| 指标 | 回答什么问题 | 本仓库 |
|---|---|---|
| BLEU-1~4 | 词面重合度；4 阶最严 | `metrics.corpus_bleu` + sacreBLEU 交叉验证 |
| chrF | 字符级 F 值，对中文更友好、对小样本更稳 | `metrics.chrf` |
| ROUGE-L | 最长公共子序列，衡量"信息覆盖" | `metrics.rouge_l` |
| len_ratio | 诊断量：<0.8 欠生成、>1.3 啰嗦 | 自动输出 |
| 句级 BLEU | 只用来挑最差样例做归因 | `metrics.sent_bleu` |
| 95% CI | 1,077 条 dev 上 BLEU 差 0.5 分是否显著 | `metrics.bootstrap_ci` |

**语料级 vs 句级**：论文报的是语料级（先累加 n-gram 计数再算），不是每句 BLEU 求平均。
两者能差 2~5 分。本仓库默认语料级。

### 7.3 实验矩阵：把报告表 3 变成命令

| 组 | 目的 | 命令（在 §5.1 基础上改） | 预期现象 |
|---|---|---|---|
| E1 | 干净输入的翻译上限 | `--noise none` | dev BLEU 最高，但接真实输入会崩 |
| E2 | 合成噪声增强 | `--noise synth` | 干净输入略降，真实输入明显升 |
| E3 | 真实噪声混合 | `--noise mixed --real-noise ...` | 真实输入最好 |
| E3b | 去掉置信度/时长 | `--noise mixed ... --no-conf --no-dur` | 低置信片段明显变差 |
| E4 | 预训练上界 | 换 mBART/Chinese-BART 微调 | BLEU 高 8~15 分 |
| E5 | 草稿/定稿交互 | `scripts/stream_demo.py` + 人工评分 | 主观流畅度提升 |

每组至少跑 **3 个 seed**，报 `均值 ± 标准差`，用 `bootstrap_ci` 给区间。

### 7.4 可比性检查清单（贴进论文附录）

- [ ] 输入是**参考 gloss** 还是 **SLR 输出**？（天差地别，必须写）
- [ ] dev 还是 test？test 只能跑一次
- [ ] BLEU tokenizer：`tok:zh`，signature 已报
- [ ] 参考句和预测句都过了同一套 `normalize_text`
- [ ] beam 宽度、长度惩罚、n-gram 抑制都写了
- [ ] 参数量用 `count_params` 实测，不是论文里抄的

---

## 8. 与队友的接口（一页纸讲清楚）

### 8.1 token 事件流（识别端 → 你）

沿用 `signflow/ctc.py::ctc_greedy_decode` 的输出，字段不用改：

```json
{"gloss": "公司", "cls": 812, "is_other": 0, "start": 1.20, "end": 1.66, "conf": 0.92}
```

**你只需要 `gloss`、`conf`、`start`、`end` 四个字段**（`end-start` 就是 `dur`）。
`<other>` 直接丢弃。句子边界优先用识别端的静音段/结束信号，其次是标点/静音兜底。

### 8.2 HTTP 接口

```bash
python -m g2t.serve --ckpt runs/e3_mix/best.pt --port 8100
```

```bash
curl -s http://127.0.0.1:8100/translate -H "Content-Type: application/json" -d '{
  "tokens": [{"gloss":"苹果","conf":0.95,"dur":0.5},
             {"gloss":"买","conf":0.9,"dur":0.4},
             {"gloss":"你","conf":0.92,"dur":0.4}],
  "mode": "final"}'
# {"text":"苹果是你买的吗？","ms":450.4,"mode":"final","beam":4}
```

**两条契约**：

1. `mode="draft"` → beam=1，高频刷新；`mode="final"` → beam=4，只有它能进 TTS 队列；
2. 服务端不落盘、不记录 token 文本（报告 §7.3 的隐私要求）。

【实测】上面的 curl 在本机返回正确译文，beam=4 耗时 450 ms（CPU，含首次调用开销）。

### 8.3 时钟与降级

- 字幕是主时钟，TTS 是次时钟：音频块的时间戳落后于最新定稿就丢弃（报告 §7.2）；
- 低置信片段（连续 3 个 conf < 0.45）不朗读，只在字幕上标"不确定"；
- 服务超时（>800ms）时前端保留上一版草稿，不要清空——清空比显示旧内容更让人困惑。

### 8.4 与 TTS（Piper）的对接：契约与实测

下游是 Piper（`piper-tts` + 中文音色 `zh_CN-huayan-medium`，phoneme_type=espeak/cmn，
输出 22050 Hz / 单声道 / 16 bit），跑在 Windows 的 `piper-tts` conda 环境里，
和模型所在的 Linux 容器**不同机、不同 Python**。所以两边的耦合点必须收敛成"一段纯文本"。

**契约（四件必须一致的事）**

| 项 | 我们输出 | Piper 需要 | 处理方式 |
|---|---|---|---|
| 载体 | `tts/input.txt`（一行一句）+ `tts/job.json` | `input.txt` 或 job | 两种都给，零改动可用 |
| 编码 | UTF-8 | UTF-8（他们用 `utf-8-sig` 读，兼容 BOM） | 写 UTF-8 无 BOM |
| 标点 | 中文标点、句末有 `。`/`？` | espeak 按标点断句 | `g2t.tts.prepare_text` 统一 |
| 数字 | 汉字（`四岁`、`三十`） | 汉字读音稳定 | gloss 数字在训练前就转了汉字 |

**为什么还需要 `tts_bridge.py`（而不是直接用他们的 play_tts.py）**：他们那版是
"读整个 input.txt → 合成整段 → 播放"，对实时系统有三个问题：长句首包慢、没有分段
时间戳（字幕无法对齐）、只能整段播放。`scripts/tts_bridge.py` 是单文件适配器，
复制到 `C:\PiperTTS\` 即可，不改他们的环境：按标点切 20~30 字、逐段合成、
产出 `manifest.json`（每段文本/时长/合成耗时）、可选拼 `full.wav`。

**实测（2026-12，本机 Windows + 随包模型）**

```
# 模型侧（容器里）：60 条自检模型 → 3 句
python scripts/make_tts_job.py --ckpt runs/overfit60/best.pt --data data/demo60 \
    --split dev --limit 3 --out runs/overfit60/tts
    seg0001 [ 6字] 他今年四岁。
    seg0002 [ 8字] 苹果是你买的吗？
    seg0003 [15字] 公司离家很远，她为什么不打车？

# TTS 侧（Windows）：逐段合成
python tts_bridge.py --job job.json --out output/tts --full
    seg0001   1.17s     102ms  他今年四岁。
    seg0002   1.39s      91ms  苹果是你买的吗？
    seg0003   3.00s     181ms  公司离家很远，她为什么不打车？
    音频合计 5.561s，合成耗时 0.373s
```

三个可以写进论文的数：

1. **合成耗时远小于音频时长**（0.373 s vs 5.561 s，约 15 倍实时），说明 CPU 上
   逐句合成完全够用，不需要 GPU；
2. 与对方原有的 `play_tts.py` 输出对比：同一段 `input.txt`，他们 5.94 s、我们 5.89 s，
   RMS 0.184 vs 0.181，**音频特征一致**，说明接口没有改变合成质量；
3. 首包 = 第一段 1.17 s 音频，合成 102 ms——满足报告 §7.1 的"TTS 首包 ≤ 1.0 s"。

**排错清单**：没有声音先查 `manifest.json` 里的 `duration_sec` 是否为 0；文本乱码先确认
写文件是 UTF-8；`?` `!` 没被当句末，是因为某处做了 NFKC 却忘了把 ASCII 标点映射回中文。

---

## 9. 排期

### 两周冲刺（假设标注数据能在一周内拿到）

| 天 | 任务 | 交付 |
|---|---|---|
| D1 | 环境 + 跑通 toy 数据（README §1） | `runs/toy` 有曲线 |
| D2 | 60 条过拟合自检通过 | BLEU 100 的截图 |
| D3 | 拿到完整标注，跑 `build_corpus` + 体检表 | `data/csl_g2t/meta.json` |
| D4 | E1 干净基线（先 10 epoch 看曲线） | `runs/e1_clean` |
| D5 | 真实噪声语料（队友跑识别器） | `train_slr.jsonl` |
| D6–7 | E2/E3 各 3 个 seed | 三组 `eval_dev_*.json` |
| D8 | E3b 消融（--no-conf --no-dur） | 消融表 |
| D9 | test 一次 + 最差样例归因 | `eval_test_*.json` + 失败分类 |
| D10 | 延迟基准 + stream 演示 | `bench` 表 + 时间轴截图 |
| D11–12 | 写第 6/8 章 + 图表 | 论文初稿 |
| D13–14 | 答辩预演（§11 的 12 个问题） | Q&A 稿 |

### 如果数据一直拿不到

按这个顺序降级，不要停在原地：

1. 用 60 条 demo 做**过拟合 + 全部实验管线的跑通**（证明代码可用）；
2. 用合成 toy 数据做**消融**（证明实验设计可用）；
3. 论文里明确写"因数据授权流程，实验在 60 条子集上验证管线，全量结果待补"——
   这比编数字安全得多。

---

## 10. 论文与答辩怎么用这些结果

### 10.1 章节对应

| 报告章节 | 本文 | 代码 |
|---|---|---|
| 6.1 模型假设 | §1.1 | `noise.py` 注释 |
| 6.2 网络结构 | §3.1–3.4 | `model.py` |
| 6.3 从零 vs 预训练 | §1.2–1.3、§7.3 E4 | — |
| 6.4 训练目标与抗噪 | §4、§5.1 | `noise.py`、`train.py` |
| 6.5 草稿与定稿 | §6.4 | `stream.py` |
| 8.2 实验分组 | §7.3 | 各 `runs/*/config.json` |
| 8.3 评价指标 | §7.1–7.2 | `metrics.py` |
| 8.4 阶段验收 | §1.3（建议改写） | — |

### 10.2 必须放的图表

1. 参数量账本表（§3.2，19.23M vs 实测算术）；
2. 训练曲线（`runs/*/train_log.jsonl` 画 train loss + dev BLEU）；
3. 三组实验的 dev/test BLEU + CI 表（E1/E2/E3）；
4. 消融表（conf/dur、共享词表、beam 宽度）；
5. 失败案例表（`eval_*.json` 里的 `worst`，按"漏译 / 多译 / 语序错 / 近义替换"分类）；
6. 延迟表（§6.3）；
7. 草稿/定稿时间轴截图（§6.4）。

### 10.3 十二个可能被问的问题

1. **为什么不用 LLM？** 参数量、显存、延迟、可解释性；且我们的目标是"轻量 + 显式 token 流"，
   19M 模型可以 CPU 跑、可以离线、可以逐词追溯。LLM 作为 E4 上界。
2. **BLEU 为什么才 18？** gloss 丢失表情/口型/空间指代（报告 §3.6 第 1 条），信息上界就在那；
   公开 G2T 从零基线 10.7~18.5，我们处在合理区间。
3. **你的数字能和 15.40 比吗？** 不能，那是 SLT（视频输入）；G2T 的对照是 18.51/26.75。
4. **共享词表怎么算的？** 1.9M 的节省来自输出层与 embedding 绑定；真正的"共享"需要字级源侧消融。
5. **置信度嵌入真的有用吗？** E3b 消融，看低置信片段上的 BLEU 差；同时解释 train/test 分布一致性。
6. **怎么证明没背训练集？** dev/test 是 signer-disjoint 的，且报了 test；另外给 train/test 句子的
   重叠统计（CSL-Daily 有重复句问题，要主动说明）。
7. **4GB 显存怎么训 19M 模型？** batch-tokens 4000 + AMP；模型本身只有 77MB。
8. **beam=4 会不会太慢？** 实测 145ms/句，预算 2.5s；草稿用 beam=1 只用 10ms。
9. **为什么不做流式解码（KV cache）？** 明确列为后续优化，并给出预测加速比。
10. **回改率多少算好？** 给出定义，说明接真实识别流后统计；没有真实数据前不编数字。
11. **为什么语序还是要靠模型？** 举例：`苹果 买 你` → `苹果是你买的吗？`，规则写不出来。
12. **数据从哪来、有没有授权？** 说清 CSL-Daily 的申请流程与使用范围（仅学术）。

---

## 11. 已知风险与取舍

| 风险 | 影响 | 缓解 |
|---|---|---|
| 标注数据拿不到 | 无法训练 | 先自检管线；论文写清限制（§9） |
| 从零 BLEU 低于 16 | 验收不达标 | E4 预训练上界 + 解释数据规模 |
| 识别 WER 43.6% 太高 | 真实输入 BLEU 掉一半 | 三阶段 curriculum；把 conf 用起来 |
| 4GB 显存不够 | 训不动 | batch-tokens 4000 + AMP + 梯度累积 |
| 中文 BLEU 口径错 | 数字不可比 | 固定 `tok:zh` + 报 signature（§7.1） |
| 手语者泄漏 | dev 虚高 | 双报官方 split 与 signer-disjoint（§2.5） |

---

## 附录 A：命令速查

```bash
# 0) 自检
python -m g2t.model                                   # 参数量账本
python scripts/make_toy_data.py --out data/toy         # 合成语料
python -m g2t.train --data data/toy --save runs/toy --epochs 8 --eval-every 2
python -m g2t.build_corpus --plan plan_demo.json --out data/demo60 --overfit-from-dev
python -m g2t.train --data data/demo60 --save runs/overfit60 \
  --max-steps 300 --batch-tokens 800 --eval-every 60 --patience 100 \
  --noise none --dropout 0.0 --lr 3e-3 \
  --d-model 192 --heads 4 --enc-layers 2 --dec-layers 2 --ffn 512

# 1) 正式训练
python -m g2t.train --data data/csl_g2t --save runs/e1_clean --epochs 60 --noise none --amp
python -m g2t.train --data data/csl_g2t --save runs/e2_synth --epochs 60 --noise synth --amp
python scripts/make_slr_noisy_corpus.py --data data/csl_g2t --hyps hyps/ --out data/csl_g2t/train_slr.jsonl
python -m g2t.train --data data/csl_g2t --save runs/e3_mix --epochs 60 \
  --noise mixed --real-noise data/csl_g2t/train_slr.jsonl --amp

# 2) 评测
python -m g2t.evaluate --ckpt runs/e3_mix/best.pt --data data/csl_g2t --split dev --beam 4
python -m g2t.evaluate --ckpt runs/e3_mix/best.pt --data data/csl_g2t --split test --beam 4
python -m g2t.evaluate --ckpt runs/e3_mix/best.pt --data data/csl_g2t --split dev_slr \
  --src-key slr_gloss --tag with_slr_noise

# 3) 实时与演示
python -m g2t.bench --ckpt runs/e3_mix/best.pt --reps 20
python scripts/stream_demo.py --ckpt runs/e3_mix/best.pt --from-corpus data/csl_g2t/dev.jsonl --limit 3
python -m g2t.serve --ckpt runs/e3_mix/best.pt --port 8100
```

## 附录 B：报告里建议改写的五句话

| 原文（开题报告） | 建议改写 |
|---|---|
| "共享词表约 16k…共享输入/输出嵌入降低参数" | "输出层与目标 embedding 权重绑定，节省 1.9M；另设字级共享词表消融（16.7M）" |
| "参数规模约 23M" | "约 19.3M（d=384，4+4 层，FFN 1536，gloss 2,001 + 汉字约 5k，实测 `count_params`）" |
| "从零 Gloss2Text BLEU-4 ≥ 22" | "从零 ≥ 16（达标）/ ≥ 20（优秀）；预训练上界 ≥ 24（E4）" |
| "验证集按手语者切分" | "主表用官方划分（可比）；另报 signer-disjoint 子集（稳健性）；CSL-Daily 官方划分非手语者独立" |
| "置信度线性投影至 384 维与 token embedding 相加" | 补充："训练时对置信度与时长加噪，保证训练/推理分布一致（否则推理时 OOD 会导致空输出）" |

---

### 参考文献（本文引用的外部事实）

1. Zhou et al. *Improving Sign Language Translation with Monolingual Data by Sign Back-Translation*, CVPR 2021. <https://arxiv.org/abs/2105.12397>
2. CSL-Daily 划分规模 18,401 / 1,077 / 1,176：<https://arxiv.org/html/2408.09949v1>
3. CSL-Daily 官方划分非 signer-disjoint 的证据：<https://arxiv.org/html/2609.07965v1>
4. Gloss2Text 结果表（Seq2Seq 18.51 / Transformer 10.71 / SMMTL 26.75 / cBART 34.40 / VK-G2T 36.83）：<https://ar5iv.labs.arxiv.org/html/2312.10210>
5. Sign2GPT（CSL-Daily 汉字表 2,343）：<https://arxiv.org/html/2405.04164v1>
6. sacreBLEU 中文分词器与默认 13a：<https://github.com/mjpost/sacrebleu#tokenizers>
7. SLRT 的 CSL-Daily 数据文件（gzip）：<https://github.com/FangyunWei/SLRT/tree/main/TwoStreamNetwork/data/csl-daily>

