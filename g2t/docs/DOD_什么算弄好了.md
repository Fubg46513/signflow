# 什么算"seq2seq 这部分弄好了"

> 这份清单是**验收标准**，不是计划。每一项都给了：判据、命令、证据文件。
> 建议每周对着勾一次；论文 §8.4 的"阶段验收目标"可以直接引用这张表。

分四层。**层 A 是及格线，层 B/C 是论文的正文，层 D 是系统展示。**
每层都可以独立交付，所以即使数据晚到，你也不会"什么都没做出来"。

---

## 层 A：工程可用（不依赖数据集，现在就能全部达成）

| # | 判据 | 命令 | 证据 | 状态 |
|---|---|---|---|---|
| A1 | 环境自检全 OK | `python scripts/check_env.py` | 终端输出 | ✅ 已达成 |
| A2 | 60 条真实样本过拟合 BLEU-4 = 100 | 见 START_HERE §4 | `runs/overfit60/best.pt` | ✅ 已达成 |
| A3 | 一条命令可复现（seed 写进 config） | `python -m g2t.train ... --seed 0` | `runs/*/config.json` | ✅ 已达成 |
| A4 | 断点续训 + 早停 + 完整日志 | `--resume runs/x/last.pt` | `train_log.jsonl`、`last.pt` | ✅ 已达成 |
| A5 | 回归测试全绿 | `python tests/test_core.py` | `[全部通过]` | ✅ 已达成 |
| A6 | 与 TTS 接口打通（文本 → wav） | `make_tts_job.py` + `tts_bridge.py` | `manifest.json` | ✅ 已达成 |
| A7 | 训练曲线能出图 | `python scripts/plot_training.py --runs runs/e1_clean` | `curves.png` | ✅ 已达成 |

> A 层全部达成 = "代码是好的，换数据就能跑"。**这一层现在是满分状态。**

---

## 层 B：模型可用（必须有完整标注数据）

| # | 判据 | 合格线 | 证据 |
|---|---|---|---|
| B1 | 全量训练收敛 | train loss 持续下降；`len_ratio` 落在 **0.9~1.1** | `train_log.jsonl` |
| B2 | 从零模型的翻译质量（参考 gloss 输入） | dev **BLEU-4 ≥ 12**（良好 ≥16，优秀 ≥20） | `eval_dev.json` |
| B3 | 稳定性 | 3 个 seed 的 BLEU-4 标准差 **≤ 1.5** | `runs/matrix/summary.md` |
| B4 | 错误可归因 | 至少 20 条最差样例，按**漏译/多译/语序/近义替换**分类 | `eval_*.json` 的 `worst` |
| B5 | 泛化不塌 | test BLEU-4 与 dev 相差 **≤ 3 分** | `eval_test.json` |
| B6 | 真实输入可用 | SLR 输出当作输入时 BLEU-4 ≥ **8**（约为干净输入的 60%） | `eval_dev_slr.json` |

**B2 的合格线为什么是 12**：CSL-Daily 上公开的从零 G2T 基线是 10.71（Transformer）
和 18.51（LSTM Seq2Seq），mBART 微调 26.75。一个 19M 的从零模型落在 12~16 是正常区间；
低于 10 说明训练或数据有问题，高于 20 值得高兴但要多查一遍有没有泄漏。

---

## 层 C：贡献可证明（论文正文的核心，依赖 B）

| # | 要证明的事 | 合格线 | 对照 |
|---|---|---|---|
| C1 | 合成噪声增强有用 | E2 在 **真实输入** 上比 E1 高 **≥1 BLEU** | E1 vs E2 |
| C2 | 真实噪声微调有用 | E3 比 E2 在真实输入上再高 **≥1 BLEU**（或持平但方差更小） | E2 vs E3 |
| C3 | 置信度/时长嵌入有用 | 去掉后（E3b）在**低置信片段**上掉 **≥0.5 BLEU** | E3 vs E3b |
| C4 | 不是靠背训练集 | signer-disjoint 的 dev 与官方 dev 双报，差距可解释 | `signer_split.json` |
| C5 | 与公开结果可比 | 一张表：本方法 vs 18.51 / 26.75 / 34.40，写清输入类型 | 论文表 |
| C6 | 能解释"为什么" | 给出 3 类典型错误的修复前后对比（近义、漏词、语序） | 失败案例表 |

**C 层是答辩的胜负手**。评委不会因为你 BLEU 只有 14 就否定你，但会因为你"说不出提升从哪来"而否定你。

---

## 层 D：系统可展示（部分不依赖数据）

| # | 判据 | 合格线 | 命令 |
|---|---|---|---|
| D1 | 单句延迟 | A100 上首 token P50 **≤ 50 ms**、整句 P95 **≤ 300 ms** | `python -m g2t.bench` |
| D2 | 草稿/定稿机制 | 能输出回改率、回改幅度 | `scripts/stream_demo.py` |
| D3 | 端到端 | 视频 → token → 字幕 → 语音 全链路跑通 | `g2t.serve` + `tts_bridge.py` |
| D4 | 一键复现 | 一条命令跑完矩阵并出表 | `scripts/run_matrix.py` |
| D5 | 交接文档 | 别人按文档能在 30 分钟内跑起来 | `START_HERE.md` |

实测参考（A100，全尺寸 16.6M 模型）：编码 4 ms、首 token 10 ms、整句 100 ms（greedy）/ 145 ms（beam 4）；
TTS 3 句 5.56 s 音频、合成 0.373 s。D1 现在是**超标达成**。

---

## 现在的状态

```
层 A  ██████████ 100%   （只差数据）
层 B  ░░░░░░░░░░   0%   ← 卡在完整标注（18,401 条 train）
层 C  ░░░░░░░░░░   0%   ← 依赖 B
层 D  ███████░░░  70%   （延迟、草稿/定稿、TTS 都通了；端到端要等 B）
```

**唯一的阻塞点**：`data/csl_g2t/train.jsonl`（完整标注）。
拿到之后，层 B/C 的每一步都有现成命令，跑完用 `scripts/run_matrix.py` 一条命令出汇总表。

---

## 数据到手后的一次性流程（照抄）

```bash
cd /workspace/signflow_g2t

# 1) 数据体检（看 6 个数：句数/手语者/长度/空句/重复/OOV）
python -m g2t.build_corpus --plan plan.json --out data/csl_g2t

# 2) 2 轮冒烟，确认曲线方向对（约 1 分钟）
python -m g2t.train --data data/csl_g2t --save runs/smoke --epochs 2 --amp

# 3) 单测（改过代码就跑一次）
python tests/test_core.py

# 4) 全矩阵：E1/E2/E3 × 3 seeds，跑完自动出表（约 1~2 小时）
python scripts/run_matrix.py --data data/csl_g2t \
    --real-noise data/csl_g2t/train_slr.jsonl \
    --seeds 0 1 2 --groups e1 e2 e3 --test

# 5) 补消融：去掉置信度/时长
python scripts/run_matrix.py --data data/csl_g2t \
    --real-noise data/csl_g2t/train_slr.jsonl --seeds 0 --groups e3b

# 6) 曲线图（论文用）
python scripts/plot_training.py --runs runs/matrix/e1_s0 runs/matrix/e2_s0 runs/matrix/e3_s0 \
    --out runs/curves.png

# 7) 汇总表（就是论文表 8-x）
python scripts/summarize_runs.py --root runs/matrix --out runs/matrix/summary.md --show
```

---

## 常见"看起来弄好了其实没有"的情况

1. **只有 1 个 seed**：BLEU 差 0.5 分可能只是随机波动，报告 §9.2 明确要求均值与方差。
2. **拿 dev 调参、又拿 dev 报最终分**：论文里要说清"dev 用于早停，test 只跑一次"。
3. **报 BLEU 不报 signature**：别人无法复现（必须 `tok:zh`）。
4. **干净输入下 BLEU 很高、接上识别器就崩**：层 B6 没做，等于没交付。
5. **只报整句延迟，不报首 token**：实时体验取决于首 token（报告 §7.1）。
6. **失败案例只放"差一个词"的**：评委会怀疑你在挑好看的样例，要放语序错、意译错这类硬骨头。
