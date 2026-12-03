# 交接清单（seq2seq / Gloss→Text 部分）

> 交接日期：____ 年 __ 月 __ 日
> 交接人：________      接收人：________
> 项目位置：容器 `syp`，`/workspace/signflow_g2t`（宿主机 `/data1/syp/signflow_g2t`）

---

## 1. 这次交接的是什么

| 交付物 | 状态 | 证据 |
|---|---|---|
| 可运行的 seq2seq 代码（数据→训练→解码→评测→接口） | ✅ 完成 | `scripts/acceptance_test.py` 15/15 PASS |
| 与识别端（token 事件流）的接口 | ✅ 完成 | `g2t/data.py` 契约 + `g2t/serve.py` |
| 与 TTS（Piper）的接口 | ✅ 完成 | `scripts/make_tts_job.py` + `scripts/tts_bridge.py` |
| 抗噪训练方案（合成噪声 + 真实噪声三阶段） | ✅ 完成 | `g2t/noise.py`、`scripts/make_slr_noisy_corpus.py` |
| 评测与实验汇总工具 | ✅ 完成 | `run_matrix.py` / `summarize_runs.py` / `plot_training.py` |
| **训练好的模型权重 v1** | ✅ 已交付 | `runs/e1_long/best.pt`（18.24M，200 轮） |
| **论文用的 BLEU 数字** | ✅ 已测 | dev **15.65** / test **15.95**（beam=4，见 `runs/e1_long/eval_*.json`） |
| 数据泄漏统计 | ✅ 已测 | test 句子泄漏率 **0.2%**，分数可信（`runs/leakage.json`） |
| E3 真实噪声训练 | ❌ 未做 | 等识别端在 train 上导出 hyp |

**一句话**：代码、接口、模型权重 v1（dev 15.65 / test 15.95）都已交付；
抗噪训练（E3）与更长训练是下一步，不影响当前版本可用。

接收方拿到后第一件事：跑验收，确认环境一致。

---

## 2. 接收方的验证步骤（约 2 分钟）

```bash
cd /workspace/signflow_g2t
python scripts/acceptance_test.py
```

**期望输出**（在 syp 容器上实测 69.5 秒）：

```
[1/8] 环境            ✓ PyTorch / Python / CUDA(2×A100) / sacreBLEU
[2/8] 回归测试        ✓ tests/test_core.py 全绿
[3/8] 60 条过拟合     ✓ BLEU-4 = 100.00
[4/8] 正式评测        ✓ BLEU-4 99.76，与 sacreBLEU 完全一致
[5/8] 解码一致性      ✓ beam 与 greedy 5/5 相同
[6/8] TTS 文本整理    ✓ 分句、数字转汉字
[7/8] HTTP 服务       ✓ 服务能启动并返回正确译文
[8/8] 延迟基准        ✓ bench 可运行
结果：PASS  15/15 项通过
```

报告落在 `runs/acceptance/report.json`（含环境、逐项结果、耗时），**建议随代码一起保存**。

> 如果第 1 项 CUDA 显示 FAIL：说明这台机器没有可用 GPU，代码仍能跑，但训练会很慢——
> 这不影响交接代码，但要记录在案。

---

## 3. 代码地图（接收者只需要记住 6 个入口）

| 我想…… | 用这个 |
|---|---|
| 环境是否正常 | `python scripts/check_env.py` |
| 全部验收 | `python scripts/acceptance_test.py` |
| 训练 | `python -m g2t.train --data data/csl_g2t --save runs/e1_clean --amp` |
| 评测 | `python -m g2t.evaluate --ckpt runs/e1_clean/best.pt --split dev --beam 4` |
| 一次跑完所有实验 | `python scripts/run_matrix.py --data data/csl_g2t --seeds 0 1 2` |
| 接 TTS | `python scripts/make_tts_job.py ...` + 对方跑 `tts_bridge.py` |

目录：

```
g2t/
  data.py      语料契约/词表/数据集/体检      model.py    Transformer + 参数量账本
  noise.py     §6.4 四种噪声                  decode.py   greedy / beam
  train.py     训练循环                       evaluate.py 指标 + 置信区间 + 最差样例
  stream.py    草稿/定稿                      serve.py    HTTP 接口
  tts.py       与 Piper 的文本契约            bench.py    延迟基准
  report.py    实验汇总
scripts/
  acceptance_test.py  check_env.py  run_matrix.py  summarize_runs.py  plot_training.py
  make_tts_job.py  tts_bridge.py（给 TTS 同学，单文件）
  make_slr_noisy_corpus.py  make_signer_split.py  stream_demo.py  make_toy_data.py
docs/
  DOD_什么算弄好了.md      ← 验收标准（四层）
  GUIDE_如何完成seq2seq模型.md ← 设计与实验
tests/test_core.py         ← 回归测试（改代码必跑）
START_HERE.md              ← 新手上手
```

---

## 4. 已知限制（必须一起交接，别隐瞒）

1. **模型质量有边界**：test BLEU-4 15.95，但 1,176 条里逐字全对只有 3 条（0.3%）；
   典型错误是代词（他/她）、数字（四岁→50岁）、句首补全。不要当成"可用产品"。
2. **没做真实识别噪声训练（E3）**：本模型只在参考 gloss 上训练，接真实 SLR 输出会掉分。
3. **手语者重叠**：官方划分非 signer-disjoint，跨人泛化未验证。
4. **训练环境**：需要 GPU（A100 上全尺寸约 0.15 s/步；CPU 上慢 20 倍以上）。
5. **TTS 侧**：Piper 在 Windows 的另一台机器上，通过文本/job.json 对接，不在同一进程。

---

## 5. 数据到位后的下一步（按顺序，谁负责）

| 步 | 做什么 | 负责人 | 命令 |
|---|---|---|---|
| 1 | 拿到完整 `plan.json`（18,401/1,077/1,176） | 数据负责人 | — |
| 2 | 转格式 + 体检 | 模型负责人 | `python -m g2t.build_corpus --plan plan.json --out data/csl_g2t` |
| 3 | 识别端在 train 上导出 hyp | 识别负责人 | 导出 `{id, hyp:[{gloss,conf,start,end}]}` |
| 4 | 拼真实噪声语料 | 模型负责人 | `python scripts/make_slr_noisy_corpus.py ...` |
| 5 | E1/E2/E3 × 3 seed | 模型负责人 | `python scripts/run_matrix.py ...` |
| 6 | 出汇总表与曲线 | 模型负责人 | `summarize_runs.py` / `plot_training.py` |
| 7 | 端到端演示 | 全组 | `serve.py` + TTS |

---

## 6. 交接签字

| 项 | 内容 |
|---|---|
| 验收结果 | `runs/acceptance/report.json` 中 `verdict = ____` |
| 交接人确认 | 代码、文档、已知限制已说明：__________ |
| 接收人确认 | 已在本机跑通验收脚本：__________ |
| 日期 | __________ | |

