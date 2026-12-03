# SignFlow Suite

连续手语识别的完整链路：**骨架 → gloss 序列 → 中文句子 → 语音**。

三个模型各自独立训练，这里只做串联，不改任何一方的权重和目录约定。

```
slr/        PoseCTC（3.54M）  骨架 73 点 → 2000 词表 gloss 序列     dev WER 43.6%
g2t/        Gloss2Text（18.24M）gloss 序列 → 中文句子              dev BLEU-4 15.65
tts/        Piper zh_CN-huayan  中文句子 → 22.05 kHz 语音
pipeline/   串联层：一次性加载三个模型，一条 clip 跑完整链路
demo/       展示片与导出结果
```

权重随仓库一起提供（`slr/weights/csl_full.pt`、`g2t/model/best.pt`、
`tts/models/zh_CN-huayan-medium.onnx`），克隆后无需额外下载即可跑通；
**数据集不随仓库分发**，按下面「数据准备」自行生成。

## 快速开始

```bash
python -m pip install numpy opencv-python-headless pillow imageio-ffmpeg torch piper-tts
```

跑一条 clip：

```bash
python pipeline/chain.py S000708_P0008_T00 --wav demo/out.wav
```

```
gloss   : 我们 公交车 去 学校
句子    : 我们坐公交车回学校。
耗时    : 识别 0.17s · 翻译 557ms · 合成 247ms
音频    : 1.85s @ 22050Hz
```

只测语言侧（跳过识别，直接喂 gloss）：

```bash
python pipeline/chain.py --gloss 苹果,买,你
```

重新生成展示片（约 25 秒，含片头/5 段/片尾，有音轨）：

```bash
python pipeline/make_showcase.py
```

## 在代码里调用

```python
from pipeline.chain import SignFlowChain

chain = SignFlowChain()             # 三个模型加载一次，可复用
r = chain.run("S000708_P0008_T00")
print(r["gloss"], r["sentence"])
chain.save_wav(r, "out.wav")
```

返回字段：`gloss` 词列表、`conf` 逐词置信度、`sentence` 句子、`pcm` 16-bit 音频、
`sr` 采样率、`timings` 三段耗时。

`run_gloss([...])` 只跑翻译 + 合成，适合接自己的识别器，或做纯文本回归测试。

## 各子项目怎么单独用

| 目标 | 命令 |
|---|---|
| 只看识别 | `cd slr && python tools/csl_demo.py --clip S000708_P0008_T00` |
| 批量挑片段 | `cd slr && python tools/csl_demo.py --scan` |
| 扫整条链质量 | `python pipeline/scan_chain.py --all-dev --limit 300` |
| 只翻译 | `cd g2t && python scripts/translate_cli.py --gloss 苹果 买 你` |
| 只合成 | `cd tts && python play_tts.py`（读 `tts/input.txt`） |
| 训练识别 | `cd slr && bash run_all.sh train`（AutoDL 见 `slr/MIGRATION.md`） |
| 训练翻译 | `cd g2t && python -m g2t.train --data data/csl_g2t --epochs 200` |

## 数据准备（仓库不含数据集）

`slr/data/`、`g2t/data/` 都在 `.gitignore` 里，原因有两个：单份 CSL-Daily 视频约 6.5 GB，
且原始数据与标注的再分发受 USTC 授权限制。需要跑通全链路时按以下顺序生成：

```bash
cd slr
bash run_all.sh shard      # 生成下载清单（tools/gen_download_list.py）
bash run_all.sh download   # 按清单拉 .pose / .mp4
bash run_all.sh convert    # .pose → npz（tools/pose_convert.py，8 进程）
bash run_all.sh plan       # 切分 + 词表（tools/csl_plan_full.py）
bash run_all.sh check      # 校验 npz 覆盖率，不足 95% 直接退出
```

产出目录约定：

| 路径 | 内容 | 大小参考 |
|---|---|---|
| `slr/data/csl/videos/` | 原始 mp4 | 6.5 GB（6260 段） |
| `slr/data/csl/pose_full/` | 73 点骨架 npz，float32 | 197 MB |
| `slr/data/csl/plan_full.json` | 2000 词表 + train/dev/test 切分 | 7.4 MB |
| `slr/data/csl/annotations.csv` | 中文参考译文 | 4.2 MB |

> 本机只下过 6260 段（train 6000 + dev 260），所以 `scan_chain.py` 实际只在 260 段 dev 上扫过。
> 全量 20654 段需在服务器上跑同一套脚本。

## 展示片是怎么挑的

`pipeline/make_showcase.py` 里的 `DEFAULT_CLIPS` 不是随便选的。先用
`pipeline/scan_chain.py` 把候选池跑一遍，同时记录两个指标：

- `err`：识别 gloss 与参考的编辑距离
- `char_rate`：生成句子与参考译文的字符编辑距离

再按 `(err, char_rate)` 排序挑片。当前 5 段全部 `err=0`，句子相近度 75~91%。
展示片片尾主动写明了这一点——**这是挑过的片段，不代表全集 43.6% / BLEU 15.65 的平均难度**。

## 已知问题（别踩）

1. **`slr/data/csl/pose_full` 每段尾部约 25% 的帧关键点是无效的。**
   源 `.pose` 文件把缺失点写成像素 `(1, 1, 1.0)` 而不是 `(0, 0, 0)`，所以
   `pose_convert.py` 里 `sum != 0` 的判据把它们当成有效点、置信度给了 1.0。
   后果：渲染骨架时会连出指向画面左上角的长线；训练时这 25% 的帧等于喂静默。
   `demo_render.overlay_skeleton` 已加过滤，展示片按有效长度截断；
   但**训练数据本身还没修**，重训前建议先改 `pose_convert.py` 的 `present` 判据。

2. **G2T 只在参考 gloss 上训练过**，接真实识别输出（dev WER 43.6%）会掉分。
   `g2t/README_模型说明.md` 第 6 节记录了这一点，下一步要用识别器在 train 上的输出做
   `--noise mixed` 微调。

3. **本地视频只有 6260 段**（train 6000 + dev 260），而全量标注是 20654。
   `pose_full` 和 `videos` 只覆盖有 npz 的那些 clip，扫片段时会被自动过滤掉。

4. **首次调用偏慢**：G2T 冷启动约 500ms、Piper 首次合成约 1s（模型加载与缓存），
   之后稳定在 30~40ms / 100ms 量级。展示片里的耗时是逐段重新计时的，含冷启动。

## 仓库约定

入库的只有「代码 + 权重 + 文档 + 成片」。以下内容被 `.gitignore` 排除：

| 路径 | 原因 |
|---|---|
| `slr/data/`、`g2t/data/` | 数据集，体积大且再分发受授权限制 |
| `_trash/` | `cleanup.py` 的本地回收目录，随时可删 |
| `_archive/` | 历史迁移包 / 旧版本 zip |
| `*.log`、`tts/output/`、`demo/_*.png` | 运行产物 |

`cleanup.py` 用于按 ID 分档清理本地冗余（A 调试残留 / B 被取代的重复数据 / C 体积大头），
默认只预览，加 `--apply` 才移动到 `_trash/<时间戳>/`。判定依据见 `CLEANUP_REVIEW.md`。

## 数据来源

CSL-Daily（中国科学技术大学），学术研究用途。标注取自 `FangyunWei/SLRT`，
骨架由 MediaPipe Holistic 提取后转成 73 点。正式使用请向 USTC 申请授权，
并引用 Zhou et al., CVPR 2021；Chen et al., CVPR 2022。
