# SignFlow · 骨架提取 + 手语识别（流式输出 gloss）

从**摄像头或视频文件**实时抽骨架，识别手语词，边看边输出 gloss 序列：

```
[  1.32s] 你好   conf=0.93
[  2.85s] 谢谢   conf=0.88
[gloss 序列] 你好 谢谢
```

每个事件都带 `start / end / conf`，可以直接喂给 seq2seq、TTS 和前端做字幕对齐。

---

## 零、先看效果

**`demo/signflow_demo.mp4`**（10 秒，1280×720，H.264）——一段连续表演，系统边看边输出：

| 时间 | 输出 | 置信度 |
|---|---|---|
| 2.36s | 你好 | 0.67 |
| 4.60s | 谢谢 | 0.65 |
| 7.48s | 再见 | 0.59 |

画面左侧是相机视角（人物 + 骨架叠加 + 时间码），右侧是实时面板：当前候选、top-3 概率条、已确认的 gloss 序列（带时间戳）、字幕行。

> ⚠️ 这段是**合成演示**：本机没有摄像头，画面里的"人"由 `tools/virtual_signer.py` 程序生成，骨架由关键点直接渲染（等价于 MediaPipe 该给出的输出），然后走真实的 `normalize → PoseTCN → StreamingGlossDecoder` 得到上表结果。
> 换句话说，**除"摄像头采集"这一步外，其余代码路径与实机完全一致**；`pose_quality`、噪声注入、跳帧推理也都在跑。
> 真机效果取决于你的词表和采数据质量，不要拿这 100% 的准确率去写报告。

重新生成（含训练，CPU 约 1 分钟）：

```bash
python tools/make_demo.py            # 训练 + 渲染
python tools/make_demo.py --skip-train   # 只重录
```

产物：`demo/signflow_demo.mp4`（视频）、`demo/signflow_demo.json`（同一段时间戳结果，可直接给下游）。

### 真实素材上跑一遍（`demo/real_cctv_demo.mp4`）

合成演示只能证明代码路径通，不能证明"对真实画面有效"。所以另做了一条真实素材链路：

素材是**北京市疫情防控新闻发布会的手语翻译**（公开报道画面，1280×720 / 25fps，96 秒），关键点全部由 MediaPipe 真实提取，**没有注入任何真值**。

| 环节 | 真实结果 |
|---|---|
| 骨架提取 | 可达区间内 pose 命中率 **100%** |
| 双手检出 | 全长 96 秒平均只有 **41%**——电视新闻大量切特写，手直接出画 |
| 镜头结构 | 5 个镜头；近景且双手在画面的只有 **21 秒**（7.9–10.4 / 27.4–36.2 / 60.6–70.4） |
| 分段 | 21 秒演示剪辑 → 96 个滑窗 → 31 个单元事件（6 码本，双手检出 90%） |

三个必须说清楚的结论：

1. **骨架这条路在真实画面上是站得住的**。发布会画面里 MediaPipe 的肩膀、肘、腕、手部 21 点都稳定，`_overlay_skeleton` 叠上去基本贴合。
2. **真实素材的第一道坎不是模型，是镜头**。人一打手语 20 秒，导播切了 4 次；切特写时手在画外，任何模型都没有输入。所以 `tools/shot_select.py` 先用直方图差做镜头切分，再按"肩宽占画面比例 + 双手检出率"筛出近景镜头，只把这些片段送去推理。
3. **合成数据训的分类头在真实数据上会"自信地错"**。把 `weights/demo.pt`（4 词、合成数据）直接喂这段真实画面：128 个窗口里 114 次判成"谢谢"、14 次"再见"，**平均置信度 0.87**。高置信度 + 全错 = 最危险的一类失效，所以演示里把这个头停用了。

因此这条链路输出的是**无监督码本量化得到的"单元序列"**（`segments.py`：滑窗描述子 → k-means 码本 → RLE），也就是 gloss-free 方法里的 visual unit。它不是中文词——要得到 gloss 必须用带标注的真实手语数据训练分类头。

```bash
python tools/real_extract.py data/real/xxx.mp4        # 整段提关键点并缓存（约 45 fps）
python tools/shot_select.py data/real/xxx.mp4         # 镜头切分 + 每个镜头的双手检出率
python tools/real_demo.py --runs 7.9:10.4,27.4:36.2,60.6:70.4   # 拼接可用镜头并渲染
```

---

## 一、它由什么组成

```
视频帧 ──► 骨架提取 ──► 归一化 ──► 识别模型 ──► 流式解码 ──► gloss 序列
          extractor.py   normalize.py  model.py   decoder.py    pipeline.py
          MediaPipe      肩中心+肩宽    PoseTCN    EMA+驻留+冷却
```

| 模块 | 职责 | 关键设计 |
|---|---|---|
| `keypoints.py` | 定义 73 点布局，**全项目唯一的格式契约** | pose 25 + 左右手各 21 + 面部 6 |
| `extractor.py` | MediaPipe 两代 API 都支持，统一成 73×4 | 新版走 `tasks`，旧版走 `solutions`，自动选择 |
| `normalize.py` | 时间重采样 + 肩中心/肩宽归一化 + 增强 | 消除"站得远近、站得偏"的影响 |
| `model.py` | 时序卷积分类器（1.02M 参数） | 关节投影 + 膨胀 TCN，CPU 可训可跑 |
| `decoder.py` | 逐帧概率 → gloss 事件 | 解决抖动、重复触发、转场误判 |
| `segments.py` | 手部能量分段 + 码本量化（单元序列） | 真实素材没有 gloss 标注时的输出层 |
| `pipeline.py` | 串起上面所有环节，对外只有 `step()` | 文件/摄像头/RTSP 行为一致 |
| `server.py` | MJPEG + WebSocket 演示页 | 浏览器直接看画面和字幕 |
| `tools/` | `make_demo.py` 合成演示、`real_demo.py` 真实素材演示、`real_extract.py` 关键点缓存、`shot_select.py` 镜头切分、`smoke_stream.py` 集成测试 | 没有摄像头也能验证全链路 |

三段式设计的好处：换模型（比如换成 ST-GCN++）只需要动 `model.py`，采集、解码、服务都不用碰。

---

## 二、三步跑起来

> 环境：**Python 3.10–3.12 最稳**（mediapipe 对 3.13 只有新版 tasks API，本项目已兼容，但周边库生态还没跟上）。Windows / macOS / Linux 均可。

```bash
cd signflow
pip install -r requirements.txt

# 0. 先确认代码和环境没问题（不需要摄像头，不需要真人）
python -m signflow selfcheck
```

### 1. 采数据

```bash
python -m signflow collect --words 你好,谢谢,再见,帮忙,喝水 --per-word 12
```

- 空格开始录（倒计时 3 秒后自动录 2.5 秒），`n` 换下一个词，`r` 重录上一条，`q` 退出
- **务必也录一个 `_idle` 负样本**（"什么都不做"），否则模型没有"安静"这个类别，会一直在乱报：

```bash
python -m signflow collect --words _idle --per-word 15
```

采集建议：每个词不少于 10 条，**换手、换位置、换距离**各录几条——同一个人同一个位置录 50 条，不如三个人各录 10 条。

### 2. 训练

```bash
python -m signflow train --data data/raw --epochs 60 --device cpu
# 输出 weights/model.pt 和 weights/model.json（含词表、验证准确率、训练曲线）
```

24 条样本、4 个类别，CPU 十几秒就能跑到 100% 验证准确率；200 条以内样本 5 分钟内收敛。

### 3. 跑起来

```bash
# 摄像头实时，弹窗预览
python -m signflow run --source 0 --show

# 跑一个视频文件，导出 gloss
python -m signflow eval --video demo.mp4 --out result.json

# 浏览器演示（http://127.0.0.1:8000）
python -m signflow serve --source 0
```

`run` 的常用参数：

| 参数 | 含义 | 什么时候调 |
|---|---|---|
| `--source` | `0`=摄像头、`xxx.mp4`、`rtsp://…` | — |
| `--stride 3` | 每 3 帧推理一次 | CPU 吃紧调大，延迟要求高调小 |
| `--thr 0.55` | 置信度阈值 | 误报多→调高；漏报多→调低 |
| `--show` | 弹窗预览 | 有桌面环境时开 |
| `--save-video out.mp4` | 把带骨架和字幕的画面录下来 | 做演示视频 |
| `--as-jsonl out.jsonl` | 事件逐行落盘 | 接下游模块 |

---

## 三、和团队其它模块对接

`run --save-json result.json` 产出：

```json
{
  "source": "0",
  "gloss": [
    {"gloss": "你好", "start": 1.32, "end": 1.86, "conf": 0.93},
    {"gloss": "谢谢", "start": 2.85, "end": 3.31, "conf": 0.88}
  ],
  "text": "你好 谢谢"
}
```

- **给 seq2seq**：只要 `gloss` 里的 `gloss` 字段拼成字符串
- **给 TTS**：`text` 直接送去合成
- **给前端**：`start/end` 用于字幕与音频对齐
- 想连中间产物（关键点），把 `pipeline.step()` 返回的 `kps` 存成 `npy` 即可，格式就是 `[T, 73, 4]`

---

## 四、关键点契约（改之前先读这段）

```
索引 [0, 25)   pose 上半身（MediaPipe Pose 0..24）
索引 [25, 46)  左手 21 点
索引 [46, 67)  右手 21 点
索引 [67, 73)  面部 6 点（左右嘴角、上下唇、左右眉）
每点 4 通道：(x, y, z, conf)
坐标：MediaPipe 归一化图像坐标，y 轴向下，范围约 [0, 1]
```

- 缺检测时该点 4 通道全 0，**不要**把它当成"坐标在左上角"
- 归一化后坐标是"以肩中心为原点、肩宽为 1"的相对值，范围大致 [-4, 4]
- 面部点数量、具体下标在 `keypoints.FACE_IDX` 里改，改了要**同时重训模型**

---

## 五、调参思路

| 现象 | 原因 | 办法 |
|---|---|---|
| 一个词被连续触发好几次 | 冷却太短 | 调大 `--thr` 或在 `PipelineConfig` 里加大 `cooldown_sec` |
| 动作做完了还没输出 | 驻留帧数要求太高 | 减小 `min_steps`（默认 4 次决策 ≈ 12 帧） |
| 转场时乱报 | 窗口跨了两个动作 | 减小 `seq_len`，或提高阈值让模型更保守 |
| 延迟大 | 窗口 40 帧 @25fps = 1.6s | 减小 `seq_len`；代价是短动作识别变弱 |
| 画面里没人也在报 | 缺 `_idle` 负样本 | 补采 idle，并确认 `pose_quality` 生效 |

`seq_len=40 / stride=3` 是"1.6 秒窗口、约 120ms 决策一次"的默认平衡点。

**训练窗口必须和线上一致（踩过的坑）**：线上每帧看到的永远是"以当前时刻结尾"的窗口 `[t-40, t]`，动作在窗口里的前后位置随说话人快慢变化。如果训练用居中裁剪，模型学到的是"动作在正中间"，线上就大概率不触发——本项目实测：居中裁剪训练 val_acc 100%，但三词连演只能识别出 1 个；改成 `dataset._tail_window` 的随机尾窗后，三词全部按序触发。
所以：**验证集也用尾窗**（`ClipDataset(window_mode="tail")` 对非训练模式取 `fix_length(mode="tail")`），这样离线指标才和线上对得上。

---

## 六、性能参考（CPU，i5 级别）

| 环节 | 耗时 |
|---|---|
| MediaPipe Holistic（tasks 后端） | 25–40 ms/帧 |
| 归一化 + 模型推理（1.02M 参数） | 3–6 ms/次（每 stride 帧一次） |
| 整体 | 摄像头 25fps 下可实时，CPU 单核占用约 70% |

瓶颈在骨架提取而不是识别模型——这也是为什么"先骨架后识别"的路线在工程上更划算。

---

## 七、常见问题

**`mediapipe` 装不上 / 导入报错**
- mediapipe 对 Python 版本敏感，**推荐 3.10–3.12**。3.13 上只有 mediapipe 1.x（仅 `tasks` API），本项目的 `extractor.py` 已经兼容，不用改代码。
- 如果 `mp.solutions` 不存在但 `mp.tasks` 存在，会自动走 `tasks` 并下载 13MB 的 `holistic_landmarker.task` 到 `~/.cache/signflow/`。内网环境可手动下载后 `--model-path` 指定。

**摄像头打不开**
- Windows 上默认用 `CAP_DSHOW`，打不开会退回默认后端；仍失败就换 `--source 1`（外接摄像头序号）。
- 被其它程序占用（会议软件）也会失败，先关掉。

**识别结果全是同一个词**
- 十有八九是数据没采够或采得太单一；先看训练输出的验证准确率，低于 70% 就补数据。
- 也可能是 `_idle` 缺失导致模型退化，补上再训。

**导出的 mp4 打不开 / 网页里播不了**
- `cv2.VideoWriter` 的 `mp4v` 是 MPEG-4 Part 2，**Chrome / 预览面板不认**。`tools/make_demo.py` 里的 `VideoSink` 会优先调 `imageio-ffmpeg` 编 H.264（装了就直接可用：`pip install imageio-ffmpeg`），没有才退回 `mp4v`。
- 手工转码：`ffmpeg -i out.mp4 -c:v libx264 -pix_fmt yuv420p -movflags +faststart out_h264.mp4`。

---

## 八、已知限制（写在报告里更实在）

1. **闭集识别**：只认识训练时出现过的词，没有"未知词"能力。
2. **写死的窗口**：动作必须在 1.6 秒左右完成，过快/过慢都会掉点。真正的连续手语需要 CTC 或对齐模块。
3. **无语法建模**：本模块只出词序列，语法和语序由下游 seq2seq 负责。
4. **单一种手语**：词表是自采的，不区分方言/地区手语变体。

后续升级路径：把 `model.py` 换成 ST-GCN++（PYSKL）→ 再接 CTC 做连续识别 → 再接 mT5 做 gloss→text。
