# signflow on AutoDL —— 一键跑通 CSL-Daily 手语识别

> 迁移清单、Linux 兼容性改动、数据下载的三种方式，见同目录 **`MIGRATION.md`**。

骨架关键点 → CTC 连续手语识别（gloss 序列），CSL-Daily 全量 **2000 词表**。

---

## 1. 上传与解压

```bash
# 本地
scp -P <端口> signflow_autodl.zip root@<实例地址>:/root/autodl-tmp/

# AutoDL 上
cd /root/autodl-tmp && unzip -q signflow_autodl.zip && cd signflow
```

> 一定要放 `/root/autodl-tmp`（数据盘），全量 pose 约 28 GB，系统盘只有 30 GB 放不下。

## 2. 装环境（一次，不下载 torch）

镜像的 PyTorch 已装在 base（python 3.12）里，别为 3.10 重下 torch：

```bash
bash make_env.sh                        # venv 继承 base 的 torch，0 下载
source /root/autodl-tmp/venv/bin/activate
bash setup_env.sh                       # 只补 opencv/pillow/imageio-ffmpeg/huggingface_hub
```

`setup_env.sh` 缺什么装什么、不升级已有包（升级 numpy 会让 base 的 opencv 报 ABI 错）。
mediapipe 可选：`SKIP_MEDIAPIPE=1 bash setup_env.sh`（官方 pose 路线用不到）。

## 3. 先跑分片验证（约 1.3 GB / 5 分钟）

```bash
bash run_all.sh shard
```

这一步做四件事，任何一步失败都会立刻停下来报错：

1. 下 `poses/0000` 分片（1000 个 `.pose`）
2. 把 `.pose` 转成工程用的 `npz` 关键点
3. 体检：可用样本数、帧数、手部检出率
4. 500 词 / 6 轮冒烟训练，确认 GPU 版 loss 正常下降

**看到 `[完成] 新转 1000 跳过 0 失败 0` 就说明解析成功。**

## 4. 再跑全量

```bash
tmux new -s train                      # 断连会杀前台进程，务必放 tmux
nohup bash run_all.sh all > train_all.log 2>&1 &
tail -f train_all.log
```

全量阶段：下 20654 个 `.pose`（约 28 GB）→ 转换 → 生成 2000 词表与 plan → 训 200 轮。

---

## 数据说明（为什么用官方 pose 而不是自己提）

镜像是 **GloSL v0.2**，pose 由 `mediapipe-holistic` 在**已裁剪到说话人**的片段上跑出来。实测同一片段：

| 部位 | 官方 pose | 自己用 MediaPipe 提 |
|---|---|---|
| 躯干 | 100% | 100% |
| 左手 | 25–38% | 0–13% |
| 右手 | 37–54% | 13–35% |

**手部检出率是自提的 2–3 倍**，而且 20654 个文件全是现成的，省掉约 2 小时的提取。这是换用官方 pose 的唯一理由，也是目前最大的瓶颈所在（手指仍然只有约一半帧有效，见 `diagnostics/summary.json` 的 `pose_quality`）。

### `.pose` 二进制格式（逆向结果，`tools/pose_convert.py` 已实现）

```
头部 14213 字节（固定 543 点名字表）：
  f32 version(0.2)
  u16 width, height            <- 坐标就是这套像素坐标
  u16 ?, u16 n_components(4)
  逐组件：u16 名长+名, u16 布局长+布局("XYZC"), u16 A, u16 B, u16 C,
          然后 A 个 (u16 名长+点名)
帧数据：每帧 543 点 × 3 个 float32 = 6516 字节
  点序：pose(33) -> face(468) -> 左手(21) -> 右手(21)
  缺失点写成 (0,0,0)，所以置信度由"是否全零"推出（0/1）
  文件 40fps（视频 30fps，帧数比恒为 4:3），转换时重采样到 15fps
  少数文件尾部多 543 个 float（逐点平均置信度），按整除法忽略
```

顺手记一下踩过的坑：`poses/<bucket>/` 的 bucket **不是** id 前缀推导出来的，是分配顺序，所以只能靠 `hf download --include "poses/*"` 或列目录 API 拿路径。

## 词表（2000 词，闭集）

镜像里**没有官方词表文件**（`splits/glosl_v1.csv` 只是 `id,split` 映射），2000 词表由 train 标注的去重 gloss 固化而来：

- 2000 个词，train 词实例 133,714，平均 7.27 词/句
- **dev/test 词表外词 0 个**，WER 不会被 OOV 污染
- 排序：词频降序 + 同频按 Unicode 升序（确定性，重复生成 md5 一致）
- `data/csl/vocab_2000.csv` 已在包内，用 `--vocab-file` 复现，**别让脚本重新推导**，否则 id 漂移会让训好的权重失效

频率长尾：`我(5180) 他(3243) 你(2693) …`，`≤2 次 53 词 / ≤10 次 548 词 / ≤50 次 1431 词`；24 个纯数字 gloss（手语数字手形相近，想去掉加 `--exclude-digits`）。

## 训练要点

- **`--max-frames 512`**：最长片段 898 帧 → 15fps 后 449 帧。`CslDataset` 是"截帧但保留完整标签"，一旦截断 CTC 对齐就坏，512 能盖住。
- **`--hidden 384`**：2001 类（2000 词 + blank）下模型约 3.54M 参数；80 词版只有 0.96M。
- **不要开 `--rnn`**：加 BiLSTM 后未做 `pack_padded_sequence`，batch 里补齐的零帧会污染反传，连 64 条样本都拟合不了。
- 全部 18401 条都满足 `T ≥ 2L+1`，时间维度没有无解样本。

## 目录

```
signflow/          核心包（keypoints/normalize/ctc/extractor/pipeline/decoder…）
tools/
  pose_convert.py  官方 .pose -> npz（本包新增，已逆向并验证）
  csl_plan_full.py 全量 plan + 2000 词表生成（本包新增）
  csl_train.py     CTC 训练
  csl_prepare.py   视频路线：选样本/下载视频/MediaPipe 提点
  csl_demo.py      渲染演示视频（吐词 + top-k 真实概率）
run_all.sh         一键入口
data/csl/          annotations.csv（全量 20654 句）+ vocab_2000.csv
```

## 常见问题

**报 `: invalid option name set: pipefail`**
脚本换行符被 Windows 改成了 CRLF，bash 把行尾 `\r` 当成选项名的一部分。就地修：

```bash
sed -i 's/\r$//' setup_env.sh run_all.sh
```

**下载卡住 / 报 401**
`export HF_ENDPOINT=https://hf-mirror.com`（脚本已默认设置），并确认 `pip install -U huggingface_hub`。

**转换报 `帧数为 0`**
说明该文件头部比 14213 长。跑 `python tools/pose_convert.py --check <file>.pose` 看头部与帧数，把日志发我。

**显存不够**
降 `BATCH`（32→16→8），不要降 `HIDDEN`。

**想换成视频路线（自己提关键点）**
`bash run_all.sh download` 之后改用 `python tools/csl_prepare.py extract --procs 16 --stride 2`。官方原视频需在 <https://ustc-slr.github.io/datasets/> 签协议申请；报告里引用数据集请按官方口径（18401/1077/1176 句、2000 词、10 位手语者）。
