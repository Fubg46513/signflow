# 服务器（Linux / AutoDL）迁移与运行

本包已按 Linux 修过一遍，**直接解压即可跑**，不需要再改路径。

## 0. 只需要这些文件（约 790 KB）

```
run_all.sh  setup_env.sh  requirements.txt          # 入口与环境
signflow/                                            # 核心包（含 fonts.py，Linux 字体回退）
tools/                                               # pose_convert / csl_plan_full / csl_train / csl_demo
data/csl/annotations.csv                             # 20 654 句标注（下载后会被镜像版覆盖，内容一致）
data/csl/vocab_2000.csv                              # 固定词表，保证 id 不漂移
```

**不要带**：`data/csl/videos/`（6.3 GB）、`data/csl/pose/*.npz`、`bin/ffmpeg.exe`（Windows 二进制）、
`demo/`、`web/`、`__pycache__`。数据全部在服务器上重新下载（见下）。

## 1. 上传

```bash
scp -P <端口> signflow_autodl.zip root@<实例地址>:/root/autodl-tmp/
cd /root/autodl-tmp && unzip -q signflow_autodl.zip && cd signflow
sed -i 's/\r$//' run_all.sh setup_env.sh   # 只在上传工具把换行改成 CRLF 时才需要
```

## 2. 装环境（一次，1~2 分钟，不下载 torch）

镜像自带的 PyTorch + CUDA 是和主机驱动配好的，装在 base（python 3.12）里。
`conda create -n xxx python=3.10` 会得到空环境，torch 要重下约 2 GB —— 没必要。

```bash
bash make_env.sh                        # 建 venv，继承 base 的 site-packages（torch 不重下）
source /root/autodl-tmp/venv/bin/activate
bash setup_env.sh                       # 缺才装：opencv / pillow / imageio-ffmpeg / hf_hub
```

自检应打印 `torch 2.8.0  cuda=True  <卡名>  显存 xx GB`。
`cuda=False` 说明镜像 CUDA 版本高于主机驱动 → 换 cu121/cu124 的镜像，别 pip 重装 torch。

其它两种做法（按需）：`conda create -n signflow --clone base -y`（硬链接，不下载，占系统盘 5~7 GB）；
或直接用 base 不建环境。原理与副作用见 `hand_sign/docs/迁移到服务器.md` 4.1 节。

## 3. 下载数据集（服务器上用命令拉，约 28 GB）

```bash
export HF_ENDPOINT=https://hf-mirror.com          # 国内镜像，脚本已默认设置
bash run_all.sh download                          # = snapshot_download("pedroodb/glosl-csldaily")
```

它实际执行的是（断点续传，中断后重跑会跳过已下好的文件）：

```python
from huggingface_hub import snapshot_download
snapshot_download("pedroodb/glosl-csldaily", repo_type="dataset",
                  allow_patterns=["annotations.csv", "splits/*", "poses/*"],
                  local_dir="/root/autodl-tmp/csl/raw", max_workers=16)
```

> 别用 `hf download ... --include "a" "b"`：新版 CLI 的 `--include` 只吃一个值，多写的会被当成
> 文件名，`annotations.csv` 被静默丢弃。脚本走 Python API，行为稳定。

磁盘规划：`.pose` 原始 28 GB + 转好的 `npz` 约 0.4 GB（float16、平均 17 KB/段）。
放 `/root/autodl-tmp`（数据盘），系统盘只有 30 GB。

## 4. 先跑分片（约 5 分钟，验证解析 + GPU 收敛）

```bash
bash run_all.sh shard        # 1000 个 pose → npz → 500 词/6 轮冒烟训练
```

看到 `[完成] 新转 1000 跳过 0 失败 0` 和 `dev WER` 在往下走，再上全量。
记下冒烟阶段打印的 `ep 6 ... 12s` 这类每轮耗时，乘 `18401/1000` 就是全量每轮的真实时间。

## 5. 全量训练

```bash
tmux new -s train
EPOCHS=120 BATCH=48 HIDDEN=384 DEVICE=auto DL_WORKERS=8 \
  nohup bash run_all.sh all > train_all.log 2>&1 &
tail -f train_all.log
```

- `DEVICE=auto`：有卡用卡。**旧版脚本没写 device，全部跑在 CPU 上**，这是搬到服务器最容易踩的坑，已修。
- `DL_WORKERS=8`：DataLoader 读 npz 的进程数（Linux fork 安全），CPU 侧不喂饱会拖慢 GPU。
- 显存：batch 48 / hidden 384 / 2001 类，约 2~3 GB，24 GB 卡随便跑；OOM 就降 `BATCH`，别降 `HIDDEN`。
- 产物：`weights/csl_full.pt`（最优 WER 时的权重，已存成 CPU 副本，换机器可直接 `load_ctc`）
  + `weights/csl_full.history.json`（逐评估点的 loss/WER/输出长度）。

## 6. 回传（只回小文件）

```bash
# 服务器
tar czf back.tgz weights/csl_full.pt weights/csl_full.history.json data/csl/plan_full.json
# 本地
scp -P <端口> root@<实例地址>:/root/autodl-tmp/signflow/back.tgz .
```

## Linux 兼容性：这次改了什么

| 问题 | 原来的写法 | Linux 后果 | 处理 |
|---|---|---|---|
| shell 换行 | zip 里 `.sh` 是 CRLF | ``: invalid option name set: pipefail`` | 源文件转 LF，`run_all.sh` 开头加自愈 |
| 训练设备 | `csl_train.py` 全程没有 `.to(device)` | 有 GPU 也只跑 CPU，200 轮要几天 | 加 `--device auto`，模型/张量/CTCLoss 全部上卡 |
| 中文字体 | `C:/Windows/Fonts/msyh.ttc` 写死 | `OSError: cannot open resource`，渲染直接崩 | 新增 `signflow/fonts.py` 按平台查找 + 退回默认字体 |
| ffmpeg | `bin/ffmpeg.exe` | 无法执行 | 走 `imageio_ffmpeg` 自动取平台二进制（脚本已如此） |
| 视频编码 | `cv2.VideoWriter(..., "mp4v")` | 部分无 GUI 环境缺编码器 | 先试 ffmpeg 管道出 H.264，失败才退回 mp4v |
| 多进程 | `ProcessPoolExecutor` | Windows 需 `__main__` 保护，Linux 无此问题 | 无需改，**服务器上可以放心开 workers** |

其余（`pathlib` 路径、`encoding="utf-8"`、无 `os.startfile` / `cv2.imshow` / 注册表调用）本来就跨平台。
