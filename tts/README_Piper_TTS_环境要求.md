# Piper TTS 环境要求与部署说明（Windows）

## 1. 项目用途

本环境用于独立运行 Piper 中文文本转语音（TTS），不依赖手语识别模型，也不需要 NVIDIA GPU。
默认项目目录：`C:\PiperTTS`
默认 Conda 环境：`piper-tts`
默认中文音色：`zh_CN-huayan-medium`

## 2. 系统与硬件要求

### 必需
- 操作系统：Windows 10/11，64 位
- Python：建议 Python 3.10（通过 Conda 管理）
- Conda：Anaconda 或 Miniconda
- 处理器：支持 64 位指令集的 Intel 或 AMD CPU
- 磁盘空间：建议预留至少 1 GB，用于 Conda 环境、依赖和模型文件
- 音频输出设备：扬声器或耳机（仅在需要直接播放语音时需要）
- 网络：首次安装 Python 包和下载模型时需要；模型下载完成后可离线合成

### 推荐
- 内存：8 GB 或以上；4 GB 也可能运行，但大型程序同时运行时余量较小
- CPU：近几代 Intel Core i5 / AMD Ryzen 5 或更高
- 使用 SSD，以缩短环境加载和文件读写时间

### 不需要
- 不要求 NVIDIA GPU
- 不要求 CUDA
- 不要求联网 API 或云端语音服务

> 以上是部署建议，不是 Piper 官方公布的最低硬件门槛。实际速度取决于 CPU、系统负载和文本长度。

## 3. 软件依赖

| 组件 | 建议版本/来源 | 用途 |
|---|---|---|
| Python | 3.10 | 运行环境 |
| piper-tts | pip 安装 | Piper 语音合成引擎 |
| NumPy | conda-forge | 音频数组处理 |
| python-sounddevice | conda-forge | 通过声卡播放音频 |
| ONNX Runtime | 由 Piper 相关依赖提供/管理 | 运行 ONNX 模型 |
| wave / pathlib / io | Python 标准库 | WAV 文件和路径处理 |

推荐优先使用本目录中的 `environment.yml` 创建环境。这样 NumPy 和 SoundDevice 会从 conda-forge 获取预编译包，可减少 Windows 上 pip 源码构建的情况。

## 4. 创建 Conda 环境

在 Anaconda Prompt 或 CMD（已配置 Conda）中，进入本文件所在目录，然后运行：

```cmd
conda env create -f environment.yml
conda activate piper-tts
```

如果环境已经存在，不要重复创建。可以先运行：

```cmd
conda env list
```

若需要更新现有环境：

```cmd
conda env update -n piper-tts -f environment.yml --prune
```

## 5. 模型文件要求

需要同时准备以下两个文件：

```text
zh_CN-huayan-medium.onnx
zh_CN-huayan-medium.onnx.json
```

官方模型目录：

https://huggingface.co/rhasspy/piper-voices/tree/main/zh/zh_CN/huayan/medium

将两个文件放入：

```text
C:\PiperTTS\models\
```

注意：
- `.onnx` 是模型文件。
- `.onnx.json` 是模型配置文件。
- 两个文件应来自同一个模型版本，并放在同一目录。
- 不要修改文件扩展名。

## 6. 推荐项目结构

```text
C:\PiperTTS\
│
├── models\
│   ├── zh_CN-huayan-medium.onnx
│   └── zh_CN-huayan-medium.onnx.json
│
├── output\
├── test_tts.py
├── play_tts.py
└── tts_module.py
```

## 7. 检查安装

激活环境后运行：

```cmd
python --version
python -c "from piper import PiperVoice; print('Piper OK')"
python -c "import numpy, sounddevice; print('Audio packages OK')"
```

加载模型测试：

```cmd
python -c "from piper import PiperVoice; v=PiperVoice.load(r'C:\PiperTTS\models\zh_CN-huayan-medium.onnx'); print('Model loaded')"
```

## 8. 常见问题

### pip 卡在 Installing build dependencies
按 `Ctrl+C` 中断后，优先使用 Conda 安装音频依赖：

```cmd
conda activate piper-tts
conda install -c conda-forge numpy python-sounddevice -y
```

然后单独安装 Piper：

```cmd
python -m pip install piper-tts
```

### 找不到模型
检查模型路径是否正确，以及 `.onnx` 和 `.onnx.json` 是否都存在。

### 可以生成 WAV，但不能播放
检查 Windows 默认输出设备、耳机/扬声器连接，并验证：

```cmd
python -c "import sounddevice as sd; print(sd.query_devices())"
```

### Conda 命令无法识别
使用 Anaconda Prompt，或先确认 Anaconda/Miniconda 已正确安装。

## 9. 重要说明

- Piper 环境是独立环境，不会自动与其他 Conda 环境（例如 Uni-Sign）共享 Python 包。
- 当前配置用于生成 WAV 和本地播放；实时系统集成、异步队列和延迟优化属于后续开发工作。
- 如果项目目录不是 `C:\PiperTTS`，需要同步修改 Python 脚本或一键批处理文件中的路径。
