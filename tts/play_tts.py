from pathlib import Path
import io
import wave
import sys

from piper import PiperVoice


# ==========================================================
# Piper TTS 播放程序
# 项目目录：C:\PiperTTS
# 输入文本：C:\PiperTTS\input.txt
# 模型文件：C:\PiperTTS\models\zh_CN-huayan-medium.onnx
# 输出音频：C:\PiperTTS\output\playback.wav
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "zh_CN-huayan-medium.onnx"
INPUT_PATH = BASE_DIR / "input.txt"
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_PATH = OUTPUT_DIR / "playback.wav"


def main():
    print("=" * 55)
    print("             Piper 中文 TTS 语音播放")
    print("=" * 55)

    # 1. 检查模型文件
    if not MODEL_PATH.is_file():
        print(f"[错误] 找不到 Piper 模型：\n{MODEL_PATH}")
        print("请确认模型文件已放入 models 文件夹。")
        return 1

    # 2. 检查并读取输入文本
    if not INPUT_PATH.is_file():
        print(f"[错误] 找不到输入文本文件：\n{INPUT_PATH}")
        print("请在项目根目录创建 input.txt，并写入要合成的中文文本。")
        return 1

    try:
        text = INPUT_PATH.read_text(encoding="utf-8-sig").strip()
    except UnicodeDecodeError:
        print("[错误] input.txt 不是有效的 UTF-8 编码。")
        print("请用记事本打开 input.txt，另存为 UTF-8 编码后重试。")
        return 1

    if not text:
        print("[错误] input.txt 内容为空。")
        print(f"请在以下文件中输入文本并保存：\n{INPUT_PATH}")
        return 1

    print("\n读取到的文本：")
    print("-" * 55)
    print(text)
    print("-" * 55)

    # 3. 加载模型
    print("\n正在加载 Piper 中文模型，请稍候...")
    try:
        voice = PiperVoice.load(str(MODEL_PATH))
    except Exception as exc:
        print(f"[错误] 模型加载失败：{exc}")
        return 1

    print("模型加载成功！")

    # 4. 合成音频并保存 WAV
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    audio_buffer = io.BytesIO()

    print("\n正在生成语音...")
    try:
        with wave.open(audio_buffer, "wb") as wav_file:
            voice.synthesize_wav(text, wav_file)

        wav_bytes = audio_buffer.getvalue()
        OUTPUT_PATH.write_bytes(wav_bytes)
    except Exception as exc:
        print(f"[错误] 语音合成失败：{exc}")
        return 1

    print(f"语音生成成功，已保存到：\n{OUTPUT_PATH}")

    # 5. 通过 sounddevice 播放
    try:
        import numpy as np
        import sounddevice as sd
    except ImportError:
        print("\n[提示] 未安装 numpy 或 sounddevice。")
        print("WAV 文件已成功生成，但无法自动播放。")
        print("可在 piper-tts 环境中运行：")
        print("conda install -c conda-forge numpy python-sounddevice -y")
        return 0

    try:
        with wave.open(str(OUTPUT_PATH), "rb") as wav_file:
            channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            sample_rate = wav_file.getframerate()
            frame_count = wav_file.getnframes()
            frames = wav_file.readframes(frame_count)

        if sample_width != 2:
            print(
                f"\n[提示] 当前 WAV 采样位宽为 {sample_width * 8} bit，"
                "本脚本的直接播放部分目前按 16-bit PCM 处理。"
            )
            print("WAV 文件已生成，请使用系统播放器打开。")
            return 0

        audio = np.frombuffer(frames, dtype=np.int16)

        if channels > 1:
            audio = audio.reshape(-1, channels)

        print("\n正在播放语音...")
        sd.play(audio, samplerate=sample_rate)
        sd.wait()
        print("播放完成！")

    except Exception as exc:
        print(f"\n[提示] WAV 已生成，但自动播放失败：{exc}")
        print("请检查 Windows 默认扬声器/耳机和音频输出设备。")
        print("也可以双击 playback.wav 手动播放。")

    print("\n任务完成。")
    return 0


if __name__ == "__main__":
    try:
        exit_code = main()
    except KeyboardInterrupt:
        print("\n用户中断程序。")
        exit_code = 130
    except Exception as exc:
        print(f"\n发生未预期错误：{exc}")
        exit_code = 1

    input("\n按 Enter 键退出...")
    sys.exit(exit_code)
