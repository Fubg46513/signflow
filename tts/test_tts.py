
from pathlib import Path
import wave
import time

from piper import PiperVoice

# 1. 设置路径
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "zh_CN-huayan-medium.onnx"
OUTPUT_PATH = BASE_DIR / "output" / "test.wav"

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
# 输入文本路径
input_path = BASE_DIR / "input.txt"

# 2. 加载模型
print("正在加载中文 TTS 模型...")
voice = PiperVoice.load(str(MODEL_PATH))
print("模型加载成功！")

# 3. 输入中文文本
if not input_path.exists():
    raise FileNotFoundError(
        f"找不到输入文件：{input_path}"
    )

text = input_path.read_text(
    encoding="utf-8-sig"
).strip()

if not text:
    raise ValueError("输入文本为空，请检查 input.txt")

# 4. 开始语音合成
start_time = time.perf_counter()

with wave.open(str(OUTPUT_PATH), "wb") as wav_file:
    voice.synthesize_wav(text, wav_file)

inference_time = time.perf_counter() - start_time

# 5. 输出结果
print("语音生成成功！")
print(f"保存位置：{OUTPUT_PATH}")
print(f"合成耗时：{inference_time:.3f} 秒")
