"""tts_bridge.py —— 把 seq2seq 的文本交给 Piper 合成（TTS 那一侧的单文件适配器）。

**这个文件是给负责 TTS 的同学/那台 Windows 机器用的**：复制到 `C:\\PiperTTS\\` 下即可，
不需要改他们的 play_tts.py，也不依赖本仓库的其他代码（只依赖 piper-tts）。

它比他们原来的 play_tts.py 多做三件事（正是实时系统需要的）：
  1. **分句**：把长文本按标点切成 20~30 字的片段，首包更快、字幕好对齐；
  2. **产出清单**：`output/tts/manifest.json` 记录每段的文本、时长、合成耗时；
  3. **可拼接**：`--full` 把分段合成一条完整 WAV（中间插静音）。

用法（在 piper-tts 的 conda 环境里）：

    # A. 接我们生成的 job.json（推荐）
    python tts_bridge.py --job tts/job.json --out output/tts --full

    # B. 只接纯文本（等价于他们现在的 input.txt，但会自动分句）
    python tts_bridge.py --input input.txt --out output/tts --full

    # C. 合成完顺便播放
    python tts_bridge.py --job tts/job.json --out output/tts --play
"""

from __future__ import annotations

import argparse
import io
import json
import re
import time
import unicodedata
import wave
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = BASE_DIR / "models" / "zh_CN-huayan-medium.onnx"
_SENT_END = "。！？…；;"
_SPECIAL = re.compile("[\u0000-\u001f\u007f\u200b-\u200f\u2028\u2029\u2600-\u27bf"
                      "\U0001F000-\U0001FAFF\u2190-\u21ff\u2200-\u22ff]")
_STRIP_CHARS = "*#`_[]{}<>|~^\\"
_ASCII2CN = {",": "，", "?": "？", "!": "！", ":": "：", ";": "；", "(": "（", ")": "）",
             ".": "。", "~": "～"}
_CN = "零一二三四五六七八九"


def _num_to_cn(n: int) -> str:
    if n >= 1000:
        return "".join(_CN[int(c)] for c in str(n))
    if n < 10:
        return _CN[n]
    if n < 20:
        return "十" + (_CN[n % 10] if n % 10 else "")
    if n < 100:
        return _CN[n // 10] + "十" + (_CN[n % 10] if n % 10 else "")
    h, r = divmod(n, 100)
    s = _CN[h] + "百"
    if r == 0:
        return s
    if r < 10:
        return s + "零" + _CN[r]
    if r < 20:
        return s + "一十" + (_CN[r % 10] if r % 10 else "")
    return s + _num_to_cn(r)


def prepare_text(text: str) -> str:
    """NFKC 会把中文标点变成 ASCII，这里必须再映射回中文——否则 Piper 按标点断句会断错。"""
    s = unicodedata.normalize("NFKC", str(text or ""))
    s = "".join(_ASCII2CN.get(ch, ch) for ch in s)
    s = re.sub(r"\d{1,4}", lambda m: _num_to_cn(int(m.group())), s)
    s = _SPECIAL.sub("", s)
    s = s.translate(str.maketrans("", "", _STRIP_CHARS))
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", s)
    if s and s[-1] not in "。！？…":
        s += "。"
    return s


def split_for_tts(text: str, max_chars: int = 24, min_chars: int = 4) -> list[str]:
    text = prepare_text(text)
    if not text:
        return []
    pieces, buf = [], ""
    for ch in text:
        buf += ch
        if ch in _SENT_END:
            if buf.strip():
                pieces.append(buf.strip())
            buf = ""
    if buf.strip():
        pieces.append(buf.strip())

    refined = []
    for p in pieces:
        if len(p) <= max_chars:
            refined.append(p)
            continue
        cur = ""
        for ch in p:
            cur += ch
            if ch in "，、：,:" and len(cur) >= max_chars * 0.6:
                refined.append(cur)
                cur = ""
        if cur:
            refined.append(cur)

    merged: list[str] = []
    for p in refined:
        if merged and len(p) < min_chars and len(merged[-1]) + len(p) <= max_chars:
            merged[-1] += p
        else:
            merged.append(p)
    return merged


def synth_one(voice, text: str, out_path: Path) -> tuple[int, int]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        voice.synthesize_wav(prepare_text(text), w)
    out_path.write_bytes(buf.getvalue())
    with wave.open(str(out_path)) as w:
        return w.getnchannels(), w.getframerate()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--job", default="", help="seq2seq 生成的 job.json")
    ap.add_argument("--input", default="", help="纯文本文件（默认 input.txt）")
    ap.add_argument("--out", default="output/tts")
    ap.add_argument("--gap-ms", type=int, default=120)
    ap.add_argument("--full", action="store_true", help="额外拼出 full.wav")
    ap.add_argument("--play", action="store_true", help="合成后播放 full.wav")
    args = ap.parse_args()

    text_items: list[dict] = []
    if args.job:
        job = json.loads(Path(args.job).read_text(encoding="utf-8"))
        text_items = job.get("segments", [])
        print(f"[输入] job.json：{len(text_items)} 段，voice={job.get('voice')}")
    else:
        inp = Path(args.input) if args.input else BASE_DIR / "input.txt"
        if not inp.is_file():
            print(f"[错误] 找不到输入：{inp}")
            return 1
        raw = inp.read_text(encoding="utf-8-sig").strip()
        pieces = split_for_tts(raw)
        text_items = [{"id": f"seg{i+1:04d}", "text": p} for i, p in enumerate(pieces)]
        print(f"[输入] {inp}：切成 {len(text_items)} 段")

    if not text_items:
        print("[错误] 没有可合成的内容")
        return 1

    model = Path(args.model)
    if not model.is_file():
        print(f"[错误] 找不到模型：{model}")
        return 1
    try:
        from piper import PiperVoice
    except Exception as e:  # noqa: BLE001
        print(f"[错误] 没装 piper-tts（{e}）")
        print("       在 piper-tts 环境里：python -m pip install piper-tts")
        return 1

    print(f"[模型] 加载 {model.name} ...")
    voice = PiperVoice.load(str(model))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for item in text_items:
        t0 = time.perf_counter()
        wav = out_dir / f"{item['id']}.wav"
        ch, rate = synth_one(voice, item["text"], wav)
        with wave.open(str(wav)) as w:
            dur = w.getnframes() / w.getframerate()
        ms = (time.perf_counter() - t0) * 1000
        rows.append({**item, "wav": str(wav), "sample_rate": rate, "channels": ch,
                     "duration_sec": round(dur, 3), "synth_ms": round(ms, 1)})
        print(f"  {item['id']}  {dur:5.2f}s  {ms:6.0f}ms  {item['text']}")

    manifest = {"version": 1, "voice": model.stem, "output_dir": str(out_dir), "gap_ms": args.gap_ms,
                "segments": rows,
                "total_audio_sec": round(sum(r["duration_sec"] for r in rows), 3),
                "total_synth_sec": round(sum(r["synth_ms"] for r in rows) / 1000, 3)}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1),
                                           encoding="utf-8")
    print(f"[写出] {out_dir/'manifest.json'}  音频合计 {manifest['total_audio_sec']}s，"
          f"合成耗时 {manifest['total_synth_sec']}s")

    if args.full or args.play:
        full = out_dir / "full.wav"
        with wave.open(str(full), "wb") as out:
            params_set = False
            for r in rows:
                with wave.open(r["wav"]) as w:
                    if not params_set:
                        out.setparams(w.getparams())
                        params_set = True
                        rate, width, nch = w.getframerate(), w.getsampwidth(), w.getnchannels()
                    out.writeframes(w.readframes(w.getnframes()))
                out.writeframes(b"\x00" * int(rate * args.gap_ms / 1000) * width * nch)
        print(f"[写出] {full}")

        if args.play:
            try:
                import numpy as np
                import sounddevice as sd

                with wave.open(str(full)) as w:
                    audio = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
                    if w.getnchannels() > 1:
                        audio = audio.reshape(-1, w.getnchannels())
                    print("[播放] ...")
                    sd.play(audio, samplerate=w.getframerate())
                    sd.wait()
                    print("[播放] 完成")
            except Exception as e:  # noqa: BLE001
                print(f"[提示] 播放失败（{e}），可直接打开 {full}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


