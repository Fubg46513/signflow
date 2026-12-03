"""seq2seq 的输出 → TTS（Piper）的接口层。

为什么单独一层：模型和 TTS 往往不在同一台机器/同一个环境里。
你们的 Piper 跑在 Windows 的 `piper-tts` conda 环境（Python 3.10，CPU，22050Hz 中文音色），
模型跑在 Linux 容器（Python 3.11 + torch）。两边唯一的耦合点就是**一段纯文本**。

所以这里把"耦合点"显式定义成一个 JSON（job），并提供两条对接路径：

  最小对接（零改动）：
      我们把最终句子写进 `tts/input.txt`，对方的 play_tts.py 原样就能读。

  推荐对接（分句 + 时间戳 + 可对齐）：
      我们写 `tts/job.json`，对方跑 `tts_bridge.py`（本仓库提供，放到 Piper 目录即可），
      逐句合成 `output/seg_0001.wav ...` 和 `manifest.json`，字幕和音频按同一份清单对齐。

三条硬约束（对不上就会出问题）：
  1) 只送**定稿**文本。草稿还在变，送进 TTS 会反复重读（报告 §7.2）。
  2) 文本必须是**中文标点、UTF-8、无多余空格**；Piper 的 espeak `cmn` 按标点断句。
  3) 分句长度控制在 20~30 字：太长首包慢，太碎会把"吗？"这种语气拆散。
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from .data import normalize_text, num_to_chinese

JOB_VERSION = 1
DEFAULT_VOICE = "zh_CN-huayan-medium"
DEFAULT_SR = 22050

# Piper(espeak-ng) 读不出来的字符：emoji、数学符号、控制字符
_SPECIAL = re.compile(
    "[\u0000-\u001f\u007f\u200b-\u200f\u2028\u2029"          # 控制/零宽
    "\u2600-\u27bf\U0001F000-\U0001FAFF"                     # emoji / 杂项符号
    "\u2190-\u21ff\u2200-\u22ff]"                            # 箭头 / 数学
)
# markdown/代码记号，直接删（用 translate 最省事，也避免正则里的转义坑）
_STRIP_CHARS = "*#`_[]{}<>|~^\\"
_SENT_END = "。！？…；;"


def _num_to_cn(n: int) -> str:
    """1~3 位按常规读法；4 位以上按"逐位读"（2026 → 二零二六，像年份/号码）。"""
    if n >= 1000:
        return "".join("零一二三四五六七八九"[int(c)] for c in str(n))
    return num_to_chinese(n)


def prepare_text(text: str) -> str:
    """把模型输出整理成 TTS 能直接读的文本。

    注意两件事：
      1) 先用 normalize_text 而不是裸 NFKC——NFKC 会把"？，！"变成"?,!"，
         中文 voice 按标点断句会因此断错（我第一版就踩了：整句变成"吗?公司离家"）。
      2) **不**做分词、不插空格：中文 Piper 不需要空格，插了会造成不自然停顿。
    """
    s = normalize_text(str(text or ""), ensure_period=False)
    s = re.sub(r"\d{1,4}", lambda m: _num_to_cn(int(m.group())), s)
    s = _SPECIAL.sub("", s)
    s = s.translate(str.maketrans("", "", _STRIP_CHARS))
    # 只去掉"汉字之间"的空格；"Piper 中文"这种拉丁词边界保留一个空格
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", s)
    if s and s[-1] not in "。！？…":
        s += "。"
    return s


def split_for_tts(text: str, max_chars: int = 24, min_chars: int = 4) -> list[str]:
    """按标点切成适合逐句合成的片段。

    策略：先按句末标点切；单句仍超长再按逗号切；太短的碎片并入前一段，
    避免把"……吗？"切成"……吗"和"？"两段，让语气垮掉。
    """
    text = prepare_text(text)
    if not text:
        return []

    pieces: list[str] = []
    buf = ""
    for ch in text:
        buf += ch
        if ch in _SENT_END:
            if buf.strip():
                pieces.append(buf.strip())
            buf = ""
    if buf.strip():
        pieces.append(buf.strip())

    # 二级切分：仍然过长的句子按逗号/顿号切
    refined: list[str] = []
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

    # 合并过短片段
    merged: list[str] = []
    for p in refined:
        if merged and len(p) < min_chars and len(merged[-1]) + len(p) <= max_chars:
            merged[-1] += p
        else:
            merged.append(p)
    return merged


@dataclass
class TTSJob:
    """给 TTS 侧的工单。字段只增不改，保证旧脚本还能读新文件。"""

    voice: str = DEFAULT_VOICE
    sample_rate: int = DEFAULT_SR
    segments: list[dict] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def add(self, text: str, sent_idx: int = 0, conf: float | None = None,
            t_start: float | None = None, t_end: float | None = None) -> None:
        for piece in split_for_tts(text):
            self.segments.append({
                "id": f"seg{len(self.segments) + 1:04d}",
                "text": piece,
                "sent_idx": sent_idx,
                "conf": conf,
                "t_start": t_start,
                "t_end": t_end,
            })

    def to_dict(self) -> dict:
        return {"version": JOB_VERSION, "voice": self.voice, "sample_rate": self.sample_rate,
                "n_segments": len(self.segments), "segments": self.segments, "meta": self.meta}

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
        return path

    def save_plain(self, path: str | Path) -> Path:
        """最小对接：对方 play_tts.py 直接读这个文件。"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(s["text"] for s in self.segments) + "\n", encoding="utf-8")
        return path


def load_job(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- Piper 合成
class PiperSynthesizer:
    """在**装了 piper-tts 的环境**里才能用（他们那台 Windows / conda piper-tts）。

    用法：
        synth = PiperSynthesizer(r"C:\\PiperTTS\\models\\zh_CN-huayan-medium.onnx")
        manifest = synth.synthesize_job("tts/job.json", "output")
    """

    def __init__(self, model_path: str | Path, voice: str = DEFAULT_VOICE) -> None:
        self.model_path = str(model_path)
        self.voice_name = voice
        try:
            from piper import PiperVoice  # noqa: F401
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(
                "没装 piper-tts。请在 piper-tts 的 conda 环境里运行：\n"
                "    conda activate piper-tts\n"
                "    python -m pip install piper-tts\n"
                f"（原始错误：{e}）"
            ) from e
        from piper import PiperVoice

        self.voice = PiperVoice.load(self.model_path)

    def synthesize_text(self, text: str, out_path: str | Path) -> Path:
        import io
        import wave

        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            self.voice.synthesize_wav(prepare_text(text), w)
        out_path.write_bytes(buf.getvalue())
        return out_path

    def synthesize_job(self, job_path: str | Path, out_dir: str | Path,
                       gap_ms: int = 120) -> dict:
        """逐段合成，返回 manifest（含每段路径、时长、字数、耗时）。"""
        import time
        import wave

        job = load_job(job_path)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for seg in job.get("segments", []):
            t0 = time.perf_counter()
            p = out_dir / f"{seg['id']}.wav"
            self.synthesize_text(seg["text"], p)
            with wave.open(str(p)) as w:
                frames, rate = w.getnframes(), w.getframerate()
            rows.append({**seg, "wav": str(p), "sample_rate": rate,
                         "duration_sec": round(frames / rate, 3),
                         "synth_ms": round((time.perf_counter() - t0) * 1000, 1)})
        manifest = {"version": JOB_VERSION, "voice": job.get("voice"), "output_dir": str(out_dir),
                    "segments": rows,
                    "total_audio_sec": round(sum(r["duration_sec"] for r in rows), 3),
                    "total_synth_sec": round(sum(r["synth_ms"] for r in rows) / 1000, 3)}
        (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1),
                                               encoding="utf-8")
        return manifest


def concat_wavs(manifest_path: str | Path, out_path: str | Path, gap_ms: int = 120) -> Path:
    """把分段 WAV 拼成一个整段（中间插静音），给"整句回放"用。"""
    import wave

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_path), "wb") as out:
        params_set = False
        for seg in manifest["segments"]:
            with wave.open(seg["wav"]) as w:
                if not params_set:
                    out.setparams(w.getparams())
                    params_set = True
                    nch, width, rate = w.getnchannels(), w.getsampwidth(), w.getframerate()
                out.writeframes(w.readframes(w.getnframes()))
            out.writeframes(b"\x00" * int(rate * gap_ms / 1000) * width * nch)
    return out_path


if __name__ == "__main__":  # 自测：不需要 piper，只验证切分与文本整理
    demo = "他今年四岁。苹果是你买的吗？公司离家很远，她为什么不打车？这个句子特别长，需要按逗号继续切分，否则首包会很慢。"
    for i, s in enumerate(split_for_tts(demo)):
        print(f"{i}: [{len(s):2d}字] {s}")
    print("数字:", prepare_text("我 2026 年要去 3 次"))
    print("标题符号:", prepare_text("## 结论：**很好** ![图](a.png) 😀"))

