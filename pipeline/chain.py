"""SignFlow 三段链路的统一入口：骨架 → gloss → 中文句子 → 语音。

三个子项目各有自己的目录约定和加载方式，日常开发不需要每次都重写一遍
`sys.path` 和模型加载。这里把它们包成一个对象，拿到 clip id 就能跑完：

    from pipeline.chain import SignFlowChain

    chain = SignFlowChain()
    r = chain.run("S000708_P0008_T00")
    print(r["gloss"])        # ['我们', '公交车', '去', '学校']
    print(r["sentence"])     # 我们坐公交车回学校。
    chain.save_wav(r, "out.wav")

也可以只喂 gloss（比如接你自己训的识别器，或做纯文本回归测试）：

    r = chain.run_gloss(["苹果", "买", "你"])

返回的 dict 里带 `timings`，三段耗时分开记，方便定位瓶颈。
"""

from __future__ import annotations

import io
import sys
import time
import wave
from pathlib import Path

import numpy as np

SUITE = Path(__file__).resolve().parent.parent
SLR, G2T, TTS = SUITE / "slr", SUITE / "g2t", SUITE / "tts"

for p in (str(SLR), str(SLR / "tools"), str(G2T)):
    if p not in sys.path:
        sys.path.insert(0, p)

DEFAULT_WEIGHTS = SLR / "weights" / "csl_full.pt"
DEFAULT_PLAN = SLR / "data" / "csl" / "plan_full.json"
DEFAULT_POSE = SLR / "data" / "csl" / "pose_full"
DEFAULT_VIDEOS = SLR / "data" / "csl" / "videos"
DEFAULT_G2T = G2T / "model" / "best.pt"
DEFAULT_PIPER = TTS / "models" / "zh_CN-huayan-medium.onnx"

DEFAULT_CLIPS = [
    "S000708_P0008_T00",
    "S006995_P0000_T00",
    "S000468_P0004_T00",
    "S000201_P0008_T00",
    "S001509_P0008_T00",
]


class SignFlowChain:
    """三个模型一次性加载，之后每调一次 run 只做推理。"""

    def __init__(self, weights: str | Path | None = None,
                 g2t_ckpt: str | Path | None = None,
                 piper_model: str | Path | None = None,
                 device: str = "auto", beam: int = 4, window: int = 120,
                 lookahead: int = 30) -> None:
        self.beam = beam
        self.window, self.lookahead = window, lookahead
        self.weights = Path(weights or DEFAULT_WEIGHTS)
        self.g2t_ckpt = Path(g2t_ckpt or DEFAULT_G2T)
        self.piper_model = Path(piper_model or DEFAULT_PIPER)
        self.device = device

        for label, p in (("SLR 权重", self.weights), ("G2T 权重", self.g2t_ckpt),
                         ("Piper 模型", self.piper_model)):
            if not p.exists():
                raise FileNotFoundError(f"{label}不存在：{p}")

        from signflow.ctc import load_ctc
        from g2t.stream import make_translator

        self.model, self.bank, self.meta = load_ctc(str(self.weights))
        self.fps_out = float(self.meta.get("fps", 15.0))
        self.translate, self.g2t_ck = make_translator(str(self.g2t_ckpt), device=device)

        self.voice = None
        self.sr = 22050
        try:
            from piper import PiperVoice

            self.voice = PiperVoice.load(str(self.piper_model))
            self.sr = int(self.voice.config.sample_rate)
        except Exception as e:  # noqa: BLE001
            # TTS 是可选的：只想要文本时不该因为没装 piper 就起不来
            print(f"[warn] TTS 不可用（{type(e).__name__}: {e}），将只输出文本")

    # ------------------------------------------------------------ 单段推理
    def run(self, clip_id: str, pose_dir: str | Path | None = None,
            stride: int = 2) -> dict:
        """一条 clip 跑完整链路。pose_dir 默认 slr/data/csl/pose_full。"""
        import csl_demo as D
        from signflow.ctc import ctc_greedy_decode
        from signflow.normalize import normalize_sequence

        pose_dir = Path(pose_dir or DEFAULT_POSE)
        npz = pose_dir / f"{clip_id}.npz"
        if not npz.exists():
            raise FileNotFoundError(f"骨架不存在：{npz}")

        kps = np.asarray(np.load(npz)["kps"], dtype=np.float32)
        t0 = time.perf_counter()
        probs = D.streaming_probs(self.model, D.torch_tensor(normalize_sequence(kps)),
                                  window=self.window, lookahead=self.lookahead)
        t_asr = time.perf_counter() - t0

        events = [e for e in ctc_greedy_decode(probs, self.bank, self.fps_out)
                  if not e["is_other"]]
        out = self._from_events(events, t_asr)
        out.update({"clip": clip_id, "frames": int(kps.shape[0])})
        return out

    def run_gloss(self, gloss: list[str], conf: float = 1.0, dur: float = 0.45) -> dict:
        """只给 gloss 时跳过识别，直接翻译 + 合成。"""
        events = [{"gloss": g, "conf": conf, "start": i * dur, "end": (i + 1) * dur}
                  for i, g in enumerate(gloss)]
        out = self._from_events(events, 0.0)
        out.update({"clip": None, "frames": 0})
        return out

    def _from_events(self, events: list[dict], t_asr: float) -> dict:
        items = [{"gloss": e["gloss"], "conf": float(e.get("conf", 1.0)),
                  "dur": max(0.05, float(e.get("end", 0)) - float(e.get("start", 0)))}
                 for e in events]

        t0 = time.perf_counter()
        sentence = self.translate(items, self.beam) if items else ""
        t_g2t = time.perf_counter() - t0

        pcm = np.zeros(0, dtype=np.int16)
        t_tts = 0.0
        if self.voice is not None and sentence:
            from g2t.tts import prepare_text

            t0 = time.perf_counter()
            pcm = self.speak(prepare_text(sentence))
            t_tts = time.perf_counter() - t0

        return {
            "gloss": [e["gloss"] for e in events],
            "conf": [float(e.get("conf", 1.0)) for e in events],
            "sentence": sentence,
            "pcm": pcm,
            "sr": self.sr,
            "timings": {"asr": round(t_asr, 4), "g2t": round(t_g2t, 4), "tts": round(t_tts, 4)},
        }

    # ------------------------------------------------------------ 工具
    def speak(self, text: str) -> np.ndarray:
        """文本 → 16-bit PCM。text 应已过 g2t.tts.prepare_text。"""
        if self.voice is None:
            raise RuntimeError("Piper 未加载，无法合成")
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            self.voice.synthesize_wav(text, w)
        raw = buf.getvalue()
        with wave.open(io.BytesIO(raw)) as r:
            if r.getframerate() != self.sr:
                raise RuntimeError(f"采样率不一致 {r.getframerate()} != {self.sr}")
            return np.frombuffer(r.readframes(r.getnframes()), dtype=np.int16).copy()

    def save_wav(self, result: dict, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        pcm = result["pcm"]
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(result["sr"])
            w.writeframes(pcm.astype(np.int16).tobytes())
        return path


def _main() -> None:
    import argparse
    import json

    ap = argparse.ArgumentParser(description="跑一条 clip 的完整链路")
    ap.add_argument("clip", nargs="?", default=DEFAULT_CLIPS[0])
    ap.add_argument("--gloss", default="", help="逗号分隔的 gloss，给了就跳过识别")
    ap.add_argument("--wav", default="", help="把语音存成 wav")
    args = ap.parse_args()

    chain = SignFlowChain()
    r = chain.run_gloss([g.strip() for g in args.gloss.split(",") if g.strip()]) \
        if args.gloss else chain.run(args.clip)

    print(f"gloss   : {' '.join(r['gloss'])}")
    print(f"句子    : {r['sentence']}")
    t = r["timings"]
    print(f"耗时    : 识别 {t['asr']:.2f}s · 翻译 {t['g2t'] * 1000:.0f}ms · 合成 {t['tts'] * 1000:.0f}ms")
    print(f"音频    : {r['pcm'].size / max(r['sr'], 1):.2f}s @ {r['sr']}Hz")
    if args.wav:
        print("已保存  :", chain.save_wav(r, args.wav))
    print(json.dumps({"gloss": r["gloss"], "sentence": r["sentence"], "timings": t},
                     ensure_ascii=False))


if __name__ == "__main__":
    _main()
