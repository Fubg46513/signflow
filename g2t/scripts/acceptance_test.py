"""一条命令验收：跑完打印 PASS/FAIL 清单，并写 runs/acceptance/report.json。

它是"能不能交接"的客观依据，不是又一个训练脚本。八项检查覆盖了交接时最容易被质疑的地方：

  1. 环境（Python / torch / CUDA / sacreBLEU）
  2. 核心逻辑回归测试（tests/test_core.py）
  3. 60 条真实样本能否过拟合到 BLEU-4 = 100
  4. 正式评测能否复现（beam=4，且与 sacreBLEU 一致）
  5. greedy 与 beam 的输出是否一致（解码器没写坏）
  6. TTS 文本整理与分句（不需要装 piper）
  7. HTTP 服务能否起来并正确返回一句话
  8. 延迟基准能否跑通

用法（在项目根目录，约 2~3 分钟）：

    python scripts/acceptance_test.py

全部 PASS 后再交接。任何一项 FAIL，报告里会有原因和日志路径。
"""

from __future__ import annotations

import json
import platform
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUT = ROOT / "runs" / "acceptance"
RESULTS: list[dict] = []


def record(name: str, ok: bool, detail: str = "", log: str = "") -> bool:
    RESULTS.append({"check": name, "pass": bool(ok), "detail": detail, "log": log})
    print(f"  {'[PASS]' if ok else '[FAIL]'} {name}" + (f" —— {detail}" if detail else ""))
    return ok


def sh(cmd: list[str], log_name: str, timeout: int = 900) -> tuple[int, str]:
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / log_name
    with open(log, "w", encoding="utf-8") as f:
        p = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, timeout=timeout)
    return p.returncode, str(log)


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


# ---------------------------------------------------------------- 1 环境
def check_env() -> None:
    print("\n[1/8] 环境")
    try:
        import torch
    except Exception as e:  # noqa: BLE001
        record("PyTorch 可导入", False, str(e))
        return
    record("PyTorch 可导入", True, f"torch {torch.__version__}")
    record("Python ≥ 3.9", sys.version_info >= (3, 9), platform.python_version())
    if torch.cuda.is_available():
        record("CUDA 可用", True, f"{torch.cuda.device_count()} 张卡 / {torch.cuda.get_device_name(0)}")
    else:
        record("CUDA 可用", False, "只能用 CPU（验收仍可通过，但训练会慢）")
    try:
        import sacrebleu

        record("sacreBLEU 可导入", True, sacrebleu.__version__)
    except Exception:
        record("sacreBLEU 可导入", False, "pip install sacrebleu（评测会退回内置 BLEU）")


# ---------------------------------------------------------------- 2 单测
def check_unit_tests() -> None:
    print("\n[2/8] 回归测试")
    rc, log = sh([sys.executable, "tests/test_core.py"], "unit_tests.log", timeout=300)
    record("tests/test_core.py 全绿", rc == 0, "" if rc == 0 else f"看 {log}", log)


# ---------------------------------------------------------------- 3 过拟合
def check_overfit() -> Path:
    print("\n[3/8] 60 条真实样本过拟合（约 30 秒）")
    save = OUT / "overfit60"
    rc, log = sh([sys.executable, "-m", "g2t.train", "--data", "data/demo60",
                  "--save", str(save), "--max-steps", "300", "--batch-tokens", "800",
                  "--eval-every", "60", "--patience", "100", "--noise", "none",
                  "--dropout", "0.0", "--lr", "3e-3", "--d-model", "192", "--heads", "4",
                  "--enc-layers", "2", "--dec-layers", "2", "--ffn", "512"], "overfit60.log")
    if rc != 0 or not (save / "best.pt").exists():
        record("过拟合到 BLEU-4 ≥ 99", False, f"训练失败，看 {log}", log)
        return save
    best = 0.0
    for line in (save / "train_log.jsonl").read_text(encoding="utf-8").splitlines():
        try:
            best = max(best, json.loads(line).get("dev_bleu4") or 0.0)
        except Exception:
            pass
    record("过拟合到 BLEU-4 ≥ 99", best >= 99.0, f"最好 {best:.2f}", log)
    return save


# ---------------------------------------------------------------- 4 评测
def check_evaluate(ckpt_dir: Path) -> dict:
    print("\n[4/8] 正式评测（beam=4）")
    out = OUT / "eval_dev.json"
    rc, log = sh([sys.executable, "-m", "g2t.evaluate", "--ckpt", str(ckpt_dir / "best.pt"),
                  "--data", "data/demo60", "--split", "dev", "--beam", "4",
                  "--out", str(out)], "eval.log")
    if rc != 0 or not out.exists():
        record("评测可复现", False, f"看 {log}", log)
        return {}
    met = json.loads(out.read_text(encoding="utf-8"))["metrics"]
    record("评测可复现（BLEU-4 ≥ 99）", met["BLEU-4"] >= 99.0, f"BLEU-4 {met['BLEU-4']}", log)
    if "sacreBLEU" in met:
        gap = abs(met["BLEU-4"] - met["sacreBLEU"])
        record("与 sacreBLEU 一致（差 < 0.5）", gap < 0.5,
               f"本模块 {met['BLEU-4']} vs sacreBLEU {met['sacreBLEU']}", log)
    else:
        record("与 sacreBLEU 一致", False, "未安装 sacrebleu 或评测失败", log)
    return met


# ---------------------------------------------------------------- 5 解码一致性
def check_decode_consistency(ckpt_dir: Path) -> None:
    print("\n[5/8] greedy 与 beam 一致性")
    try:
        import torch

        from g2t.data import TGT_BOS, TGT_EOS, TGT_PAD, GlossTextDataset, read_jsonl
        from g2t.decode import DecodeCfg, decode_batch
        from g2t.evaluate import load_ckpt
    except Exception as e:  # noqa: BLE001
        record("解码一致性", False, f"依赖导入失败：{e}")
        return
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, sv, tv, ck = load_ckpt(ckpt_dir / "best.pt", dev)
    recs = read_jsonl(ROOT / "data" / "demo60" / "dev.jsonl")[:5]
    ds = GlossTextDataset(recs, sv, tv, training=False,
                          dur_stats=tuple(ck.get("dur_stats", (0.45, 0.2))))  # type: ignore[arg-type]
    same = 0
    for i in range(len(ds)):
        s, conf, dur, _ = ds[i]
        outs = []
        for beam in (1, 4):
            with torch.no_grad():
                ids = decode_batch(model, s[None].to(dev), torch.tensor([s.numel()]),
                                   conf[None].to(dev), dur[None].to(dev), TGT_BOS, TGT_EOS,
                                   DecodeCfg(beam=beam, max_len=cfg.max_len), TGT_PAD)
            outs.append("".join(tv.itos[j] for j in ids[0] if j >= 4))
        same += int(outs[0] == outs[1])
    record("beam 与 greedy 在过拟合模型上一致", same >= 4, f"{same}/5 句相同")


# ---------------------------------------------------------------- 6 TTS
def check_tts() -> None:
    print("\n[6/8] TTS 文本整理")
    try:
        from g2t.tts import TTSJob, prepare_text, split_for_tts
    except Exception as e:  # noqa: BLE001
        record("TTS 文本整理", False, f"导入失败：{e}")
        return
    segs = split_for_tts("苹果是你买的吗？公司离家很远，她为什么不打车？")
    ok_split = len(segs) == 2 and all(s[-1] in "。！？" for s in segs)
    record("按句末标点分句", ok_split, " | ".join(segs))
    txt = prepare_text("我2026年去3次")
    record("数字转汉字、保留中文标点", "二零二六" in txt and "?" not in txt, txt)
    job = TTSJob()
    job.add("他今年四岁。")
    p = job.save(OUT / "tts_job.json")
    record("能导出 TTS 工单", p.exists() and json.loads(p.read_text(encoding="utf-8"))["n_segments"] == 1, str(p))


# ---------------------------------------------------------------- 7 HTTP
def check_serve(ckpt_dir: Path) -> None:
    print("\n[7/8] HTTP 服务")
    port = free_port()
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / "serve.log"
    with open(log, "w", encoding="utf-8") as f:
        proc = subprocess.Popen([sys.executable, "-m", "g2t.serve", "--ckpt",
                                 str(ckpt_dir / "best.pt"), "--port", str(port)],
                                cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    try:
        ok = False
        for _ in range(60):
            time.sleep(0.5)
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    ok = json.loads(r.read().decode())["ok"]
                    break
            except Exception:
                continue
        if not ok:
            record("服务能启动", False, f"看 {log}", str(log))
            return
        record("服务能启动", True, f"端口 {port}")
        body = json.dumps({"tokens": [{"gloss": "苹果", "conf": 0.95, "dur": 0.5},
                                      {"gloss": "买", "conf": 0.9, "dur": 0.4},
                                      {"gloss": "你", "conf": 0.92, "dur": 0.4}],
                           "mode": "final"}).encode("utf-8")
        req = urllib.request.Request(f"http://127.0.0.1:{port}/translate", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            resp = json.loads(r.read().decode())
        record("HTTP 返回正确译文", resp.get("text", "") == "苹果是你买的吗？",
               f"{resp.get('text')}（{resp.get('ms')} ms）")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


# ---------------------------------------------------------------- 8 延迟
def check_bench(ckpt_dir: Path) -> None:
    print("\n[8/8] 延迟基准")
    rc, log = sh([sys.executable, "-m", "g2t.bench", "--ckpt", str(ckpt_dir / "best.pt"),
                  "--reps", "3", "--lens", "8,16", "--beams", "1,4"], "bench.log", timeout=600)
    record("bench 可运行", rc == 0, "" if rc == 0 else f"看 {log}", log)


def main() -> int:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    print("=" * 70)
    print("signflow_g2t 交接验收")
    print(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}   目录 {ROOT}")
    print("=" * 70)

    check_env()
    check_unit_tests()
    ckpt = check_overfit()
    if (ckpt / "best.pt").exists():
        check_evaluate(ckpt)
        check_decode_consistency(ckpt)
        check_tts()
        check_serve(ckpt)
        check_bench(ckpt)
    else:
        for name in ("评测", "解码一致性", "TTS", "HTTP", "延迟"):
            record(f"{name}（因过拟合失败而跳过）", False)

    n_pass = sum(1 for r in RESULTS if r["pass"])
    n_all = len(RESULTS)
    verdict = "PASS" if n_pass == n_all else "FAIL"
    report = {
        "verdict": verdict,
        "passed": n_pass,
        "total": n_all,
        "elapsed_sec": round(time.time() - t0, 1),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "host": platform.node(),
        "python": platform.python_version(),
        "checks": RESULTS,
        "note": "代码与接口验收。模型质量（BLEU）需完整数据集训练后另行评测。",
    }
    (OUT / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                     encoding="utf-8")

    print("\n" + "=" * 70)
    print(f"结果：{verdict}  {n_pass}/{n_all} 项通过，用时 {report['elapsed_sec']}s")
    print(f"报告：{OUT / 'report.json'}")
    print("=" * 70)
    if verdict != "PASS":
        print("未通过的项：" + "；".join(r["check"] for r in RESULTS if not r["pass"]))
        print("每项的日志在 runs/acceptance/ 下。")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

