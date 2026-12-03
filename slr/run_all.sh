#!/usr/bin/env bash
# signflow on AutoDL —— 一键：下载官方 pose -> 转 npz -> 建词表/plan -> 训练
#
#   bash run_all.sh shard     # 先拉 1 个分片(约1.3G) 验证解析 + 冒烟训练   <- 第一次跑这个
#   bash run_all.sh all       # 全量：20654 个 pose(约28G) + 2000 词表 + 200 轮
#   bash run_all.sh download  # 只下载
#   bash run_all.sh convert   # 只转换
#   bash run_all.sh plan      # 只生成词表与 plan
#   bash run_all.sh train     # 只训练（开训前会先卡数据完整性）
#   bash run_all.sh check     # 只查数据齐不齐：plan 里登记的段 vs 实际 npz
#   bash run_all.sh verify    # 只体检：看数据/词表/可用样本数
#
# 常用环境变量（都有默认值）：
#   DATA_ROOT=/root/autodl-tmp/csl   RAW 数据放哪（务必放数据盘，系统盘只有 30G）
#   WORKERS=16                       下载/转换线程数
#   EPOCHS=200 BATCH=32 HIDDEN=384   训练超参
#   DEVICE=auto                      训练设备（auto|cpu|cuda）
#   DL_WORKERS=4                     DataLoader 进程数
#
set -euo pipefail
cd "$(dirname "$0")"

# 压缩包在 Windows 上打时会把 .sh 写成 CRLF，bash 会把行尾 \r 当成参数的一部分
# （典型报错：`: invalid option name set: pipefail`）。这里顺手自愈一次。
if grep -q $'\r' setup_env.sh 2>/dev/null || grep -q $'\r' run_all.sh 2>/dev/null; then
  sed -i 's/\r$//' setup_env.sh run_all.sh 2>/dev/null || true
  echo "[修正] 检测到 CRLF 行尾，已转成 LF，请重新执行本脚本"
  exit 0
fi

DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp/csl}"
RAW="$DATA_ROOT/raw"
WORKERS="${WORKERS:-16}"
EPOCHS="${EPOCHS:-200}"
BATCH="${BATCH:-32}"
HIDDEN="${HIDDEN:-384}"
DEVICE="${DEVICE:-auto}"          # auto|cpu|cuda；auto = 有 GPU 就用 GPU
DL_WORKERS="${DL_WORKERS:-4}"     # DataLoader 进程数（Linux fork 下安全）
STAGE="${1:-shard}"

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
# 新版 huggingface_hub 已弃用 HF_HUB_ENABLE_HF_TRANSFER，改用它（写错的那个只会刷 warning）
export HF_XET_HIGH_PERFORMANCE="${HF_XET_HIGH_PERFORMANCE:-1}"
unset HF_HUB_ENABLE_HF_TRANSFER
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

REPO="pedroodb/glosl-csldaily"
log() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
die() { printf '\033[1;31m[错误]\033[0m %s\n' "$*" >&2; exit 1; }

stage_env() {
  log "检查环境"
  # conda 版 numpy 的 BLAS 库在 base/lib，venv 不带这条路径 → 先兜底
  if ! python -c "import numpy" >/dev/null 2>&1; then
    _bl="$(python -c 'import sys;print(sys.base_prefix)' 2>/dev/null)/lib"
    [ -d "$_bl" ] && export LD_LIBRARY_PATH="$_bl${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
  python - <<'PY' || die "环境不可用。依次执行：bash make_env.sh && source /root/autodl-tmp/venv/bin/activate && bash setup_env.sh"
import os, sys
try:
    import torch
except ImportError:
    print(f"  [错误] 当前解释器没有 torch：{sys.executable}", file=sys.stderr)
    print("         别在 python3.10 的空 conda 环境里跑（那会逼你重下 2GB torch）；", file=sys.stderr)
    print("         用 bash make_env.sh 建 venv，直接继承镜像 base 的 torch。", file=sys.stderr)
    raise SystemExit(2)
print(f"  python {sys.version.split()[0]}  {sys.executable}")
print(f"  venv   {os.environ.get('VIRTUAL_ENV') or '（base 环境）'}")
print(f"  torch  {torch.__version__}  cuda={torch.cuda.is_available()}", end="")
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"  {p.name}  显存 {p.total_memory/1e9:.1f}GB  cudnn={torch.backends.cudnn.version()}")
else:
    print("  (无 GPU，训练会很慢，建议先开机器)")
try:                                   # torch<2.4 配 numpy2：import 能过，一转换就炸
    torch.zeros(2).numpy()
except Exception as e:
    print(f"  [致命] tensor.numpy() 失败：{type(e).__name__}: {e}", file=sys.stderr)
    print("         torch<2.4 只支持 numpy 1.x → pip install --no-cache-dir 'numpy<2'", file=sys.stderr)
    raise SystemExit(3)
PY
  python -c "import numpy" || die "缺 numpy"
  # demo 曲线要中文字体，缺了会画成方块（只影响 demo，不影响训练）
  if ! fc-list :lang=zh >/dev/null 2>&1; then
    echo "  [提示] 缺中文字体：apt-get install -y fonts-noto-cjk"
  fi
  mkdir -p weights "$RAW" data/csl
}

stage_download() {
  local include="$1"
  log "下载 $REPO  [$include] -> $RAW"
  python -c "import huggingface_hub" >/dev/null 2>&1 || {
    echo "  安装 huggingface_hub ..."
    pip install -q huggingface_hub
  }
  mkdir -p "$RAW"
  # 走 Python API 而不是 hf CLI：新版 CLI 的 --include 只吃一个值，
  # 多写的模式会被当成位置参数（文件名），导致 annotations.csv 被静默丢弃、
  # 脚本跑到最后才报"没下到 annotations.csv"，白下 1.3G/28G。
  # allow_patterns 在各版本行为一致，断点续传也是默认的。
  # 重试 + 自动换源：hub 偶发 503 / 镜像站抖动都不该让 28GB 白下
  _hf_pull() {
    REPO="$REPO" RAW="$RAW" INCLUDE="$1" WORKERS="$WORKERS" python - <<'PY'
import os
import sys
from pathlib import Path

# filelock 在 GC 阶段析构时会刷 "Exception ignored in: BaseFileLock.__del__"
# （AttributeError: 'UnixFileLock' object has no attribute '_context'）。
# 它发生在下载完成后的清理环节，不影响任何字节，但会把进度条刷得没法看。
# 这是 CPython 的 unraisable 钩子打出来的，只能从钩子层面关掉。
sys.unraisablehook = lambda *a, **k: None

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.pop("HF_HUB_ENABLE_HF_TRANSFER", None)

from huggingface_hub import snapshot_download

repo, raw = os.environ["REPO"], os.environ["RAW"]
extra = [p.strip() for p in os.environ["INCLUDE"].split(",") if p.strip()]
pats = ["annotations.csv", "splits/*"] + extra
print(f"  模式 {pats}   workers={os.environ['WORKERS']}", flush=True)
snapshot_download(repo, repo_type="dataset", allow_patterns=pats,
                  local_dir=raw, max_workers=int(os.environ["WORKERS"]))
P = Path(raw)
n = sum(1 for f in P.rglob("*") if f.is_file())
print(f"  落地 {n} 个文件", flush=True)
PY
  }

  local attempt=0 ok=0
  while [ "$attempt" -lt 4 ]; do
    attempt=$((attempt + 1))
    echo "  第 $attempt 次尝试（HF_ENDPOINT=$HF_ENDPOINT）"
    if _hf_pull "$include"; then ok=1; break; fi
    if [ "$HF_ENDPOINT" != "https://hf-mirror.com" ]; then
      export HF_ENDPOINT="https://hf-mirror.com"
      echo "  [重试] 直连失败，切到镜像站 $HF_ENDPOINT"
    else
      echo "  [重试] 保持镜像站，$((attempt * 10))s 后重来（已下文件会续传）"
      sleep $((attempt * 10))
    fi
  done
  [ "$ok" = "1" ] || die "下载失败（hub 503 / 网络不通）。已下文件保留，稍后重跑即续传"

  [ -f "$RAW/annotations.csv" ] || die "没下到 annotations.csv（检查网络或 HF_ENDPOINT）"
  cp -f "$RAW/annotations.csv" data/csl/annotations.csv
  local n_pose=0
  if [ -d "$RAW/poses" ]; then
    n_pose=$(find "$RAW/poses" -name '*.pose' | wc -l | tr -d ' ')
  fi
  echo "  pose 文件: $n_pose"
  [ "$n_pose" -gt 0 ] || die "没下到 .pose 文件"
  log "下载完成：$(du -sh "$RAW" | cut -f1)"
}

stage_convert() {
  log "转换 .pose -> npz"
  python tools/pose_convert.py \
    --src "$RAW/poses" --out data/csl/pose \
    --anno data/csl/annotations.csv --workers "$WORKERS"
}

stage_plan() {
  log "生成 2000 词表与 plan"
  python tools/csl_plan_full.py --vocab 0 \
    --dump-vocab data/csl/vocab_2000.csv \
    --out plan_full.json
  # 之后一律用固定词表复现，避免 id 漂移让旧权重失效
  python tools/csl_plan_full.py --vocab-file data/csl/vocab_2000.csv \
    --out plan_full.json
}

stage_verify() {
  log "体检"
  local n_pose n_plan
  local n_pose=0
  if [ -d data/csl/pose ]; then
    n_pose=$(find data/csl/pose -name '*.npz' | wc -l | tr -d ' ')
  fi
  echo "  npz 关键点文件: $n_pose"
  if [ -f data/csl/plan_full.json ]; then
    python - <<'PY'
import json, pathlib
p = json.load(open("data/csl/plan_full.json", encoding="utf-8"))
d = pathlib.Path("data/csl/pose")
for k in ("train", "dev", "test"):
    have = sum((d / f"{r['id']}.npz").exists() for r in p.get(k, []))
    print(f"  {k}: 可用 {have}/{len(p.get(k, []))}")
print(f"  词表 {len(p['vocab'])} 词  类别 {len(p['vocab']) + 1}(含 blank)  other={p['other']}")
PY
  fi
  python - <<'PY'
import numpy as np, glob, random
fs = glob.glob("data/csl/pose/*.npz")
if not fs:
    print("  还没有 npz，先跑 convert"); raise SystemExit
random.seed(0); fs = random.sample(fs, min(50, len(fs)))
L, rate = [], {"left": [], "right": [], "pose": []}
for f in fs:
    k = np.load(f)["kps"]; L.append(len(k))
    rate["left"].append((k[:, 25:46, 3] > 0).any(1).mean())
    rate["right"].append((k[:, 46:67, 3] > 0).any(1).mean())
    rate["pose"].append((k[:, :25, 3] > 0).any(1).mean())
print(f"  抽样 {len(fs)} 段  帧数中位 {np.median(L):.0f}")
for k, v in rate.items():
    print(f"  {k:5s} 帧级检出率 {np.mean(v) * 100:5.1f}%")
PY
}

gate_full_data() {
  # 全量训练前的硬门槛：npz 没传全时，dev 会是 0 段，训练不会报错但 WER 恒 0.0%
  log "数据门槛"
  python tools/check_data.py --plan "data/csl/${1:-plan_full.json}" \
    || die "数据不全（上面是缺失统计）。全量要 20654 个 npz，先在本地转好传完再训"
}

stage_train() {
  local plan="${1:-plan_full.json}" out="${2:-weights/csl_full.pt}" ep="${3:-$EPOCHS}"
  log "训练 $plan  epochs=$ep batch=$BATCH hidden=$HIDDEN"
  python tools/csl_train.py --data data/csl --plan "$plan" \
    --out "$out" --log "${out%.pt}.history.json" \
    --epochs "$ep" --batch "$BATCH" --lr 2e-3 \
    --hidden "$HIDDEN" --layers 3 --dilations 1,2,4 \
    --stride 1 --rnn 0 --max-frames 512 --eval-every 5 \
    --device "$DEVICE" --workers "$DL_WORKERS"
}

case "$STAGE" in
  smoke)
    # 数据已由本地下载并上传时用这个：不碰网络，只验"能不能训"
    stage_env
    stage_verify
    log "冒烟：500 词 / 前 1000 段 / 3 轮（不下载任何数据）"
    python tools/csl_plan_full.py --vocab 500 --require-pose --out plan_smoke.json
    python - <<'PY'
import json, pathlib
p = pathlib.Path("data/csl/plan_smoke.json")
d = json.loads(p.read_text(encoding="utf-8"))
d["train"] = d["train"][:1000]
d["dev"] = d["dev"][:100]
p.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
print(f"  冒烟集 train {len(d['train'])}  dev {len(d['dev'])}  "
      f"词表 {len(d['vocab'])} 词 / {len(d['vocab']) + 1} 类")
PY
    stage_train plan_smoke.json weights/smoke.pt 3
    cat <<'EOF'

冒烟通过后跑全量（数据已传好，不再下载）：
    bash run_all.sh plan
    EPOCHS=60 BATCH=48 nohup bash run_all.sh train > train_all.log 2>&1 &
    tail -f train_all.log
EOF
    ;;
  shard)
    stage_env
    stage_download "poses/0000/*"          # 约 1.3G / 1000 个，够验证解析
    stage_convert
    stage_verify
    log "分片冒烟训练（500 词 / 6 轮），确认 GPU 版能收敛"
    python tools/csl_plan_full.py --vocab 500 --require-pose --out plan_smoke.json
    stage_train plan_smoke.json weights/smoke.pt 6
    cat <<'EOF'

分片验证通过后跑全量：
    nohup bash run_all.sh all > train_all.log 2>&1 &
    tail -f train_all.log
EOF
    ;;
  all)
    stage_env
    stage_download "poses/*"
    stage_convert
    stage_plan
    stage_verify
    gate_full_data plan_full.json
    stage_train plan_full.json weights/csl_full.pt "$EPOCHS"
    ;;
  download) stage_env; stage_download "poses/*" ;;
  convert)  stage_env; stage_convert; stage_verify ;;
  plan)     stage_env; stage_plan ;;
  train)    stage_env; stage_verify; gate_full_data plan_full.json
            stage_train plan_full.json weights/csl_full.pt "$EPOCHS" ;;
  check)    stage_env; stage_verify; gate_full_data plan_full.json ;;
  verify)   stage_env; stage_verify ;;
  *) die "未知阶段：$STAGE（可选 smoke|shard|all|download|convert|plan|train|check|verify）" ;;
esac
