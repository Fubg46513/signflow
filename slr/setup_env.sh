#!/usr/bin/env bash
# signflow 服务器环境准备。
# 原则：不重复下载 torch —— 镜像里已有的 torch + CUDA 组合直接用；
#       缺什么补什么，不主动升级 base 已有的包。
set -euo pipefail
cd "$(dirname "$0")"

DRY_RUN="${DRY_RUN:-0}"          # DRY_RUN=1 只打印要做什么，不真的装
run() { if [ "$DRY_RUN" = "1" ]; then echo "  [dry-run] $*"; else "$@"; fi; }

# conda 版 numpy 2.x 的 BLAS 库（libscipy_openblas64_*.so）和 CUDA 运行库都放在 base/lib，
# venv 不继承这条路径 → `import numpy` 会报 cannot open shared object file。这里兜一次底。
if ! python -c "import numpy" >/dev/null 2>&1; then
  _base_lib="$(python -c 'import sys;print(sys.base_prefix)' 2>/dev/null)/lib"
  if [ -d "$_base_lib" ]; then
    export LD_LIBRARY_PATH="$_base_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    echo "  [修正] numpy 首次 import 失败，已补 LD_LIBRARY_PATH=$_base_lib"
  fi
fi

echo "==> 当前环境"
python - <<'PY'
import os, sys
print(f"  python {sys.version.split()[0]}")
print(f"  解释器 {sys.executable}")
venv = os.environ.get("VIRTUAL_ENV")
print(f"  venv   {venv or '（未激活：直接跑在 base 环境，装包会写进 base）'}")
PY

echo "==> torch（已装就一定不重下）"
if python -c "import torch" 2>/dev/null; then
  python - <<'PY'
import torch
cu = torch.version.cuda or "cpu"
print(f"  torch {torch.__version__}   内置 cuda={cu}   available={torch.cuda.is_available()}")
if not torch.cuda.is_available():
    print("  [警告] torch 能 import 但 GPU 不可用，通常是镜像 CUDA 版本高于主机驱动。")
    print("         处理办法：换 cu121 / cu124 的镜像重开实例，别自己 pip 装 torch。")
PY
else
  echo "  未检测到 torch，按 TORCH_INDEX（默认 cu121）安装"
  run pip install -q torch torchvision \
    --index-url "https://download.pytorch.org/whl/${TORCH_INDEX:-cu121}"
fi

echo "==> numpy 与 torch 的版本配对（torch<2.4 不支持 numpy 2）"
# torch 2.4 才加入 numpy 2 支持。torch 2.3/2.2 配 numpy 2.x 时 import 能过，
# 但一调 tensor.numpy() 就抛 RuntimeError: Numpy is not available —— 我们的评估/出片全靠它。
rc=0
python - <<'PY' || rc=$?
import sys
try:
    import numpy as np, torch
except Exception as e:                  # numpy 都 import 不了就先不管，后面自检会暴露
    print(f"  跳过检测：{type(e).__name__}")
    sys.exit(0)
tn = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
nmaj = int(np.__version__.split(".")[0])
if tn < (2, 4) and nmaj >= 2:
    print(f"  [不兼容] torch {torch.__version__} + numpy {np.__version__}")
    print("           torch<2.4 编译期用的是 numpy 1.x，tensor.numpy() 会报 Numpy is not available")
    sys.exit(3)
print(f"  配对正常：torch {torch.__version__} + numpy {np.__version__}")
PY
if [ "$rc" = "3" ]; then
  echo "  → 在 venv 里装 numpy 1.26（轮子自带 openblas，仍然不依赖 conda 的 lib）"
  run pip install -q --no-cache-dir "numpy<2"
  python - <<'PY'
import numpy as np
print(f"  已装 numpy {np.__version__}")
PY
fi

echo "==> 其余依赖（缺才装，不升级已有版本）"
need() {   # $1 = import 名   $2 = pip 包名
  if python -c "import $1" 2>/dev/null; then
    echo "  $2 已有，跳过"
  else
    echo "  $2 缺失，安装"
    run pip install -q "$2"
  fi
}
need numpy            numpy
need cv2              opencv-python
need PIL              pillow
need imageio_ffmpeg   imageio-ffmpeg
need huggingface_hub  huggingface_hub

# filelock 3.15 及更早，对象在 GC 析构时会抛 AttributeError: '_context'，
# 被 CPython 打成 "Exception ignored in: BaseFileLock.__del__" 刷满屏。
# 纯 Python 包、无 ABI 风险，所以这里破例升级一次。
echo "==> filelock（旧版会刷 __del__ 噪音）"
if python -c "import filelock,sys;v=tuple(map(int,filelock.__version__.split('.')[:2]));raise SystemExit(0 if v<(3,16) else 1)" 2>/dev/null; then
  run pip install -q -U filelock && echo "  已升级" || echo "  [提示] 升级失败，只影响日志噪音"
else
  echo "  已是新版，跳过"
fi

python - <<'PY'
import numpy as np
if tuple(int(x) for x in np.__version__.split(".")[:2]) < (1, 24):
    print(f"  [警告] numpy {np.__version__} 偏旧（<1.24），pose_convert 可能报错")
PY

# mediapipe 只有走“视频自提关键点”才需要，官方 pose 路线用不到。
echo "==> mediapipe（可选，失败不阻塞）"
if python -c "import mediapipe" 2>/dev/null; then
  python -c "import mediapipe as mp; print(f'  mediapipe {mp.__version__} 已有')"
elif [ "${SKIP_MEDIAPIPE:-0}" = "1" ]; then
  echo "  SKIP_MEDIAPIPE=1，跳过（官方 pose 路线不需要）"
else
  run pip install -q mediapipe || echo "  [警告] mediapipe 装失败：视频自提路线不可用，官方 pose 路线不受影响"
fi

echo "==> 中文字体（渲染 demo 用，装不上不影响训练）"
if ! fc-list :lang=zh >/dev/null 2>&1; then
  (apt-get update -qq && apt-get install -y -qq fonts-noto-cjk) >/dev/null 2>&1 &&
    echo "  已装 fonts-noto-cjk" || echo "  [警告] 字体装失败，demo 里的中文会显示成方块"
else
  echo "  已有中文字体"
fi

echo "==> 自检"
rc=0
python - <<'PY' || rc=$?
import sys
print(f"  python {sys.version.split()[0]}")
import numpy as np
print(f"  numpy  {np.__version__}")
import torch
print(f"  torch  {torch.__version__}  cuda={torch.cuda.is_available()}", end="")
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"  {p.name}  显存 {p.total_memory/1e9:.1f}GB")
else:
    print("  (无 GPU，训练会很慢)")

# 真正会用到的通路：tensor <-> numpy 互转（评估、出片、CTC 解码都靠它）
try:
    assert torch.zeros(2).numpy().shape == (2,)
    assert torch.from_numpy(np.zeros(2, dtype=np.float32)).shape == (2,)
    print("  numpy<->tensor 互转  ok")
except Exception as e:
    print(f"  [致命] numpy<->tensor 互转失败：{type(e).__name__}: {e}")
    print("         修法：pip install --no-cache-dir 'numpy<2'（torch<2.4 必须配 numpy 1.x）")
    sys.exit(4)

import cv2
print(f"  opencv {cv2.__version__}")
PY
if [ "$rc" = "4" ]; then
  echo
  echo "[失败] 环境不可用，先解决上面这条再继续。"
  exit 1
fi

echo
echo "环境就绪。下一步：bash run_all.sh shard"
