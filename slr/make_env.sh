#!/usr/bin/env bash
# 建一个“继承 base 依赖”的独立环境：torch 不用重下，装包也不污染 base。
# 原理：venv --system-site-packages 让新环境直接看到 base 的 site-packages
#       （含 torch 与其对应的 CUDA 版本），新装的包只落到 venv 目录。
#
# 一个必须一起解决的坑：conda 装的 numpy 2.x 依赖 base/lib 下的
# libscipy_openblas64_-*.so（以及 cudart/cudnn 等），这些库不在 venv 里，
# 也不在 venv 的 RPATH 里 → `import numpy` 直接报
#   ImportError: libscipy_openblas64_-xxxx.so: cannot open shared object file
# 所以这里往 venv 的 activate 里注入一段 LD_LIBRARY_PATH（带幂等保护）。
set -euo pipefail

VENV="${VENV:-/root/autodl-tmp/venv}"      # 放数据盘，别占系统盘

# base 解释器的前缀（conda 环境就是 /root/miniconda3），它的 lib/ 里放着 BLAS / CUDA 运行库
BASE_PREFIX="$(python -c 'import sys; print(sys.base_prefix)')"
BASE_LIB="$BASE_PREFIX/lib"

if [ -x "$VENV/bin/python" ] || [ -x "$VENV/Scripts/python.exe" ]; then
  echo "==> 已存在：$VENV（跳过创建）"
else
  echo "==> 创建 venv：$VENV"
  python -m venv --system-site-packages "$VENV"
fi

# Linux 是 bin/，Windows 是 Scripts/（本地调试用得上）
if [ -x "$VENV/bin/python" ]; then PY="$VENV/bin/python"; else PY="$VENV/Scripts/python.exe"; fi

# —— 注入 base 的 lib 路径（幂等：activate 只写一次，运行时也不重复叠加） ——
ACTIVATE="$(dirname "$PY")/activate"
if [ -f "$ACTIVATE" ] && ! grep -q "signflow:base-lib" "$ACTIVATE"; then
  echo "==> 给 activate 注入 base 的 lib 路径：$BASE_LIB"
  cat >> "$ACTIVATE" <<EOF

# signflow:base-lib —— conda 版 numpy / CUDA 运行库放在 base/lib，venv 不会自带这条路径，
# 不补就会 ImportError: libscipy_openblas64_*.so: cannot open shared object file
if [ -d "$BASE_LIB" ]; then
  case ":\${LD_LIBRARY_PATH:-}:" in
    *":$BASE_LIB:"*) ;;
    *) export LD_LIBRARY_PATH="$BASE_LIB\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}" ;;
  esac
fi
EOF
fi

# 当前 shell 也立刻生效，免得还要再 source 一次
case ":${LD_LIBRARY_PATH:-}:" in
  *":$BASE_LIB:"*) ;;
  *) export LD_LIBRARY_PATH="$BASE_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
esac

echo "==> 校验（torch 来自 base，未重新安装）"
if ! "$PY" - <<'PY'
import sys
print(f"  python {sys.version.split()[0]}  {sys.executable}")
import numpy as np
print(f"  numpy  {np.__version__}")
import torch
print(f"  torch  {torch.__version__}  cuda={torch.cuda.is_available()}")
PY
then
  echo
  echo "[失败] venv 里 import 不通。按这个顺序排（多数是 numpy 找不到 conda 的 BLAS 库）："
  echo "  1) 给 venv 装一份自带 openblas 的 numpy（最稳，venv 的包会遮蔽 base 的坏 numpy）："
  echo "     $PY -m pip install --no-cache-dir numpy"
  echo "  2) base 自己是否正常：$BASE_PREFIX/bin/python -c 'import numpy,torch;print(\"ok\")'"
  echo "     若 base 也报同样错 → base 的 numpy 坏了：$PY -m pip install --no-cache-dir --force-reinstall --no-deps numpy"
  echo "  3) base/lib 里有没有那个库：ls $BASE_LIB | grep -i -e openblas -e cudart"
  echo "  4) 都不行就别用 venv，直接跑在 base 上（pip 装 4 个小包即可，实例可重置）："
  echo "     unset VIRTUAL_ENV; source $BASE_PREFIX/bin/activate; bash setup_env.sh"
  exit 1
fi

echo
echo "以后每次登录先执行："
echo "  source $VENV/bin/activate"
echo "然后：bash setup_env.sh && bash run_all.sh shard"
