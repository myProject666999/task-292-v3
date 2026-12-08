#!/usr/bin/env bash
# Bootstrap the trainlib verification environment on this machine.
#
# Creates .venv (using `virtualenv` if the stdlib venv's ensurepip is missing,
# as on the stock Debian Python 3.14 image), fetches the CPU torch wheel with
# parallel range requests if needed, and installs torch plus its deps.
#
# Usage:  bash scripts/setup_env.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-python3}"
VENV="$ROOT/.venv"

if [ ! -x "$VENV/bin/python" ]; then
  echo "==> creating virtualenv at $VENV"
  if "$PY" -m venv "$VENV" 2>/dev/null; then
    :
  elif command -v virtualenv >/dev/null 2>&1; then
    virtualenv -p "$PY" "$VENV"
  elif [ -x "$HOME/.local/bin/virtualenv" ]; then
    "$HOME/.local/bin/virtualenv" -p "$PY" "$VENV"
  else
    echo "ERROR: cannot create a venv (python3-venv/ensurepip missing and virtualenv absent)." >&2
    echo "Install virtualenv with: $PY -m pip install --user --break-system-packages virtualenv" >&2
    exit 1
  fi
fi

"$VENV/bin/python" -m pip install --upgrade pip -q

WHEEL="$ROOT/.wheels/torch-2.9.1+cpu-cp314-cp314-manylinux_2_28_x86_64.whl"
if [ ! -f "$WHEEL" ]; then
  bash "$ROOT/scripts/fetch_torch_wheel.sh"
fi

# Install the local CPU wheel; resolve its small pure-Python deps from a fast
# mirror if the default index is slow.
MIRROR_ARGS=()
if [ -n "${PIP_INDEX_URL:-}" ]; then
  MIRROR_ARGS+=(-i "$PIP_INDEX_URL")
elif timeout 20 curl -sI --max-time 15 https://mirrors.aliyun.com/pypi/simple/ >/dev/null 2>&1; then
  MIRROR_ARGS+=(-i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com)
fi

echo "==> installing torch from $WHEEL"
"$VENV/bin/pip" install --no-cache-dir "$WHEEL" "${MIRROR_ARGS[@]}"

echo "==> smoke test"
"$VENV/bin/python" - <<'PY'
import torch
print("torch", torch.__version__, "threads", torch.get_num_threads())
import torch.distributed as dist
print("gloo available:", dist.is_gloo_available())
x = torch.randn(4, 4)
print("matmul ok:", float((x @ x).sum()) != 0.0)
try:
    with torch.autocast(device_type="cpu", dtype=torch.float16):
        y = torch.nn.functional.linear(torch.randn(2, 8), torch.randn(4, 8))
    print("cpu fp16 autocast ok:", y.dtype, "finite:", bool(torch.isfinite(y).all()))
except Exception as e:
    print("cpu fp16 autocast FAILED:", type(e).__name__, e)
PY
echo "Setup complete. Use: $VENV/bin/python"
