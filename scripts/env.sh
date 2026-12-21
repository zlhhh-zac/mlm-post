# Source from the project root on node45.
export CHARTQA_ROOT="$PWD" PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$PWD/.cache/v3/tmp" UV_CACHE_DIR="$PWD/.cache/v3/uv" PIP_CACHE_DIR="$PWD/.cache/v3/pip"
export XDG_CACHE_HOME="$PWD/.cache/v3/xdg" HF_HUB_OFFLINE=1 MODELSCOPE_OFFLINE=1
mkdir -p "$TMPDIR"
source .venv-train/bin/activate
