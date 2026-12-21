#!/usr/bin/env bash
# Run at project root. Never install into the training environment.
set -euo pipefail
source scripts/env.sh
target="$PWD/.venv-vllm"
site="$target/lib/python3.11/site-packages"
base="$PWD/.venv-train/lib/python3.11/site-packages"
test ! -e "$target" || { echo "Service environment already exists"; exit 1; }
minimum=6442450944
if [[ $# == 1 ]]; then
    if [[ -n "${CHARTQA_TARBALL_SHA256:-}" ]]; then
        echo "$CHARTQA_TARBALL_SHA256  $1" | sha256sum --check
    fi
    minimum=4563402752  # 3.02 GiB unpacked, no additional download or pip cache
fi
test "$(df --output=avail -B1 . | tail -1)" -gt "$minimum"
python -m venv --without-pip "$target"
if [[ $# == 1 ]]; then
    # Pre-resolved Linux cp311 uv --target tree for offline hosts
    tar xzf "$1" -C "$site"
    if [[ -f "$site/ninja/data/bin/ninja" ]]; then chmod u+x "$site/ninja/data/bin/ninja"; fi
else
    uv pip install --python "$target/bin/python" --only-binary :all: --no-deps -r requirements/vllm-overlay.lock
fi
printf '%s\n' "$base" > "$site/chartqa_train.pth"
"$target/bin/python" -c 'import torch, vllm, vllm._C, numpy; print(torch.__version__, vllm.__version__, numpy.__version__)'
