#!/usr/bin/env bash
# Install the verified offline artifacts into a project environment on the training node.
set -euo pipefail
cd "$(dirname "$0")/.."

base_python="${CHARTQA_BASE_PYTHON:-/opt/conda-envs/bin/python}"
wheelhouse="${CHARTQA_WHEELHOUSE:-outputs/wheels/posttrain}"
env_dir=.venv-train
export UV_CACHE_DIR="$PWD/.cache/uv-posttrain"

archives=$("$base_python" - "$wheelhouse" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
entries = json.loads((root / "manifest.json").read_bytes())
for entry in entries:
    path = root / entry["file"]
    with path.open("rb") as archive:
        actual = hashlib.file_digest(archive, "sha256").hexdigest()
    if actual != entry["sha256"]:
        raise SystemExit(f"Digest mismatch: {path}")
    print(path)
print(f"Verified {len(entries)} offline artifacts.", file=sys.stderr, flush=True)
PY
)

if [[ ! -x "$env_dir/bin/python" ]]; then
    "$base_python" -m venv --without-pip "$env_dir"
fi
training_python="$env_dir/bin/python"
"$base_python" - "$env_dir" <<'PY'
from importlib.metadata import distributions
from pathlib import Path
import sys
import sysconfig

env = Path(sys.argv[1])
cfg = env / "pyvenv.cfg"
cfg.write_text(cfg.read_text().replace("include-system-site-packages = true",
                                      "include-system-site-packages = false"))
base_site = Path(sysconfig.get_path("purelib"))
site = env / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
for dist in distributions(path=[str(base_site)]):
    name = dist.metadata["Name"].lower().replace("_", "-")
    if name not in {"torch", "torchvision", "triton"} and not name.startswith(("nvidia-", "cuda-")):
        continue
    roots = {file.parts[0] for file in dist.files if file.parts[0] not in {"..", "__pycache__"}}
    for root in sorted(roots):
        source = base_site / root
        link = site / root
        if link.is_symlink() and link.readlink() == source:
            continue
        if link.exists() or link.is_symlink():
            raise SystemExit(f"Conflicting CUDA runtime path: {link}")
        link.symlink_to(source, target_is_directory=source.is_dir())
PY
wheel_files=()
source_archives=()
while IFS= read -r archive; do
    case "$archive" in
        *.whl) wheel_files+=("$archive") ;;
        *.tar.gz|*.zip) source_archives+=("$archive") ;;
        *) printf 'Unsupported dependency artifact: %s\n' "$archive" >&2; exit 1 ;;
    esac
done <<< "$archives"
uv pip install --offline --no-deps --python "$training_python" "${wheel_files[@]}"
if (( ${#source_archives[@]} )); then
    uv pip install --offline --no-deps --no-build-isolation \
        --python "$training_python" "${source_archives[@]}"
fi

"$training_python" - <<'PY'
from importlib.metadata import version
import torch
from swift import get_model_processor
from swift.pipelines.train.sft import SwiftSft
from swift.rlhf_trainers.grpo_trainer import GRPOTrainer

for name in ("ms-swift", "transformers", "datasets", "peft", "trl", "qwen-vl-utils"):
    print(f"{name}=={version(name)}")
print(f"torch={torch.__version__}, cuda={torch.version.cuda}, gpu_count={torch.cuda.device_count()}")
print(f"SFT: {SwiftSft.__name__}, GRPO: {GRPOTrainer.__name__}, loader: {get_model_processor.__name__}")
PY
