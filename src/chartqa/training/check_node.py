"""Read-only inventory. Run with the training node's intended Python interpreter."""

import json
import os
import platform
import shutil
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version


def main():
    report = {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "workdir": os.getcwd(),
        "free_disk_GiB": round(shutil.disk_usage(".").free / 2**30, 1),
        "slurm_allocation": bool(os.environ.get("SLURM_JOB_ID")),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free,driver_version",
             "--format=csv"], capture_output=True, text=True, timeout=15,
        )
        report["nvidia_smi"] = (result.stdout or result.stderr).strip().splitlines()
    except (OSError, subprocess.TimeoutExpired) as exc:
        report["nvidia_smi"] = str(exc)

    report["packages"] = {}
    for name in ("torch", "transformers", "ms-swift", "trl", "vllm", "qwen-vl-utils"):
        try:
            report["packages"][name] = version(name)
        except PackageNotFoundError:
            report["packages"][name] = None

    try:
        import torch

        report["torch_cuda_build"] = torch.version.cuda
        report["torch_gpu_names"] = [
            torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
        ]
        report["torch_bf16_first_device"] = (
            torch.cuda.is_bf16_supported() if torch.cuda.is_available() else None
        )
    except (ImportError, OSError, RuntimeError, AssertionError, AttributeError) as exc:
        report["torch_probe_error"] = str(exc)
    print(json.dumps(report, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
