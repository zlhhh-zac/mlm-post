import argparse
import json
import shutil
import sys
from importlib.metadata import distributions

from chartqa.infrastructure.runtime import ROOT, devices, resolve


def doctor():
    packages = {d.name.lower().replace("_", "-"): d.version for d in reversed(list(distributions()))}
    cfg = resolve(ROOT / "configs/experiments/evaluation.yaml")
    paths = [cfg["model"]["base"], *cfg["model"]["adapters"].values(), cfg["dataset"]["splits"]["dev"]["inputs"]]
    return dict(python=sys.version, available_gib=round(shutil.disk_usage(ROOT).free / 2**30, 2),
                packages={name: packages.get(name) for name in
                          "torch ms-swift transformers peft trl accelerate pyyaml fastapi uvicorn vllm".split()},
                gpu=devices() if shutil.which("nvidia-smi") else [],
                paths={p: (ROOT / p).exists() for p in paths})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["doctor"])
    parser.parse_args()
    print(json.dumps(doctor(), indent=2))
