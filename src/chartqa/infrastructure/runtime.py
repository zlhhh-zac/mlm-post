import os
import signal
import subprocess
import sys
import shutil
from importlib import metadata
from pathlib import Path
from uuid import uuid4

import yaml

from .artifacts import now, require, write_json

ROOT = Path(os.environ.get("CHARTQA_ROOT", Path.cwd())).resolve()


def load(path):
    with Path(path).open(encoding="utf8") as f:
        return yaml.safe_load(f)


def resolve(path):
    exp = load(path)
    cfg = {"experiment": exp}
    for key, folder in (("model", "models"), ("dataset", "datasets"), ("training", "training"), ("rewards", "rewards")):
        if key in exp:
            cfg[key] = load(ROOT / "configs" / folder / (exp[key] + ".yaml"))
    cfg["training"].setdefault("swift", {}).update(exp.get("override", {}))
    return cfg


def devices():
    args = ["nvidia-smi", "--query-gpu=uuid,memory.free,utilization.gpu", "--format=csv,noheader,nounits"]
    return [(uid.strip(), int(free), int(load)) for uid, free, load in
            (line.split(",") for line in subprocess.check_output(args, text=True).splitlines())]


def select(count, minimum):
    preferred = os.environ.get("CHARTQA_GPU")
    eligible = [g for g in devices() if g[1] >= minimum and (not preferred or g[0] in preferred.split(","))]
    eligible.sort(key=lambda g: (g[2] // 20, -g[1]))
    chosen = [g[0] for g in eligible[:count]]
    require(len(chosen) == count and set(chosen) <= {g[0] for g in devices() if g[1] >= minimum},
            "Insufficient free GPU memory, retry later")
    return ",".join(chosen)


def environment(model):
    env = os.environ.copy()
    for key in ("TMPDIR TMP TEMP HF_HOME HF_DATASETS_CACHE MODELSCOPE_CACHE TORCH_HOME TRITON_CACHE_DIR "
                "VLLM_CACHE_ROOT VLLM_CONFIG_ROOT NUMBA_CACHE_DIR FLASHINFER_WORKSPACE_BASE XDG_CACHE_HOME CUDA_CACHE_PATH MPLCONFIGDIR TORCHINDUCTOR_CACHE_DIR "
                "PIP_CACHE_DIR UV_CACHE_DIR WANDB_DIR").split():
        path = ROOT / ".cache/v3" / key.lower()
        path.mkdir(exist_ok=True, parents=True)
        env[key] = str(path)
    env.update(CHARTQA_ROOT=str(ROOT), PYTHONPATH=os.pathsep.join([str(ROOT / "src"), str(ROOT)]),
               MAX_PIXELS=str(model["max_pixels"]), IMAGE_MAX_TOKEN_NUM=str(model["visual_tokens"]),
               CUDA_DEVICE_ORDER="PCI_BUS_ID", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1", MODELSCOPE_OFFLINE="1", WANDB_DISABLED="true", PYTHONDONTWRITEBYTECODE="1")
    return env


def launch(cfg, command, cwd, env, dest):
    exp = cfg["experiment"]
    require(shutil.disk_usage(ROOT).free > exp.get("min_disk_mib", 512) * 2**20, "Insufficient storage")
    dest.mkdir(parents=True)
    write_json(dest / "config.json", cfg)
    write_json(dest / "versions.json", {d.name: d.version for d in reversed(list(metadata.distributions()))})
    remote = cfg["training"].get("backend") == "openai"
    env["CUDA_VISIBLE_DEVICES"] = "" if remote else select(exp["gpus"], exp["min_free_mib"])
    record = dict(command=command, cwd=str(cwd), gpu=env["CUDA_VISIBLE_DEVICES"], started=now(), python=sys.version)
    write_json(dest / "launch.json", record)
    print(dest, flush=True)
    with (dest / "run.log").open("x") as log:
        result = subprocess.Popen(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        peak = 0
        while result.poll() is None:
            try:
                result.wait(timeout=0.5)
            except KeyboardInterrupt:
                if result.poll() is None:
                    os.killpg(result.pid, signal.SIGTERM)
                    result.wait()
                break
            except subprocess.TimeoutExpired:
                if remote:
                    continue
                stats = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                        "--format=csv,noheader,nounits"], capture_output=True, text=True)
                used = 0
                for line in stats.stdout.splitlines():
                    try:
                        pid, memory = map(int, line.split(","))
                        if os.getpgid(pid) == result.pid:
                            used += memory
                    except (ValueError, ProcessLookupError):
                        continue
                peak = max(peak, used)
        write_json(dest / "gpu.json", dict(process_group_peak_mib=peak))
    write_json(dest / "result.json", dict(exit_code=result.returncode, finished=now()))
    raise SystemExit(result.returncode)


def directory(name):
    return ROOT / "experiments/v3" / (name + "-" + uuid4().hex[:12])
