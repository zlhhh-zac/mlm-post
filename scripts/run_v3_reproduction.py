"""Continue a live formal H3 run with GRPO50 and six full evaluations on node45."""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from chartqa.infrastructure.artifacts import read_json, read_jsonl, require, sha, write_json
from chartqa.infrastructure.runtime import ROOT, devices, resolve
from replay_v3_baseline import SIZES


def check_checkpoint(run, step):
    ckpt = run / "checkpoints" / f"checkpoint-{step}"
    require(read_json(ckpt / "trainer_state.json")["global_step"] == step, "step mismatch")
    for name in ("adapter_model.safetensors", "optimizer.pt", "scheduler.pt", "rng_state_0.pth", "rng_state_1.pth"):
        require((ckpt / name).stat().st_size > 0, name)
    return ckpt


def completed(run):
    require(read_json(run / "result.json")["exit_code"] == 0, str(run))


def verify_grpo(run, h3):
    init = read_json(run / "initialization.json")
    require(init["H3_adapter_sha256"] == sha(h3 / "adapter_model.safetensors")
            and init["current"] == init["reference"] and not init["reference_requires_grad"], "reference mismatch")
    rows = read_jsonl(run / "online_rollouts.jsonl")
    require([r["policy_step"] for r in rows] == list(range(50)), "rollout steps")
    require(all(len(r["groups"]) == 4 and all(len(g["responses"]) == 8 for g in r["groups"])
                for r in rows), "rollout coverage")
    for rank in range(2):
        updates = read_jsonl(run / f"optimizer-rank{rank}.jsonl")
        require([r["step"] for r in updates] == list(range(1, 51)), "optimizer steps")
        require(updates[-1]["active_tensor_fingerprint"] != init["current"], "unchanged policy")
    return check_checkpoint(run, 50)


def main(d, sft, pid):
    lock = (d / "controller.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    require((d / "history.exit").read_text().strip() == "0", "history")
    replay = read_json(d / "replay.json")
    for model in ("M5", "M6", "M7", "M8"):
        for split, size in SIZES.items():
            row = replay[model + split]
            require(row["rows"] == size and not any(row["differences"].values()), "replay drift")
    while not (sft / "result.json").exists():
        os.kill(pid, 0)
        time.sleep(15)
    completed(sft)
    adapters = {"H3": check_checkpoint(sft, 750)}
    pending = ["grpo50"] + [m + "-" + x for m in ("H3", "GRPO") for x in "BAC"]
    active, runs = {}, {"sft": str(sft)}
    while pending or active:
        for key, (proc, cards, adapter) in list(active.items()):
            if proc.poll() is None:
                continue
            log = d / (key + ".log")
            require(proc.returncode == 0, str(log))
            run = Path(log.read_text().splitlines()[0])
            completed(run)
            if key == "grpo50":
                adapters["GRPO"] = verify_grpo(run, adapter)
            else:
                split = key[-1]
                require(read_json(run / "performance.json")["adapter_sha256"] ==
                        sha(adapter / "adapter_model.safetensors"), key)
                for view in ("raw", "calculator"):
                    records = read_jsonl(run / (view + ".jsonl"))
                    require(len(records) == len({r["sample_id"] for r in records}) == SIZES[split], key)
                require("paired" in read_json(run / "metrics.json"), key)
            runs[key] = str(run)
            write_json(d / "runs.json", runs)
            del active[key]
            print("verified", key, run, flush=True)
        if pending and len(active) < 2 and pending[0].split("-")[0] in {*adapters, "grpo50"}:
            key = pending[0]
            train = key == "grpo50"
            config = "configs/experiments/" + ("grpo50" if train else "evaluation") + ".yaml"
            exp = resolve(config)["experiment"]
            reserved = {gpu for _, cards, _ in active.values() for gpu in cards}
            pool = sorted(devices(), key=lambda x: (x[2] // 20, -x[1]))
            cards = [u for u, free, _ in pool if u not in reserved and free >= exp["min_free_mib"]][:exp["gpus"]]
            if len(cards) == exp["gpus"]:
                require(shutil.disk_usage(ROOT).free > 2 * 1024**3, "low project disk")
                subprocess.run(["sha256sum", "--quiet", "-c", d / "sources.sha256"], check=True)
                adapter = adapters["H3" if train else key.split("-")[0]]
                cmd = [sys.executable, "-u", "-m", "chartqa.train" if train else "chartqa.evaluate",
                       "--config", config, "--adapter", str(adapter), "--execute"]
                if not train:
                    cmd.extend(["--split", key[-1]])
                with (d / (key + ".log")).open("x") as f:
                    proc = subprocess.Popen(cmd, env=dict(os.environ, CHARTQA_GPU=",".join(cards)),
                                            stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
                active[key] = (proc, cards, adapter)
                print("started", key, proc.pid, cards, flush=True)
                pending.pop(0)
        if pending or active:
            time.sleep(15)
    write_json(d / "verified_runs.json", runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("sft", type=Path)
    parser.add_argument("pid", type=int)
    args = parser.parse_args()
    main(args.directory.resolve(), args.sft.resolve(), args.pid)
