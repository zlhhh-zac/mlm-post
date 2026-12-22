"""Compare V3 with frozen V2 using aligned samples and paired cluster intervals."""
from pathlib import Path
from statistics import mean
import argparse

from chartqa.evaluation.statistics import compare
from chartqa.infrastructure.artifacts import read_json, read_jsonl, require, sha, write_json
from chartqa.infrastructure.runtime import ROOT
from replay_v3_baseline import ARCHIVE, SIZES, ordered


def trajectory(run, partial=False):
    old = ROOT / "experiments/chartqa-v2-phase5-20261204-225847/runs/H3"
    info = read_json(run / "trainable_parameters.json")
    ref = read_json(old / "trainable_parameters.json")
    require(info["parameters"] == ref["parameters"] and info["dataset_rows"] == ref["dataset_rows"],
            "SFT parameters or data size drift")
    logs = [read_jsonl(r / "checkpoints/logging.jsonl") for r in (old, run)]
    a, b = [[x for x in log if "loss" in x] for log in logs]
    n = len(b)
    require(0 < n <= 750 and (partial or n == 750), "SFT length")
    for i, (x, y) in enumerate(zip(a[:n], b, strict=True), 1):
        require(x["global_step/max_steps"] == y["global_step/max_steps"] == f"{i}/1000", "SFT steps")
        for k in ("learning_rate", "num_input_tokens_seen"):
            require(x[k] == y[k], f"{k} at {i}")
    for rank in (0, 1):
        left, right = [read_jsonl(r / f"monitor-rank-{rank}.jsonl")[:n] for r in (old, run)]
        require(len(left) == len(right) == n, "rank logs")
        for x, y in zip(left, right, strict=True):
            for k in ("step", "samples", "tokens", "supervised_tokens", "visual_tokens"):
                require(x[k] == y[k], f"rank {rank} {k} at {x['step']}")
    evaluations = [{x["global_step/max_steps"]: x["eval_loss"] for x in log if "eval_loss" in x}
                   for log in logs]
    if not partial:
        require(set(evaluations[0]) == set(evaluations[1]) == {"250/1000", "500/1000", "750/1000"}, "eval steps")
    return dict(steps=n, tokens=b[-1]["num_input_tokens_seen"], trainable=sum(info["parameters"].values()),
                mean_abs_loss_diff=mean(abs(x["loss"] - y["loss"]) for x, y in zip(a, b)),
                eval_loss_v2=evaluations[0], eval_loss_v3=evaluations[1])


def report(directory):
    runs = {k: Path(v) for k, v in read_json(directory / "verified_runs.json").items()}
    result = {"sft": trajectory(runs["sft"]), "comparisons": {}, "adapters": {}}
    for name, step in (("sft", 750), ("grpo50", 50)):
        result["adapters"][name] = sha(runs[name] / "checkpoints" / f"checkpoint-{step}/adapter_model.safetensors")
    for label, path in (("v2", ROOT / "experiments/chartqa-v2-phase6-20261205-164237/pilot-train"),
                        ("v3", runs["grpo50"])):
        groups = [g for r in read_jsonl(path / "online_rollouts.jsonl") for g in r["groups"]]
        result[label] = dict(groups=len(groups), zero_groups=sum(g["zero_variance"] for g in groups),
                             nonzero_advantages=sum(g["nonzero_advantage_responses"] for g in groups))
    for split, size in SIZES.items():
        ids = [r["sample_id"] for r in read_jsonl(ARCHIVE / "M5" / split / "graded.jsonl")]
        require(len(ids) == size, split)
        views = {m: ordered(ARCHIVE / m / split / "graded.jsonl", ids) for m in ("M5", "M6", "M7", "M8")}
        for model in ("H3", "GRPO"):
            for suffix, view in (("", "raw"), ("+T1", "calculator")):
                views[model + suffix] = ordered(runs[model + "-" + split] / (view + ".jsonl"), ids)
        for src, dst in (("M5", "H3"), ("M6", "GRPO"), ("M7", "H3+T1"), ("M8", "GRPO+T1"),
                         ("H3", "GRPO"), ("H3+T1", "GRPO+T1"), ("H3", "H3+T1"), ("GRPO", "GRPO+T1")):
            stats = compare(views[src], views[dst], split, dict(seed=42, repeats=2000))
            result["comparisons"][f"{split}/{src}/{dst}"] = stats
            metric = stats["overall"]["pair_accuracy"] if split == "B" else stats["official_score"]
            print(split, src, dst, metric["before"], metric["after"], metric["ci95"], flush=True)
    write_json(directory / "comparison.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--partial-sft", action="store_true")
    args = parser.parse_args()
    if args.partial_sft:
        print(trajectory(args.path, partial=True))
    else:
        report(args.path)
