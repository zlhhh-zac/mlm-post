from pathlib import Path
from statistics import stdev

from chartqa.infrastructure.artifacts import by_id, read_jsonl, require
from chartqa.infrastructure.runtime import ROOT, resolve
from .reward_v2 import components, grade_row, scalar


def replay(run, weights):
    labels = by_id(read_jsonl(run / "grpo-train-data/reward_labels.private.jsonl"), "sample_id")
    total = zero = nonzero = 0
    for step in read_jsonl(run / "pilot-train/online_rollouts.jsonl"):
        for group in step["groups"]:
            rewards = []
            for row in group["responses"]:
                result = grade_row(labels[group["sample_id"]], row["completion"])
                value = scalar(result, weights)
                require(components(result) == row["reward_components"] and abs(value - row["reward"]) <= 1e-9,
                        "Reward drift")
                rewards.append(value)
                total += 1
            std = stdev(rewards)
            zero += std == 0
            for row, value in zip(group["responses"], rewards):
                expected = (value - sum(rewards) / len(rewards)) / (std + 1e-4)
                require(abs(expected - row["advantage"]) <= 5e-5, "Advantage drift")
                nonzero += row["advantage"] != 0
    require((total, zero, nonzero) == (1600, 99, 808), "Historical coverage differs")
    return dict(responses=total, zero_groups=zero, nonzero_advantages=nonzero)


if __name__ == "__main__":
    config = resolve(ROOT / "configs/experiments/grpo50.yaml")
    print(replay(ROOT / config["dataset"]["grpo_root"], config["rewards"]))
