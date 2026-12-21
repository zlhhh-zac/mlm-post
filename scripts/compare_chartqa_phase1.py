"""Verify comparable E0–E3 runs and calculate their measured contrasts."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from score_chartqa_phase1 import write_report
from chartqa.data.chart_records import read_jsonl


EXPERIMENTS = {"E0": "E0_base_eval", "E1": "E1_original_4k",
               "E2": "E2_original_8k", "E3": "E3_mixed_8k"}
TRAINING_CONTROLS = (
    "model", "tuner_type", "template", "max_length", "target_modules", "lora_rank", "lora_alpha", "lora_dropout",
    "freeze_vit", "freeze_aligner", "gradient_checkpointing", "vit_gradient_checkpointing", "attn_impl", "torch_dtype",
    "bf16", "optim", "learning_rate", "lr_scheduler_type", "warmup_steps", "weight_decay", "adam_beta1", "adam_beta2",
    "adam_epsilon", "per_device_train_batch_size", "per_device_eval_batch_size", "gradient_accumulation_steps",
    "max_steps", "eval_steps", "save_steps", "metric_for_best_model", "val_dataset", "seed", "data_seed",
)


def read_report(path):
    return json.loads(path.read_bytes())


def rate_change(before, after):
    change = lambda old, new: 100 * (new - old)
    return {
        "test_a": {k: change(before["test_a"][k]["accuracy"], v["accuracy"]) for k, v in after["test_a"].items()},
        "test_b": {k: change(before["test_b"][k]["accuracy"], v["accuracy"]) for k, v in after["test_b"].items()},
        "test_c": {k: change(before["test_c"][k], v) for k, v in after["test_c"].items()},
    }


def pair_success(pair):
    return pair["original"]["answer"] and pair["counterfactual"]["answer"]


def cluster_intervals(before, after, gold):
    groups = defaultdict(list)
    transitions = defaultdict(int)
    for key, old in before.items():
        new = after[key]
        changed = new["counterfactual"]["answer_changed"]
        values = [int(pair_success(new)) - int(pair_success(old)),
                  int(new["counterfactual"]["answer"]) - int(old["counterfactual"]["answer"]),
                  int(new["counterfactual"]["stale"]) - int(old["counterfactual"]["stale"]), int(changed)]
        groups[gold[key]["original"]["family_id"]].append(values)
        transitions[f"{int(pair_success(old))}->{int(pair_success(new))}"] += 1
    family_sums = np.array([np.sum(rows, axis=0) for rows in groups.values()])
    family_sizes = np.array([len(rows) for rows in groups.values()])
    rng = np.random.default_rng(42)
    bootstrap = []
    for _ in range(10):
        sampled = rng.integers(len(groups), size=(1000, len(groups)))
        counts = family_sums[sampled].sum(axis=1)
        denom = family_sizes[sampled].sum(axis=1)
        bootstrap.append(np.column_stack((counts[:, 0] / denom, counts[:, 1] / denom, counts[:, 2] / counts[:, 3])))
    bounds = 100 * np.quantile(np.concatenate(bootstrap), [0.025, 0.975], axis=0).T
    names = ("pair_accuracy", "counterfactual_accuracy", "stale_answer_rate")
    return {"families": len(groups), "draws": 10000, "seed": 42, "pair_correctness_transitions": dict(transitions),
            "delta_E3_minus_E2_interval_pp": dict(zip(names, bounds.tolist(), strict=True))}


def cases(before, after, gold):
    criteria = {
        "E3_repairs_stale_answer": lambda a, b: a["counterfactual"]["stale"] and pair_success(b),
        "E3_repairs_pair": lambda a, b: not pair_success(a) and pair_success(b),
        "E3_outputs_stale_answer": lambda a, b: b["counterfactual"]["stale"],
        "E3_loses_pair": lambda a, b: pair_success(a) and not pair_success(b),
    }
    result = {}
    seen = set()
    for name, matches in criteria.items():
        for key in before:
            if key in seen or not matches(before[key], after[key]):
                continue
            seen.add(key)
            pair = gold[key]
            result[name] = {"pair_id": key, "question": pair["original"]["question"],
                            "question_type": pair["original"]["question_type"], "chart_type": pair["original"]["chart_type"],
                            "gold": {variant: {field: item[field] for field in ("sample_id", "image", "answer")}
                                     for variant, item in pair.items()},
                            "E2": before[key], "E3": after[key]}
            break
    return result


def compare(project, run):
    release = read_report(project / "data/chartqa-cf-v1.release.json")["datasets"]["formal"]
    summaries, training, metrics, policies, controls = {}, {}, {}, {}, {}
    for experiment, name in EXPERIMENTS.items():
        folder = run / name / "metrics"
        summaries[experiment] = summary = read_report(folder / "evaluation-summary.json")
        metrics[experiment] = read_report(folder / "test-b.json")
        policy = summary["policy"]
        policies[experiment] = {key: value for key, value in policy.items() if key not in {"adapter", "adapter_sha256"}}
        if experiment == "E0":
            if policy["adapter"] is not None:
                raise ValueError("E0 used an adapter")
            continue
        training[experiment] = train = read_report(folder / "training-summary.json")
        config = read_report(folder / "training-config.json")
        controls[experiment] = {key: config[key] for key in TRAINING_CONTROLS}
        if (policy["adapter"], policy["adapter_sha256"]) != (train["best_checkpoint"], train["best_adapter_sha256"]):
            raise ValueError(f"{experiment} evaluation did not use its selected adapter")
        source = train["data_provenance"]
        if (source["training_sha256"] != release["training"][experiment]["sha256"]
                or source["dataset_manifest_sha256"] != release["manifest"]["sha256"]):
            raise ValueError(f"{experiment} training provenance differs from the release")
    if any(policy != policies["E0"] for policy in policies.values()):
        raise ValueError("Inference controls differ across E0–E3")
    if any(config != controls["E1"] for config in controls.values()):
        raise ValueError("Training controls differ across E1–E3")

    gold = defaultdict(dict)
    for row in read_jsonl(project / "data/chartqa-cf-formal/master.jsonl"):
        if row["role"] == "test":
            gold[row["pair_id"]][row["variant_type"]] = row
    e2, e3 = ({pair["original"]["pair_id"]: pair for pair in metrics[key]["pairs"]} for key in ("E2", "E3"))
    if gold.keys() != e2.keys() or gold.keys() != e3.keys():
        raise ValueError("Missing paired records")
    return {
        "shared_inference_controls": policies["E0"], "shared_training_controls": controls["E1"],
        "evaluations": summaries, "training": training,
        "deltas_percentage_points": {f"{after}-{before}": rate_change(summaries[before], summaries[after])
                                     for before, after in (("E0", "E1"), ("E1", "E2"), ("E2", "E3"))},
        "cluster_bootstrap_test_b": cluster_intervals(e2, e3, gold),
        "selected_test_b_examples": cases(e2, e3, gold),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    result = compare(args.project, args.run)
    write_report(args.run / "comparison.json", result)
    print(json.dumps(result["deltas_percentage_points"], indent=2))
