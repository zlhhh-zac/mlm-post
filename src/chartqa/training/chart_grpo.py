"""Select GRPO training samples from real eight-response SFT rollouts."""

import json
import random
from collections import Counter
from pathlib import Path
from statistics import pvariance
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from chartqa.data.chart_plan import GRPO_QUESTION_WEIGHTS, quota
from chartqa.data.chart_questions import TASKS, Question, evaluate, question_candidates
from chartqa.data.chart_records import file_hash, grpo_record, json_file, jsonl, read_jsonl, swift_input
from chartqa.evaluation.chart_metrics import REWARD_WEIGHTS, grade_sample


DIFFICULTIES = ("easy", "medium", "hard")


def score_rollouts(samples, input_path, paths):
    expected = {row["sample_id"]: row for row in samples}
    digest = file_hash(input_path)
    rollouts = {}
    run = None
    for path in paths:
        entries = read_jsonl(path)
        header = entries.pop(0)["run"]
        if header["inputs_sha256"] != digest or header["sampling"]["n"] != 8 or not header["adapter_sha256"]:
            raise ValueError(f"Rollouts do not match this SFT candidate pool: {path}")
        if run is not None and run != header:
            raise ValueError("Rollout files use different policies or sampling configurations")
        run = header
        for entry in entries:
            key, replies = entry["sample_id"], entry["completions"]
            if key not in expected or key in rollouts or len(replies) != 8:
                raise ValueError(f"Unexpected or incomplete rollout group: {key}")
            grades = [grade_sample(expected[key], reply) for reply in replies]
            result = [sum(weight * bool(grade[name]) for name, weight in REWARD_WEIGHTS.items()) for grade in grades]
            correct = sum(grade["answer"] for grade in grades)
            rollouts[key] = {
                "matches": correct, "correctness": correct / 8, "reward_variance": pvariance(result),
                "per_rollout_reward": result, "difficulty": ("hard" if correct <= 2 else "medium"
                    if correct <= 5 else "easy") if 0 < correct < 8 else None,
            }
    if expected.keys() != rollouts.keys():
        raise ValueError(f"Expected rollouts for all candidates. Missing {len(expected.keys() - rollouts.keys())}")
    return [{**sample, **rollouts[sample["sample_id"]]} for sample in samples], run


def select_exact(samples, total, mixed):
    valid = [row for row in samples if row["difficulty"] and row["reward_variance"] > 0 and
             (mixed or row["variant_type"] == "original")]
    tasks = quota(total, TASKS, GRPO_QUESTION_WEIGHTS)
    difficulty = quota(total, DIFFICULTIES, (20, 50, 30))
    filters = [("question_type", key, value) for key, value in tasks.items()] + [
        ("difficulty", key, value) for key, value in difficulty.items()
    ]
    if mixed:
        filters += [("variant_type", kind, total // 2) for kind in ("original", "counterfactual")]
    if len(valid) < total:
        raise ValueError(f"Only {len(valid)} informative candidates available for {total} GRPO samples")
    matrix = np.asarray([[row[field] == key for row in valid] for field, key, _ in filters], dtype=int)
    counts = np.array([value for _, _, value in filters])
    result = milp(
        [-row["reward_variance"] + index * 1e-10 for index, row in enumerate(valid)],
        integrality=np.ones(len(valid)), bounds=Bounds(0, 1),
        constraints=LinearConstraint(matrix, counts, counts), options={"time_limit": 45},
    )
    if not result.success:
        supply = Counter((row["question_type"], row["difficulty"], row["variant_type"]) for row in valid)
        raise ValueError(f"GRPO quotas infeasible. Available task/difficulty/variant counts: {dict(supply)}")
    selected = [row for row, keep in zip(valid, result.x, strict=True) if keep > .5]
    if len(selected) != total or any(
        sum(row[field] == key for row in selected) != target for field, key, target in filters
    ):
        raise ValueError("GRPO selector returned an invalid allocation")
    return selected


def write_original_control_pool(dataset, output):
    from chartqa.data.chart_build import sample_record
    from chartqa.data.chart_validate import dataset_specs

    specs = dataset_specs(dataset.resolve())
    masters = [row for row in read_jsonl(dataset / "master.jsonl") if
               row["role"] == "grpo_candidates" and row["variant_type"] == "original"]
    questions = {}
    for row in masters:
        questions.setdefault(row["source_chart_id"], set()).add(Question.from_dict(row["question_program"]))
    generated = []
    for row in masters:
        chart_id = row["source_chart_id"]
        chart, _ = specs[chart_id]
        used = questions[chart_id]
        rng = random.Random(f"grpo-original:{row['pair_id']}")
        program = next((program for program in question_candidates(chart, row["question_type"], rng, count=120)
                        if program not in used), None)
        if program is None:
            raise ValueError(f"No distinct GRPO control question for {row['pair_id']}")
        used.add(program)
        gold = evaluate(chart, program, chart.values)
        serial = int(row["pair_id"].rsplit("_p", 1)[1])
        generated.append(sample_record(chart, "grpo_original_control", serial, program, gold,
                                       None, None, None, gold, "control"))
    output.mkdir(parents=True, exist_ok=False)
    jsonl(output / "master.jsonl", generated)
    jsonl(output / "inputs.jsonl", ({"sample_id": row["sample_id"], **swift_input(row)} for row in generated))
    return {"original_control_candidates": len(generated)}


def select(dataset, paths, output, control_pool=None, control_paths=()):
    main_rows = [row for row in read_jsonl(dataset / "master.jsonl") if row["role"] == "grpo_candidates"]
    scored, run = score_rollouts(main_rows, dataset / "grpo_candidates.jsonl", paths)
    extra = []
    if control_pool and control_paths:
        extra, extra_run = score_rollouts(read_jsonl(control_pool / "master.jsonl"), control_pool / "inputs.jsonl",
                                         control_paths)
        settings = ("adapter_sha256", "model_config_sha256", "sampling", "seed")
        if any(extra_run[key] != run[key] for key in settings):
            raise ValueError("Original controls and mixed candidates require the same SFT rollout policy")
    elif bool(control_pool) != bool(control_paths):
        raise ValueError("Supply both the original candidate pool and its rollout logs")
    target = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))["grpo_target"]
    mixed = select_exact(scored, target, mixed=True)
    original = select_exact(scored + extra, target, mixed=False)
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    summary = {"grpo_target": target, "run": run, "candidate_count": len(scored),
               "control_candidate_count": len(extra),
               "correct_counts": dict(Counter(row["matches"] for row in scored)),
               "releases": {"original_E4_E5": len(original), "mixed_E6": len(mixed)}}
    with TemporaryDirectory(prefix=".grpo-", dir=output.parent) as temporary:
        staging = Path(temporary) / "selection"
        staging.mkdir()
        jsonl(staging / "candidate_scores.jsonl", ({key: row[key] for key in (
            "sample_id", "question_type", "variant_type", "matches", "correctness", "difficulty",
            "reward_variance", "per_rollout_reward")} for row in scored + extra))
        for group, items in (("original_E4_E5", original), ("mixed_E6", mixed)):
            jsonl(staging / group / "master.jsonl", ({**row, "difficulty_source": "sft_rollouts"} for row in items))
            jsonl(staging / group / "grpo_train.jsonl", map(grpo_record, items))
        json_file(staging / "manifest.json", summary)
        staging.rename(output)
    return summary
