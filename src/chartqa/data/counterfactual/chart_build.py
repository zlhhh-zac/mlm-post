"""Build reproducible counterfactual datasets and their matched SFT controls."""

import json
import os
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
from itertools import combinations, combinations_with_replacement
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from chartqa.data.chart_interventions import changed_cells, construct_pair, validate_edit
from chartqa.data.chart_plan import FORMAL_SFT_ARITHMETIC_PAIRS, PROFILES, ROLES, allocate_families, schedule_pairs
from chartqa.data.chart_questions import Question, evaluate, question_candidates
from chartqa.data.chart_records import file_hash, grpo_record, json_file, jsonl, read_jsonl, sft_record, swift_input
from chartqa.data.chart_render import render_png
from chartqa.data.chart_spec import ChartSpec, number_text, sha256


def sample_record(chart, role, serial, question, gold, modified, strategy, changed, original_gold, variant):
    is_control = variant == "control"
    pair_id = None if is_control else f"{chart.chart_id}_p{serial:02d}"
    is_cf = variant == "counterfactual"
    image_id = f"cf{serial:02d}" if is_cf else "original"
    edited = sorted(changed_cells(chart.values, modified)) if modified else []
    task = question.task
    difficulty = ("easy" if task in {"lookup", "extreme"} else "hard" if task in {"ratio", "multi_step"}
                  else "medium")
    split = {"validation": "validation", "test": "test"}.get(role, "train")

    def data_table(matrix):
        return {chart.key((i, j)): number_text(matrix[i][j]) for i, j in chart.cells}

    return {
        "sample_id": f"{chart.chart_id}_control_{serial:02d}" if is_control else f"{pair_id}_{variant}",
        "chart_id": f"{chart.chart_id}_{image_id}", "source_chart_id": chart.chart_id, "family_id": chart.family_id,
        "pair_id": pair_id, "image": f"images/{chart.chart_id}/{image_id}.png", "chart_type": chart.chart_type,
        "question_type": task, "difficulty": None if role == "grpo_candidates" else difficulty,
        "difficulty_source": None if role == "grpo_candidates" else "question_program",
        "variant_type": "original" if is_control else variant,
        "question": question.text(chart), "answer": gold.answer, "answer_type": gold.answer_type,
        "original_data": data_table(chart.values), "modified_data": data_table(modified) if modified else None,
        "modification_type": strategy, "modified_elements": [chart.key(cell) for cell in edited],
        "answer_changed": changed, "original_answer": original_gold.answer,
        "evidence": [{"key": chart.key((i, j)), "category": chart.categories[i], "series": chart.series[j],
                      "value": gold.evidence[chart.key((i, j))]} for i, j in question.cells],
        "calculation": gold.calculation, "operation": question.operation, "question_program": question.as_dict(),
        "split": split, "role": role, "source_kind": chart.source["kind"],
    }


def plan_chart(chart, role, jobs, rng):
    used = set()
    rows = []
    variants = []
    for serial, (task, strategy, changed) in enumerate(jobs, 1):
        question, modified, original_gold, cf_gold = construct_pair(chart, task, strategy, changed, rng, used)
        used.add(question)
        for key, gold in (("original", original_gold), ("counterfactual", cf_gold)):
            rows.append(sample_record(chart, role, serial, question, gold, modified, strategy, changed,
                                      original_gold, key))
        variants.append((f"cf{serial:02d}", modified))
    controls = []
    if role == "sft":
        for serial, (task, _, _) in enumerate(jobs, 1):
            question = next((choice for choice in question_candidates(chart, task, rng, count=100)
                             if choice not in used), None)
            if question is None:
                raise ValueError(f"No additional {task} control question for {chart.chart_id}")
            gold = evaluate(chart, question, chart.values)
            controls.append(sample_record(chart, "sft_original_control", serial, question, gold, None, None,
                                          None, gold, "control"))
            used.add(question)
    return chart, rows, controls, [("original", chart.values), *variants]


def plan_dataset(charts, profile, role, seed):
    rng = random.Random(f"{seed}:{profile}:{role}")
    records = []
    for members, options in schedule_pairs(charts, profile, role):
        for attempt in range(6):
            rng.shuffle(members)
            remaining = list(options)
            rng.shuffle(remaining)
            group = []
            try:
                for chart in members:
                    key = f"{seed}:{profile}:{chart.chart_id}:{attempt}"
                    jobs = remaining[:2]
                    try:
                        plan = plan_chart(chart, role, jobs, random.Random(key))
                    except ValueError as first_error:
                        counts = Counter(remaining)
                        for alternative in combinations_with_replacement(list(counts), 2):
                            if list(alternative) == jobs or Counter(alternative) - counts:
                                continue
                            try:
                                plan = plan_chart(chart, role, alternative, random.Random(key))
                            except ValueError:
                                continue
                            jobs = alternative
                            break
                        else:
                            raise first_error
                    for job in jobs:
                        remaining.remove(job)
                    group.append(plan)
            except ValueError as error:
                failure = error
            else:
                records.extend(group)
                break
        else:
            raise ValueError(f"Unable to schedule {role}: {failure}") from failure
    return records


def arithmetic_questions(chart, operation, previous, used):
    if previous.operation == operation:
        yield previous
        return
    width = 3 if operation == "mean" else 2
    preferred = set(previous.cells)
    choices = sorted(combinations(chart.cells, width), key=lambda cells: (-len(preferred.intersection(cells)), cells))
    for cells in choices:
        question = Question(operation, cells)
        if question not in used:
            yield question


def arithmetic_option(chart, original, control, modified, operation, used):
    before, after = chart.values, modified
    changed = changed_cells(before, after)
    expected = original["answer_changed"]
    previous = Question.from_dict(original["question_program"])
    prior_control = Question.from_dict(control["question_program"])
    for question in arithmetic_questions(chart, operation, previous, used):
        if bool(changed.intersection(question.cells)) != expected:
            continue
        original_gold, edited_gold = evaluate(chart, question, before), evaluate(chart, question, after)
        if (original_gold.answer != edited_gold.answer) != expected:
            continue
        if not validate_edit(chart, question, original["modification_type"], before, after, expected):
            continue
        extra = next(arithmetic_questions(chart, operation, prior_control, used | {question}), None)
        if extra is not None:
            return question, original_gold, edited_gold, extra
    return None


def balance_arithmetic(charts, training, controls, seed, quotas=FORMAL_SFT_ARITHMETIC_PAIRS):
    """Assign arithmetic subtypes while keeping charts, edits and pair meanings fixed."""
    from scipy.optimize import linear_sum_assignment

    used = defaultdict(set)
    for row in training + controls:
        used[row["source_chart_id"]].add(Question.from_dict(row["question_program"]))
    by_id = {row["sample_id"]: row for row in controls}
    jobs = []
    for row in training:
        if row["question_type"] != "arithmetic" or row["variant_type"] != "original":
            continue
        chart = charts[row["source_chart_id"]]
        serial = int(row["pair_id"].rsplit("_p", 1)[1])
        control = by_id[f"{chart.chart_id}_control_{serial:02d}"]
        modified = tuple(tuple(Decimal(row["modified_data"][chart.key((i, j))]) for j in range(len(chart.series)))
                         for i in range(len(chart.categories)))
        jobs.append((chart, row, control, serial, modified))
    slots = [operation for operation, count in quotas.items() for _ in range(count)]
    if len(jobs) != len(slots):
        raise ValueError(f"Arithmetic quotas require {len(slots)} pairs; found {len(jobs)}")
    random.Random(seed).shuffle(jobs)
    costs = []
    for chart, row, control, _, modified in jobs:
        options = {
            operation: ((len(jobs) + 1) * (row["operation"] != operation) + (control["operation"] != operation)
                        if arithmetic_option(chart, row, control, modified, operation, used[chart.chart_id]) else float("inf"))
            for operation in quotas
        }
        costs.append([options[operation] for operation in slots])
    try:
        rows, assignment = linear_sum_assignment(costs)
    except ValueError as error:
        raise ValueError(f"Existing chart pairs cannot meet the arithmetic quotas {quotas}") from error
    replacements, extra_replacements = {}, {}
    for index, column in zip(rows, assignment, strict=True):
        chart, row, control, serial, modified = jobs[index]
        operation = slots[column]
        reserved = used[chart.chart_id]
        option = arithmetic_option(chart, row, control, modified, operation, reserved)
        if option is None:
            raise ValueError(f"No distinct {operation} question and control for {row['pair_id']}")
        question, original_gold, edited_gold, extra = option
        if row["operation"] != operation:
            for variant, gold in (("original", original_gold), ("counterfactual", edited_gold)):
                sample = sample_record(chart, "sft", serial, question, gold, modified, row["modification_type"],
                                       row["answer_changed"], original_gold, variant)
                replacements[sample["sample_id"]] = sample
        if control["operation"] != operation:
            gold = evaluate(chart, extra, chart.values)
            sample = sample_record(chart, "sft_original_control", serial, extra, gold, None, None, None, gold, "control")
            extra_replacements[sample["sample_id"]] = sample
        reserved.update((question, extra))
    return replacements, extra_replacements


def replace_samples(rows, replacements):
    return [replacements.get(row["sample_id"], row) for row in rows]


def render_family(job):
    destination, chart, images = job
    path = destination / "images" / chart.chart_id
    path.mkdir(parents=True, exist_ok=True)
    return [{
        "image": f"images/{chart.chart_id}/{name}.png", "source_chart_id": chart.chart_id,
        "family_id": chart.family_id, **render_png(chart, values, path / f"{name}.png"),
    } for name, values in images]


def materialize_images(destination, plans, workers):
    jobs = ((destination, chart, images) for chart, _, _, images in plans)
    image_index = []
    if workers == 1:
        for job in jobs:
            image_index.extend(render_family(job))
        return image_index
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for index, rows in enumerate(pool.map(render_family, jobs, chunksize=4), 1):
            image_index.extend(rows)
            if index % 100 == 0 or index == len(plans):
                print(f"Rendered and checked {index}/{len(plans)} chart families", flush=True)
    return image_index


def copy_raw_controls(destination, plans, archive_path):
    sources = []
    comparisons = []
    with ZipFile(archive_path) as archive:
        for chart, samples, _, _ in plans:
            if chart.source["kind"] != "chartqa":
                continue
            raw = archive.read(chart.source["image"])
            if sha256(raw) != chart.source["image_sha256"]:
                raise ValueError(f"Source chart bytes changed: {chart.chart_id}")
            path = f"source_images/{chart.chart_id}.png"
            local = destination / path
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_bytes(raw)
            sources.append({"source_chart_id": chart.chart_id, "family_id": chart.family_id, "image": path,
                            "source": chart.source["image"], "sha256": chart.source["image_sha256"],
                            "rendered_subset": chart.source["rendered_subset"]})
            if not chart.source["rendered_subset"] and samples[0]["role"] == "sft":
                for sample in samples:
                    if sample["variant_type"] == "original":
                        comparisons.append({
                            "sample_id": sample["sample_id"], "source_chart_id": chart.chart_id,
                            "image": path, "redrawn_image": sample["image"],
                            "question": sample["question"], "answer": sample["answer"],
                        })
    jsonl(destination / "source_images.jsonl", sources)
    jsonl(destination / "controls/real_vs_redraw.jsonl", comparisons)
    return len(sources), len(comparisons)


def export_sft(destination, training, controls):
    original = [row for row in training if row["variant_type"] == "original"]
    jsonl(destination / "sft_train.jsonl", map(sft_record, training))
    jsonl(destination / "controls/original_questions.jsonl", controls)
    jsonl(destination / "experiments/E1/sft_train.jsonl", map(sft_record, original))
    jsonl(destination / "experiments/E2/sft_train.jsonl", map(sft_record, original + controls))


def export_data(destination, grouped, controls):
    dev = grouped["validation"]
    test = grouped["test"]
    pool = grouped["grpo_candidates"]
    jsonl(destination / "master.jsonl", (row for rows in grouped.values() for row in rows))
    export_sft(destination, grouped["sft"], controls)
    jsonl(destination / "sft_dev.jsonl", map(sft_record, dev))
    jsonl(destination / "grpo_dev.jsonl", map(grpo_record, dev))
    jsonl(destination / "test_inputs.jsonl", ({"sample_id": row["sample_id"], **swift_input(row)} for row in test))
    jsonl(destination / "grpo_candidates.jsonl", ({"sample_id": row["sample_id"], **swift_input(row)} for row in pool))


def describe(rows, plans):
    cf = [row for row in rows if row["variant_type"] == "counterfactual"]
    source = Counter(chart.source["kind"] for chart, _, _, _ in plans)
    return {
        "samples": len(rows), "pairs": len(cf), "families": len(plans),
        "chart_types": dict(Counter(row["chart_type"] for row in rows)),
        "question_types": dict(Counter(row["question_type"] for row in rows)),
        "modification_types": dict(Counter(row["modification_type"] for row in cf)),
        "answer_changed": sum(row["answer_changed"] for row in cf),
        "answer_unchanged": sum(not row["answer_changed"] for row in cf),
        "family_sources": dict(source), "chartqa_fraction": round(source["chartqa"] / len(plans), 4),
        "family_sources_by_chart_type": {
            kind: dict(Counter(chart.source["kind"] for chart, _, _, _ in plans if chart.chart_type == kind))
            for kind in sorted({chart.chart_type for chart, _, _, _ in plans})
        },
    }


def build(library, archive, output, profile, seed=42, real_fraction=.8, workers=None, plan_only=False):
    source_manifest = json.loads((library / "manifest.json").read_text(encoding="utf-8"))
    charts = list(map(ChartSpec.from_dict, read_jsonl(library / "charts.jsonl")))
    chosen = allocate_families(charts, profile, seed, real_fraction)
    planned, grouped, controls = {}, {}, []
    for role in ROLES:
        plans = plan_dataset(chosen[role], profile, role, seed)
        planned[role] = plans
        grouped[role] = [row for _, rows, _, _ in plans for row in rows]
        controls.extend(row for _, _, extras, _ in plans for row in extras)
        print(f"Planned {role}: {len(grouped[role])} samples from {len(plans)} families", flush=True)
    if profile == "formal":
        replacements, extra_replacements = balance_arithmetic(
            {chart.chart_id: chart for chart in chosen["sft"]}, grouped["sft"], controls, seed,
        )
        for _, rows, extras, _ in planned["sft"]:
            rows[:] = replace_samples(rows, replacements)
            extras[:] = replace_samples(extras, extra_replacements)
        grouped["sft"] = replace_samples(grouped["sft"], replacements)
        controls = replace_samples(controls, extra_replacements)
    plans = [plan for role_plans in planned.values() for plan in role_plans]
    manifest = {
        "profile": profile, "seed": seed, "chartqa_target_fraction": real_fraction, "source_library": source_manifest,
        "library_sha256": file_hash(library / "charts.jsonl"),
        "groups": {role: describe(grouped[role], planned[role]) for role in ROLES},
        "grpo_target": PROFILES[profile]["grpo"], "grpo_status": "awaiting_sft_checkpoint_rollouts",
        "human_review": {"minimum_samples": 300, "target_accuracy": .98, "status": "pending"},
        "original_only_controls": len(controls),
    }
    if profile == "formal":
        manifest["groups"]["sft"]["arithmetic_operations"] = {
            operation: count * 2 for operation, count in FORMAL_SFT_ARITHMETIC_PAIRS.items()
        }
    if plan_only:
        return manifest
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Dataset destination already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    from chartqa.data.chart_validate import verify

    workers = workers or min(8, os.cpu_count() or 1)
    with TemporaryDirectory(prefix=f".building-{output.name}-", dir=output.parent) as temporary:
        destination = Path(temporary) / "dataset"
        destination.mkdir()
        jsonl(destination / "chart_specs.jsonl", ({**chart.as_dict(), "role": role}
              for role, selections in planned.items() for chart, _, _, _ in selections))
        image_index = materialize_images(destination, plans, workers)
        jsonl(destination / "image_index.jsonl", image_index)
        sources, raw_controls = copy_raw_controls(destination, plans, archive)
        manifest.update({"rendered_images": len(image_index), "source_images": sources,
                         "raw_image_style_controls": raw_controls})
        export_data(destination, grouped, controls)
        json_file(destination / "manifest.json", manifest)
        report = verify(destination)
        json_file(destination / "automatic_validation.json", report)
        destination.rename(output)
    return manifest
