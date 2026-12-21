"""Verify coverage, source isolation, replayed answers, PNGs and exported prompts."""

import json
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path, PurePosixPath

from PIL import Image

from chartqa.data.chart_interventions import allowed_values, changed_cells, validate_edit
from chartqa.data.chart_plan import FORMAL_SFT_ARITHMETIC_PAIRS, PROFILES, ROLES, chart_quota, pair_quotas
from chartqa.data.chart_questions import Question, evaluate
from chartqa.data.chart_records import file_hash, grpo_record, read_jsonl, sft_record, swift_input
from chartqa.data.chart_render import render_signature
from chartqa.data.chart_spec import ChartSpec, number_text, table_key
from chartqa.data.chartqa_sources import pixel_hash


def assert_valid(condition, message):
    if not condition:
        raise ValueError(message)


def local_path(root, relative):
    path = PurePosixPath(relative)
    assert_valid(not path.is_absolute() and all(part not in {"..", "."} and ":" not in part
                                              for part in path.parts) and "\\" not in relative,
                 f"Nonportable dataset path: {relative}")
    candidate = root.joinpath(*path.parts)
    assert_valid(candidate.resolve().is_relative_to(root), f"Path outside dataset: {relative}")
    return candidate


def dataset_specs(root):
    pairs = [(ChartSpec.from_dict({key: value for key, value in item.items() if key != "role"}), item["role"])
             for item in read_jsonl(root / "chart_specs.jsonl")]
    specs = {chart.chart_id: (chart, role) for chart, role in pairs}
    assert_valid(len(specs) == len(pairs) == len({chart.family_id for chart, _ in pairs}),
                 "Repeated chart ID or family across the split allocation")
    table_roles = {}
    for chart, role in specs.values():
        rendered_table = table_key(chart.categories, chart.series, chart.values)
        for fingerprint in {rendered_table, chart.source.get("table_fingerprint", rendered_table)}:
            previous = table_roles.setdefault(fingerprint, (chart.family_id, role))
            assert_valid(previous == (chart.family_id, role), f"Repeated source or rendered table: {chart.chart_id}")
    return specs


def gold_matches(row, chart, question, values):
    gold = evaluate(chart, question, values)
    evidence = [{"key": chart.key((i, j)), "category": chart.categories[i], "series": chart.series[j],
                 "value": gold.evidence[chart.key((i, j))]} for i, j in question.cells]
    return (row["answer"] == gold.answer and row["answer_type"] == gold.answer_type
            and row["evidence"] == evidence and row["calculation"] == gold.calculation)


def original_values(chart):
    return {chart.key((i, j)): number_text(chart.values[i][j]) for i, j in chart.cells}


def verify_pair(pair, chart, images):
    assert_valid(len(pair) == 2 and {item["variant_type"] for item in pair} == {"original", "counterfactual"},
                 f"Invalid pair membership: {pair[0]['pair_id']}")
    before, after = sorted(pair, key=lambda row: row["variant_type"] != "original")
    label = before["pair_id"]
    shared = ("pair_id", "role", "split", "source_chart_id", "family_id", "question", "question_type",
              "answer_type", "question_program", "original_data", "modified_data",
              "modification_type", "modified_elements", "answer_changed", "original_answer", "operation")
    assert_valid(all(before[key] == after[key] for key in shared), f"Pair metadata drift: {label}")
    question = Question.from_dict(before["question_program"])
    keys = {chart.key(cell) for cell in chart.cells}
    assert_valid(set(before["modified_data"]) == keys and before["original_data"] == original_values(chart),
                 f"ChartSpec table differs from the pair: {label}")
    edited = tuple(tuple(Decimal(before["modified_data"][chart.key((i, j))])
                        for j in range(len(chart.series))) for i in range(len(chart.categories)))
    assert_valid(validate_edit(chart, question, before["modification_type"], chart.values, edited,
                               before["answer_changed"]), f"Invalid intervention: {label}")
    assert_valid([chart.key(cell) for cell in sorted(changed_cells(chart.values, edited))] == before["modified_elements"],
                 f"Wrong edited cell list: {label}")
    assert_valid(gold_matches(before, chart, question, chart.values) and gold_matches(after, chart, question, edited)
                 and before["answer"] == before["original_answer"]
                 and (before["answer"] != after["answer"]) == before["answer_changed"], f"Wrong gold: {label}")
    assert_valid(before["image"] != after["image"] and
                 images[before["image"]]["pixels_sha256"] != images[after["image"]]["pixels_sha256"],
                 f"No actual image difference: {label}")
    for sample, values in ((before, chart.values), (after, edited)):
        entry = images[sample["image"]]
        assert_valid(entry["source_chart_id"] == chart.chart_id and entry["family_id"] == chart.family_id
                     and entry["chart_spec_sha256"] == render_signature(chart, values),
                     f"Image provenance or render configuration mismatch: {sample['sample_id']}")


def check_exports(root, grouped, original_controls):
    sft = grouped["sft"]
    originals = [row for row in sft if row["variant_type"] == "original"]
    dev = grouped["validation"]
    for file, rows, convert in (
        ("sft_train.jsonl", sft, sft_record), ("sft_dev.jsonl", dev, sft_record),
        ("grpo_dev.jsonl", dev, grpo_record), ("experiments/E1/sft_train.jsonl", originals, sft_record),
        ("experiments/E2/sft_train.jsonl", originals + original_controls, sft_record),
        ("test_inputs.jsonl", grouped["test"], None), ("grpo_candidates.jsonl", grouped["grpo_candidates"], None),
    ):
        expected = ([convert(row) for row in rows] if convert else
                    [{"sample_id": row["sample_id"], **swift_input(row)} for row in rows])
        assert_valid(read_jsonl(root / file) == expected, f"Export format or label drift in {file}")


def verify(root):
    root = Path(root).resolve()
    metadata = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    profile = metadata["profile"]
    specs = dataset_specs(root)
    image_rows = read_jsonl(root / "image_index.jsonl")
    images = {item["image"]: item for item in image_rows}
    assert_valid(len(images) == len(image_rows) == 3 * len(specs), "Image index count or duplication")
    pixel_roles = {}
    for relative, item in images.items():
        image_file = local_path(root, relative)
        chart, role = specs[item["source_chart_id"]]
        with Image.open(image_file) as decoded:
            decoded.load()
            assert_valid(decoded.format == "PNG" and list(decoded.size) == item["size"] ==
                         [chart.render["width"], chart.render["height"]], f"Invalid image: {relative}")
            digest = pixel_hash(decoded.convert("RGB"))
            assert_valid(decoded.info.get("ChartSpec") == item["chart_spec_sha256"] and
                         digest == item["pixels_sha256"] and file_hash(image_file) == item["sha256"],
                         f"Image bytes changed: {relative}")
        prior = pixel_roles.setdefault(digest, (chart.family_id, role))
        assert_valid(prior == (chart.family_id, role), f"Equal pixels in different chart families: {relative}")
    rows = read_jsonl(root / "master.jsonl")
    controls = read_jsonl(root / "controls/original_questions.jsonl")
    unique_ids, unique_inputs = set(), set()
    pairs, grouped = defaultdict(list), defaultdict(list)
    for row in rows + controls:
        label = row["sample_id"]
        chart, role = specs[row["source_chart_id"]]
        image = images[row["image"]]
        assert_valid(role in ROLES and row["family_id"] == chart.family_id and row["chart_type"] == chart.chart_type
                     and row["source_kind"] == chart.source["kind"] and image["source_chart_id"] == chart.chart_id,
                     f"Invalid sample source mapping: {label}")
        input_key = (image["pixels_sha256"], " ".join(row["question"].casefold().split()))
        assert_valid(label not in unique_ids and input_key not in unique_inputs, f"Duplicate sample: {label}")
        unique_ids.add(label)
        unique_inputs.add(input_key)
        question = Question.from_dict(row["question_program"])
        assert_valid(row["question"] == question.text(chart) and row["question_type"] == question.task
                     and row["operation"] == question.operation and len(set(question.cells)) == len(question.cells),
                     f"Invalid question program: {label}")
        expected_split = {"validation": "validation", "test": "test"}.get(role, "train")
        assert_valid(row["split"] == expected_split, f"Wrong data split: {label}")
        if row["pair_id"]:
            assert_valid(row["role"] == role, f"Wrong data role: {label}")
            pairs[row["pair_id"]].append(row)
            grouped[role].append(row)
        else:
            assert_valid(role == "sft" and row["role"] == "sft_original_control"
                         and row["variant_type"] == "original" and row["modified_data"] is None
                         and row["modification_type"] is None and row["answer_changed"] is None
                         and gold_matches(row, chart, question, chart.values), f"Invalid SFT control: {label}")
    for pair in pairs.values():
        chart = specs[pair[0]["source_chart_id"]][0]
        assert_valid(allowed_values(chart, chart.values), f"Invalid original chart values: {chart.chart_id}")
        verify_pair(pair, chart, images)
    for role in ROLES:
        group = grouped[role]
        charts = [chart for chart, allocated in specs.values() if allocated == role]
        assert_valid(Counter(chart.chart_type for chart in charts) == chart_quota(profile, role)
                     and len(group) == PROFILES[profile][role]
                     and Counter(Counter(row["source_chart_id"] for row in group).values()) == {4: len(charts)},
                     f"Incorrect size, chart coverage or pairs per family: {role}")
        cf = [row for row in group if row["variant_type"] == "counterfactual"]
        expected_tasks, expected_edits, expected_effect = pair_quotas(profile, role)
        assert_valid(Counter(row["question_type"] for row in cf) == expected_tasks
                     and Counter(row["modification_type"] for row in cf) == expected_edits
                     and Counter(row["answer_changed"] for row in cf) == expected_effect,
                     f"Failed task, strategy or answer change quotas: {role}")
    cf = [row for row in grouped["sft"] if row["variant_type"] == "counterfactual"]
    assert_valid(Counter((row["source_chart_id"], row["question_type"]) for row in controls) ==
                 Counter((row["source_chart_id"], row["question_type"]) for row in cf),
                 "Original-only control questions are not matched to SFT families and question types")
    arithmetic_counts = metadata["groups"]["sft"].get("arithmetic_operations")
    if arithmetic_counts is not None:
        expected = FORMAL_SFT_ARITHMETIC_PAIRS
        assert_valid(profile == "formal" and arithmetic_counts == {op: 2 * n for op, n in expected.items()},
                     "Invalid formal SFT arithmetic quota in manifest")
        for variant in ("original", "counterfactual"):
            actual = Counter(row["operation"] for row in grouped["sft"]
                             if row["variant_type"] == variant and row["question_type"] == "arithmetic")
            assert_valid(actual == expected, f"Incorrect formal SFT arithmetic coverage for {variant}: {actual}")
        actual_controls = Counter((row["source_chart_id"], row["operation"]) for row in controls
                                  if row["question_type"] == "arithmetic")
        expected_controls = Counter((row["source_chart_id"], row["operation"]) for row in cf
                                    if row["question_type"] == "arithmetic")
        assert_valid(actual_controls == expected_controls, "Arithmetic controls differ by family or operation")
    source_rows = read_jsonl(root / "source_images.jsonl")
    source_by_id = {row["source_chart_id"]: row for row in source_rows}
    original_ids = {chart.chart_id for chart, _ in specs.values() if chart.source["kind"] == "chartqa"}
    assert_valid(len(source_rows) == len(source_by_id) and set(source_by_id) == original_ids,
                 "Unmodified source images are incomplete")
    for chart_id, item in source_by_id.items():
        chart, _ = specs[chart_id]
        assert_valid(file_hash(local_path(root, item["image"])) == item["sha256"] == chart.source["image_sha256"]
                     and item["image"] not in images and item["source"] == chart.source["image"],
                     f"Raw original image changed: {chart_id}")
    check_exports(root, grouped, controls)
    report = {
        "status": "passed", "profile": profile, "verified_master_samples": len(rows), "verified_pairs": len(pairs),
        "verified_rendered_images": len(images), "verified_original_source_images": len(source_rows),
        "verified_original_only_controls": len(controls),
        "duplicate_samples": 0, "shared_chart_families_between_roles": 0,
        "verified_stages": {role: len(grouped[role]) for role in ROLES},
        "human_review": metadata["human_review"],
    }
    if arithmetic_counts is not None:
        report["sft_arithmetic_operations"] = arithmetic_counts
    return report
