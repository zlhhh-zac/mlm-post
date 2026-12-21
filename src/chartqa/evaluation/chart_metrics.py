"""Score structured answers without giving gold fields to the vision model."""

import json
import re
from collections import defaultdict
from decimal import Decimal

from chartqa.data.chart_records import evidence_dict, file_hash, read_jsonl
from chartqa.data.chart_spec import clean_label, parse_number


TAGS = {name: re.compile(rf"<{name}>\s*(.*?)\s*</{name}>", re.DOTALL)
        for name in ("evidence", "calculation", "answer")}
STRUCTURE = re.compile(
    r"\s*<evidence>\s*(.*?)\s*</evidence>\s*<calculation>\s*(.*?)\s*</calculation>"
    r"\s*<answer>\s*(.*?)\s*</answer>\s*", re.DOTALL,
)
REWARD_WEIGHTS = {"answer": 1.0, "evidence": .25, "calculation": .15, "format": .1}


def unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Repeated evidence key")
    return result


def parse_evidence(text):
    try:
        result = json.loads(text, object_pairs_hook=unique_object, parse_float=Decimal, parse_int=Decimal)
    except (TypeError, ValueError, ArithmeticError):
        return None
    if isinstance(result, dict) and result and all(
        isinstance(value, Decimal) and value.is_finite() for value in result.values()
    ):
        return result
    return None


def field(completion, name):
    matches = TAGS[name].findall(completion)
    return matches[0] if len(matches) == 1 else None


def answer_text(completion):
    tagged = field(completion, "answer")
    if tagged is not None:
        return tagged.strip()
    return completion.strip() if not re.search(r"</?(?:evidence|calculation|answer)>", completion) else ""


def answer_correct(gold, prediction, answer_type):
    if answer_type in {"number", "percentage"}:
        number = parse_number(prediction)
        return number is not None and number == parse_number(gold)
    if answer_type == "ranking":
        return [clean_label(piece).casefold() for piece in prediction.split("|")] == [
            clean_label(piece).casefold() for piece in gold.split("|")
        ]
    return bool(prediction) and clean_label(prediction).casefold() == clean_label(gold).casefold()


def normalize_calculation(value):
    return re.sub(r"\s+", "", value.casefold().replace("×", "*").replace("÷", "/").replace("−", "-"))


def grade_completion(completion, solution, answer_type, evidence, calculation):
    parsed = parse_evidence(field(completion, "evidence"))
    expected = {key: Decimal(value) for key, value in evidence.items()}
    found_calculation = field(completion, "calculation")
    calc_ok = found_calculation is not None and (
        normalize_calculation(found_calculation) == normalize_calculation(calculation or "none")
    )
    answer = answer_text(completion)
    return {
        "parsed_answer": answer, "answer": answer_correct(solution, answer, answer_type),
        "evidence": parsed == expected, "calculation": calc_ok if calculation else None,
        "format": bool(STRUCTURE.fullmatch(completion)) and parsed is not None and bool(found_calculation and answer),
    }


def grade_sample(sample, completion):
    return grade_completion(completion, sample["answer"], sample["answer_type"], evidence_dict(sample),
                            sample["calculation"])


def read_predictions(prediction_files, rows, inputs_file):
    target = {row["sample_id"] for row in rows}
    digest = file_hash(inputs_file)
    predictions = {}
    metadata = None
    for path in prediction_files:
        entries = read_jsonl(path)
        if entries and "run" in entries[0]:
            run = entries.pop(0)["run"]
            if run["inputs_sha256"] != digest:
                raise ValueError(f"Mismatching input digest in {path}")
            if metadata is not None and run != metadata:
                raise ValueError("Prediction files use different model or decode settings")
            metadata = run
        for entry in entries:
            key = entry["sample_id"]
            if key not in target or key in predictions or not isinstance(entry["completion"], str):
                raise ValueError(f"Unexpected or duplicate prediction {key}")
            predictions[key] = entry["completion"]
    if set(predictions) != target:
        raise ValueError(f"Missing predictions for {len(target - set(predictions))} samples")
    return predictions, metadata


def count_metric(results):
    outcomes = [bool(result) for result in results if result is not None]
    return {"correct": sum(outcomes), "total": len(outcomes),
            "accuracy": sum(outcomes) / len(outcomes) if outcomes else None}


def pair_metrics(pairs):
    pairs = list(pairs)
    judged = [item for pair in pairs for item in pair]
    return {
        "original_accuracy": count_metric(a["answer"] for a, _ in pairs),
        "counterfactual_accuracy": count_metric(b["answer"] for _, b in pairs),
        "pair_accuracy": count_metric(a["answer"] and b["answer"] for a, b in pairs),
        "stale_answer_rate": count_metric(b["stale"] for _, b in pairs if b["answer_changed"]),
        "invariance_accuracy": count_metric(a["answer"] and b["answer"] for a, b in pairs if not b["answer_changed"]),
        "evidence_accuracy": count_metric(item["evidence"] for item in judged),
        "calculation_accuracy": count_metric(item["calculation"] for item in judged),
        "format_accuracy": count_metric(item["format"] for item in judged),
    }


def score_pairs(dataset, prediction_files):
    samples = [row for row in read_jsonl(dataset / "master.jsonl") if row["role"] == "test"]
    predictions, run = read_predictions(prediction_files, samples, dataset / "test_inputs.jsonl")
    pairs = defaultdict(dict)
    for sample in samples:
        key = sample["sample_id"]
        result = grade_sample(sample, predictions[key])
        result["stale"] = sample["variant_type"] == "counterfactual" and sample["answer_changed"] and answer_correct(
            sample["original_answer"], result["parsed_answer"], sample["answer_type"],
        )
        details = {name: sample[name] for name in ("sample_id", "pair_id", "chart_type", "question_type", "source_kind",
                                                    "answer_changed", "modification_type")}
        pairs[sample["pair_id"]][sample["variant_type"]] = {**details, **result}
    judged = [(pair["original"], pair["counterfactual"]) for pair in pairs.values()]
    groups = {}
    for field_name in ("chart_type", "question_type", "modification_type", "source_kind"):
        by_value = defaultdict(list)
        for before, after in judged:
            by_value[before[field_name]].append((before, after))
        groups[field_name] = {key: pair_metrics(values) for key, values in by_value.items()}
    return {"run": run, "metrics": pair_metrics(judged), "breakdown": groups,
            "pairs": [{"original": a, "counterfactual": b} for a, b in judged]}
