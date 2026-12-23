#!/usr/bin/env python3
"""Read-only ChartQA V4 result collector.

It reads the real queue state/manifest, dev evaluation predictions and full
A/B/C evaluation metrics, grades the predictions with the canonical reward
grader, and writes only experiments/v4/results.md and results.json.  It never
launches, retries, edits or otherwise touches a queue job and never uses GPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

SCRIPT_PATH = Path(__file__).resolve()
ROOT_DEFAULT = SCRIPT_PATH.parents[1]
if str(ROOT_DEFAULT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DEFAULT / "src"))

import yaml  # noqa: E402
from chartqa.rewards.reward_v2 import grade_row  # noqa: E402

SCHEMA = "chartqa-v4-results-1"
ROOT = ROOT_DEFAULT
BASELINE_DIRS = {
    "E0": "experiments/v3/transformers-de5e0dee9a8b",
    "E1": "experiments/v3/transformers-a12c53d80738",
}
BASELINE_ORDER = ("E0", "E1")
OFFICIAL_TAGS = ("A", "B", "C")
COMPONENT_KEYS = ("answer", "evidence", "calculation", "format")
FAILURE_KINDS = {"failed", "interrupted", "blocked", "ambiguous-eval"}
STATUS_ZH = {
    "done": "完成",
    "running": "运行中",
    "pending": "待运行",
    "not_started": "未启动",
    "failed": "失败",
    "interrupted": "中断",
    "blocked": "阻塞",
}


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path, default: Any = None) -> Any:
    path = Path(path)
    for attempt in range(2):
        try:
            with path.open(encoding="utf-8") as source:
                return json.load(source)
        except FileNotFoundError:
            return default
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            if attempt == 0:
                time.sleep(0.03)
                continue
            return default
    return default


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def read_events(path: Path) -> tuple[list[dict[str, Any]], int]:
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except (FileNotFoundError, OSError, UnicodeDecodeError):
        return [], 0
    events: list[dict[str, Any]] = []
    bad = 0
    for line in lines:
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            bad += 1
            continue
        if isinstance(value, dict):
            events.append(value)
        else:
            bad += 1
    return events, bad


def count_nonblank(path: Path) -> int | None:
    try:
        with Path(path).open(encoding="utf-8") as source:
            return sum(1 for line in source if line.strip())
    except (FileNotFoundError, OSError, UnicodeDecodeError):
        return None


def rel_ref(path: Path, root: Path | None = None) -> str:
    root = (root or ROOT).resolve()
    target = Path(path).resolve()
    try:
        return target.relative_to(root).as_posix()
    except ValueError:
        return str(target)


def from_ref(ref: str | os.PathLike[str], root: Path | None = None) -> Path:
    root = (root or ROOT).resolve()
    path = Path(ref)
    return path if path.is_absolute() else root / path


def _get(value: Any, *keys: str, default: Any = None) -> Any:
    current = value
    for key in keys:
        if not isinstance(current, Mapping) or key not in current:
            return default
        current = current[key]
    return current


def _ratio(correct: int, total: int) -> float | None:
    return correct / total if total else None


def _bool(value: Any) -> bool:
    return bool(value)


def atomic_write(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix="." + path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as output:
            output.write(data)
            output.flush()
            os.fsync(output.fileno())
        os.chmod(temporary, 0o644)
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _seconds_since(iso_time: Any) -> float | None:
    if not isinstance(iso_time, str) or not iso_time:
        return None
    try:
        started = datetime.fromisoformat(iso_time)
        now = datetime.now().astimezone()
        if started.tzinfo is None:
            started = started.astimezone()
        return max(0.0, (now - started).total_seconds())
    except (ValueError, TypeError):
        return None


# ------------------------------------------------------------------ data & CF


def cf_partition(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Validate genuine CF pairs; keep redraw rows completely separate."""
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    redraw: list[Mapping[str, Any]] = []
    unpaired: list[Mapping[str, Any]] = []
    for row in rows:
        variant = row.get("variant_type")
        if variant == "redraw":
            redraw.append(row)
            continue
        pair_id = row.get("pair_id")
        if variant not in {"original", "counterfactual"}:
            unpaired.append(row)
            continue
        if not isinstance(pair_id, str) or not pair_id:
            unpaired.append(row)
            continue
        grouped[pair_id].append(row)

    valid: list[tuple[Mapping[str, Any], Mapping[str, Any]]] = []
    invalid: list[dict[str, Any]] = []
    for pair_id, items in sorted(grouped.items()):
        variants = [item.get("variant_type") for item in items]
        if len(items) != 2 or set(variants) != {"original", "counterfactual"}:
            invalid.append({"pair_id": pair_id, "reasons": ["not_exactly_one_original_and_one_counterfactual"],
                            "sample_ids": [item.get("sample_id") for item in items]})
            continue
        by_variant = {item["variant_type"]: item for item in items}
        original, counterfactual = by_variant["original"], by_variant["counterfactual"]
        reasons: list[str] = []

        def check(condition: object, reason: str) -> None:
            if not condition:
                reasons.append(reason)

        check(original.get("question") == counterfactual.get("question"), "question_differs")
        check(original.get("original_data") == counterfactual.get("original_data"), "original_data_differs")
        check(counterfactual.get("original_answer") == original.get("answer"), "original_answer_differs")
        check(original.get("answer") == original.get("original_answer"), "original_answer_is_not_original")
        modified = counterfactual.get("modified_data")
        check(isinstance(modified, Mapping) and bool(modified), "modified_data_missing")
        if isinstance(modified, Mapping) and modified:
            check(modified != counterfactual.get("original_data"), "modified_data_unchanged")
        check(isinstance(counterfactual.get("modified_elements"), list) and bool(counterfactual.get("modified_elements")),
              "modified_elements_missing")
        check(isinstance(counterfactual.get("modification_type"), str) and bool(counterfactual.get("modification_type")),
              "modification_type_missing")
        check(_bool(counterfactual.get("answer_changed")) ==
              (counterfactual.get("answer") != counterfactual.get("original_answer")), "answer_changed_inconsistent")
        if reasons:
            invalid.append({"pair_id": pair_id, "reasons": reasons,
                            "sample_ids": [original.get("sample_id"), counterfactual.get("sample_id")]})
        else:
            valid.append((original, counterfactual))
    return {
        "valid": valid,
        "invalid": invalid,
        "redraw": redraw,
        "unpaired": unpaired,
        "changed_pairs": sum(1 for _, counterfactual in valid if _bool(counterfactual.get("answer_changed"))),
        "modification_types": dict(sorted(Counter(counterfactual.get("modification_type") for _, counterfactual in valid).items())),
    }


def load_dev_context(root: Path, out_root: Path) -> dict[str, Any]:
    shared_path = out_root / "shared" / "dev.jsonl"
    gold_path = root / "data" / "chartqa-cf-v2" / "data" / "dev_master.jsonl"
    rows = read_jsonl(shared_path)
    gold_rows = read_jsonl(gold_path)
    gold_by = {row.get("sample_id"): row for row in gold_rows}
    expected_ids = [row.get("sample_id") for row in rows]
    errors: list[str] = []
    if len(rows) != 128:
        errors.append(f"shared dev rows {len(rows)} != 128")
    if len(set(expected_ids)) != len(expected_ids):
        errors.append("shared dev has duplicate sample_id")
    if any(not isinstance(value, str) or value not in gold_by for value in expected_ids):
        errors.append("shared dev has sample_id absent from dev_master")
    if errors:
        raise ValueError("; ".join(errors))
    arithmetic_ids = [row.get("sample_id") for row in rows
                      if isinstance(row.get("expression"), str) and row.get("expression").strip()]
    gold_arithmetic_ids = [value for value in expected_ids if gold_by[value].get("calculation") is not None]
    if len(arithmetic_ids) != 64:
        errors.append(f"arithmetic subset rows {len(arithmetic_ids)} != 64")
    if set(arithmetic_ids) != set(gold_arithmetic_ids):
        errors.append("shared expression availability differs from dev_master calculation")
    selected_gold = [gold_by[value] for value in expected_ids]
    cf = cf_partition(selected_gold)
    return {
        "rows": rows,
        "expected_ids": expected_ids,
        "gold_rows": gold_rows,
        "gold_by": gold_by,
        "arithmetic_ids": arithmetic_ids,
        "arithmetic_expected": 64,
        "cf": cf,
        "redraw_ids": [row.get("sample_id") for row in cf["redraw"]],
        "shared_path": shared_path,
        "shared_sha256": sha256_file(shared_path),
        "gold_path": gold_path,
        "gold_sha256": sha256_file(gold_path),
        "errors": errors,
    }


# --------------------------------------------------------------------- grading


def summary_for(ids: Sequence[str], graded: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    rows = [graded[sample_id] for sample_id in ids if sample_id in graded]
    result: dict[str, Any] = {"n": len(rows)}
    for key in ("answer", "evidence", "format"):
        correct = sum(1 for grade in rows if bool(grade.get(key)))
        result[key] = {"correct": correct, "total": len(rows), "accuracy": _ratio(correct, len(rows))}
    calculations = [grade.get("calculation") for grade in rows if grade.get("calculation") is not None]
    correct = sum(1 for value in calculations if bool(value))
    result["calculation"] = {"correct": correct, "total": len(calculations),
                            "accuracy": _ratio(correct, len(calculations))}
    return result


def cf_summary(cf: Mapping[str, Any], graded: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    complete: list[tuple[Mapping[str, Any], Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]]] = []
    missing: list[str] = []
    for original, counterfactual in cf["valid"]:
        original_grade = graded.get(original.get("sample_id"))
        cf_grade = graded.get(counterfactual.get("sample_id"))
        if original_grade is None or cf_grade is None:
            missing.append(original.get("pair_id"))
        else:
            complete.append((original, counterfactual, original_grade, cf_grade))

    def pair_count(key: str) -> int:
        return sum(1 for _, _, left, right in complete if bool(left.get(key)) and bool(right.get(key)))

    calc_complete = [(left, right) for _, _, left, right in complete
                     if left.get("calculation") is not None and right.get("calculation") is not None]
    answer_correct = pair_count("answer")
    return {
        "valid_pairs": len(cf["valid"]),
        "graded_complete_pairs": len(complete),
        "missing_grade_pairs": len(missing),
        "pair_coverage": _ratio(len(complete), len(cf["valid"])),
        "changed_pairs": cf["changed_pairs"],
        "answer_pair_correct": answer_correct,
        "pair_accuracy": _ratio(answer_correct, len(complete)),
        "answer_pair_accuracy": _ratio(answer_correct, len(complete)),
        "original_answer_accuracy": _ratio(sum(1 for _, _, left, _ in complete if bool(left.get("answer"))), len(complete)),
        "counterfactual_answer_accuracy": _ratio(sum(1 for _, _, _, right in complete if bool(right.get("answer"))), len(complete)),
        "evidence_pair_accuracy": _ratio(pair_count("evidence"), len(complete)),
        "format_pair_accuracy": _ratio(pair_count("format"), len(complete)),
        "calculation_pairs": len(calc_complete),
        "calculation_pair_accuracy": _ratio(sum(1 for left, right in calc_complete
                                                  if bool(left.get("calculation")) and bool(right.get("calculation"))), len(calc_complete)),
        "invalid_pairs": len(cf["invalid"]),
        "unpaired_rows": len(cf["unpaired"]),
        "redraw_rows": len(cf["redraw"]),
    }


def compare_raw(raw_path: Path | None, graded: Mapping[str, Mapping[str, Any]]) -> dict[str, Any] | None:
    if raw_path is None or not Path(raw_path).is_file():
        return None
    try:
        rows = read_jsonl(raw_path)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        return {"compared": 0, "mismatches": 0, "error": f"{type(error).__name__}: {error}"}
    raw_by = {row.get("sample_id"): row for row in rows if isinstance(row, dict)}
    compared = 0
    mismatch_ids: list[str] = []
    for sample_id, current in graded.items():
        old = _get(raw_by.get(sample_id), "grade")
        if not isinstance(old, Mapping):
            continue
        compared += 1
        if any(old.get(key) != current.get(key) for key in (*COMPONENT_KEYS, "no_arithmetic")):
            mismatch_ids.append(sample_id)
    return {"compared": compared, "mismatches": len(mismatch_ids), "mismatch_ids": mismatch_ids[:20]}


def empty_dev_record(group: str, stage: str, state: str, arithmetic_expected: int,
                     redraw_rows: int) -> dict[str, Any]:
    return {
        "group": group,
        "stage": stage,
        "state": state,
        "available": False,
        "comparison_ready": False,
        "prediction_rows": 0,
        "graded_rows": 0,
        "expected_rows": 128,
        "graded_coverage": 0.0,
        "arithmetic_graded_rows": 0,
        "arithmetic_expected_rows": arithmetic_expected,
        "arithmetic_coverage": 0.0,
        "predictions": None,
        "predictions_sha256": None,
        "dev128": None,
        "arithmetic64": None,
        "cf_pairs": None,
        "redraw": {"rows": redraw_rows, "graded_rows": 0, "metrics": None},
        "errors": [],
    }


def grade_predictions(group: str, stage: str, pred_path: Path, raw_path: Path | None, state: str,
                      context: Mapping[str, Any], root: Path) -> dict[str, Any]:
    expected_ids: list[str] = list(context["expected_ids"])
    arithmetic_ids: list[str] = list(context["arithmetic_ids"])
    gold_by: Mapping[str, Mapping[str, Any]] = context["gold_by"]
    cf: Mapping[str, Any] = context["cf"]
    redraw_ids: list[str] = list(context["redraw_ids"])
    record = empty_dev_record(group, stage, state, len(arithmetic_ids), len(redraw_ids))
    record["predictions"] = rel_ref(pred_path, root)
    if not pred_path.is_file():
        record["errors"].append("predictions_missing")
        return record
    record["predictions_sha256"] = sha256_file(pred_path)
    try:
        predictions = read_jsonl(pred_path)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        record["errors"].append(f"predictions_invalid: {type(error).__name__}: {error}")
        return record
    record["prediction_rows"] = len(predictions)
    by_id: dict[str, Mapping[str, Any]] = {}
    duplicates: list[str] = []
    invalid_ids: list[str] = []
    for prediction in predictions:
        if not isinstance(prediction, Mapping):
            invalid_ids.append("<non-object>")
            continue
        sample_id = prediction.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id:
            invalid_ids.append(str(sample_id))
            continue
        if sample_id in by_id:
            duplicates.append(sample_id)
            continue
        by_id[sample_id] = prediction
    expected_set = set(expected_ids)
    extra_ids = sorted(sample_id for sample_id in by_id if sample_id not in expected_set)
    missing_ids = [sample_id for sample_id in expected_ids if sample_id not in by_id]
    record["missing_ids"] = missing_ids
    record["extra_ids"] = extra_ids
    record["duplicate_ids"] = sorted(set(duplicates))
    record["invalid_prediction_ids"] = invalid_ids
    graded: dict[str, dict[str, Any]] = {}
    grading_errors: list[dict[str, Any]] = []
    for sample_id in expected_ids:
        prediction = by_id.get(sample_id)
        if prediction is None:
            continue
        try:
            graded[sample_id] = grade_row(gold_by[sample_id], prediction.get("completion"))
        except Exception as error:  # report bad rows instead of aborting
            grading_errors.append({"sample_id": sample_id, "error": f"{type(error).__name__}: {error}"})
    record["grading_errors"] = grading_errors
    record["graded_rows"] = len(graded)
    record["available"] = bool(graded)
    record["graded_coverage"] = _ratio(len(graded), len(expected_ids))
    arithmetic_graded = sum(1 for sample_id in arithmetic_ids if sample_id in graded)
    record["arithmetic_graded_rows"] = arithmetic_graded
    record["arithmetic_coverage"] = _ratio(arithmetic_graded, len(arithmetic_ids))
    record["comparison_ready"] = bool(
        len(graded) == len(expected_ids) and not missing_ids and not extra_ids and not duplicates
        and not grading_errors and not invalid_ids
    )
    record["dev128"] = summary_for(expected_ids, graded)
    record["arithmetic64"] = summary_for(arithmetic_ids, graded)
    record["cf_pairs"] = cf_summary(cf, graded)
    record["redraw"] = {
        "rows": len(redraw_ids),
        "graded_rows": sum(1 for sample_id in redraw_ids if sample_id in graded),
        "metrics": summary_for(redraw_ids, graded),
    }
    record["raw_grade_comparison"] = compare_raw(raw_path, graded)
    record["errors"].extend(f"{error['sample_id']}: {error['error']}" for error in grading_errors)
    if len(graded) != len(expected_ids):
        record["errors"].append(f"graded_rows {len(graded)} != expected {len(expected_ids)}")
    if duplicates:
        record["errors"].append(f"duplicate prediction ids: {len(set(duplicates))}")
    if extra_ids:
        record["errors"].append(f"extra prediction ids: {len(extra_ids)}")
    if not record["comparison_ready"] and not record["errors"]:
        record["errors"].append("prediction coverage is not complete")
    return record


# ----------------------------------------------------------- paths & official


def rescore_dir(out_dir: Path, root: Path) -> Path | None:
    """Verified rescore replay directory for an eval failure resolved by scripts/v4_rescore.py import."""
    imported = read_json(out_dir / "import.json")
    if not isinstance(imported, Mapping) or imported.get("resolved_by") != "rescore-import":
        return None
    replay = imported.get("replay")
    if not isinstance(replay, str) or not replay:
        return None
    replay_dir = from_ref(replay, root)
    for key, path in (("metrics_sha256", replay_dir / "metrics.json"),
                      ("predictions_sha256", replay_dir / "predictions.jsonl")):
        expected = imported.get(key)
        if not isinstance(expected, str) or not path.is_file() or sha256_file(path) != expected:
            return None
    if not (replay_dir / "raw.jsonl").is_file():
        return None
    return replay_dir


def eval_paths(out_dir: Path, root: Path) -> dict[str, Path | None]:
    source_value = _get(read_json(out_dir / "source.json"), "source")
    if not isinstance(source_value, str) or not source_value:
        source_value = _get(read_json(out_dir / "result.json"), "detail", "source")
    source_dir = from_ref(source_value, root) if isinstance(source_value, str) and source_value else None
    rescore = rescore_dir(out_dir, root)
    if rescore is not None:
        source_dir = rescore
    pred_candidates = [out_dir / "predictions.jsonl"]
    raw_candidates = [out_dir / "raw.jsonl"]
    if source_dir is not None:
        pred_candidates.insert(0, source_dir / "predictions.jsonl")
        raw_candidates.insert(0, source_dir / "raw.jsonl")
    predictions = next((path for path in pred_candidates if path.is_file()), None)
    raw = next((path for path in raw_candidates if path.is_file()), None)
    metrics_candidates = [out_dir / "metrics.json"]
    if source_dir is not None:
        metrics_candidates.append(source_dir / "metrics.json")
    metrics = next((path for path in metrics_candidates if path.is_file()), None)
    config_candidates = [out_dir / "config.json"]
    if source_dir is not None:
        config_candidates.insert(0, source_dir / "config.json")
    config = next((path for path in config_candidates if path.is_file()), None)
    return {"source_dir": source_dir, "predictions": predictions, "raw": raw, "metrics": metrics, "config": config,
            "rescore_dir": rescore}


def official_summary(split: str, metrics: Any) -> dict[str, Any] | None:
    if not isinstance(metrics, Mapping):
        return None
    result: dict[str, Any] = {}
    if split in {"A", "C"}:
        for view in ("raw", "calculator"):
            data = metrics.get(view)
            if not isinstance(data, Mapping):
                continue
            strata = data.get("strata") if isinstance(data.get("strata"), Mapping) else {}
            result[view] = {
                "accuracy": _get(data, "overall", "accuracy"),
                "correct": _get(data, "overall", "correct"),
                "total": _get(data, "overall", "total"),
                "schema_accuracy": _get(data, "schema_compliance", "accuracy"),
                "strata": {str(name): _get(values, "accuracy") for name, values in strata.items()},
            }
        delta = _get(metrics, "paired", "official_score", "delta")
        if delta is not None:
            result["paired_delta_raw_to_calculator"] = delta
    elif split == "B":
        for view in ("raw", "calculator"):
            data = metrics.get(view)
            if isinstance(data, Mapping):
                result[view] = {"answer_accuracy": data.get("answer_accuracy"),
                                "pair_accuracy": data.get("pair_accuracy")}
        delta = _get(metrics, "paired", "overall", "pair_accuracy", "delta")
        if delta is not None:
            result["paired_delta_raw_to_calculator"] = delta
    else:
        return None
    return result if any(key in result for key in ("raw", "calculator")) else None


def canonical_input_ref(root: Path, value: Any) -> Path | None:
    if not isinstance(value, str) or not value:
        return None
    return from_ref(value, root).resolve()


def discover_baseline_official(root: Path, baseline_adapter: str | None, benchmarks: Mapping[str, Any]) -> dict[str, Any]:
    tags: dict[str, Any] = {}
    adapter_path = canonical_input_ref(root, baseline_adapter)
    for split in OFFICIAL_TAGS:
        tag_result: dict[str, Any] = {"state": "missing"}
        target_inputs = canonical_input_ref(root, _get(benchmarks, "splits", split, "inputs"))
        candidates: list[Path] = []
        if adapter_path is not None and target_inputs is not None and (root / "experiments/v3").is_dir():
            for candidate in sorted((root / "experiments/v3").iterdir()):
                if not candidate.is_dir() or not (candidate / "metrics.json").is_file():
                    continue
                config = read_json(candidate / "config.json")
                result = read_json(candidate / "result.json")
                if not isinstance(config, Mapping) or not isinstance(result, Mapping):
                    continue
                experiment = config.get("experiment") if isinstance(config.get("experiment"), Mapping) else {}
                if experiment.get("split") != split or experiment.get("limit") is not None:
                    continue
                if result.get("exit_code") != 0:
                    continue
                candidate_adapter = canonical_input_ref(root, experiment.get("adapter"))
                if candidate_adapter != adapter_path:
                    continue
                candidate_inputs = _get(config, "dataset", "splits", split, "inputs")
                if canonical_input_ref(root, candidate_inputs) != target_inputs:
                    continue
                candidates.append(candidate)
        candidates.sort(key=lambda path: path.stat().st_mtime, reverse=True)
        if candidates:
            chosen = candidates[0]
            summary = official_summary(split, read_json(chosen / "metrics.json"))
            tag_result = {
                "state": "existing",
                "run_dir": rel_ref(chosen, root),
                "metrics_path": rel_ref(chosen / "metrics.json", root),
                "matched_candidates": len(candidates),
                "summary": summary,
            }
            if summary is None:
                tag_result["error"] = "metrics_invalid"
        tags[split] = tag_result
    return {
        "complete": all(tags[split].get("summary") is not None for split in OFFICIAL_TAGS),
        "tags": tags,
        "provenance": "auto_matched_existing_v3_same_adapter_and_official_inputs",
    }


def v4_official(group: str, job_by_id: Mapping[str, Mapping[str, Any]], root: Path) -> dict[str, Any]:
    tags: dict[str, Any] = {}
    for tag in OFFICIAL_TAGS:
        job = job_by_id.get(f"{group}.full.eval.{tag}")
        if job is None:
            tags[tag] = {"state": "missing", "error": "job_not_in_plan"}
            continue
        out_dir = from_ref(job["out"], root)
        paths = eval_paths(out_dir, root)
        entry: dict[str, Any] = {"state": job.get("state"), "out": job["out"]}
        if paths["source_dir"] is not None:
            entry["source_dir"] = rel_ref(paths["source_dir"], root)
        if paths["metrics"] is not None:
            entry["metrics_path"] = rel_ref(paths["metrics"], root)
        if paths.get("rescore_dir") is not None:
            entry["rescore_dir"] = rel_ref(paths["rescore_dir"], root)
            entry["provenance"] = "rescore-import"
        if job.get("state") == "done":
            summary = official_summary(tag, read_json(paths["metrics"])) if paths["metrics"] is not None else None
            if summary is not None:
                entry["summary"] = summary
            else:
                entry["error"] = "metrics_missing_or_invalid"
        tags[tag] = entry
    return {
        "complete": all(_get(tags[tag], "summary") is not None and tags[tag].get("state") == "done"
                        for tag in OFFICIAL_TAGS),
        "tags": tags,
        "provenance": "queue_full_stage_eval",
    }


# ------------------------------------------------------------------------ queue


def expected_jobs(config: Mapping[str, Any], out_root: Path) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for group in config["groups"]:
        for stage, spec in config["stages"].items():
            out_dir = out_root / group / stage
            jobs.append({
                "id": f"{group}.{stage}", "kind": "train", "group": group, "stage": stage, "tag": "",
                "out_dir": out_dir, "steps": int(spec.get("steps", 0)), "data": spec.get("data"),
            })
            for tag in spec.get("evals", []):
                jobs.append({
                    "id": f"{group}.{stage}.eval.{tag}", "kind": "eval", "group": group, "stage": stage,
                    "tag": tag, "out_dir": out_dir / "eval" / tag, "steps": None, "data": None,
                })
    return jobs


def _compatible_get(state_entry: Mapping[str, Any], status: Mapping[str, Any], result: Mapping[str, Any],
                    attempt: int | None, key: str) -> Any:
    if state_entry.get(key) is not None:
        return state_entry.get(key)
    for document in (status, result):
        if not isinstance(document, Mapping):
            continue
        if attempt is not None and document.get("attempt") is not None and document.get("attempt") != attempt:
            continue
        if document.get(key) is not None:
            return document.get(key)
    return None


def _latest_attempt_dir(out_dir: Path) -> int | None:
    values: list[int] = []
    if out_dir.is_dir():
        for path in out_dir.glob("run*"):
            if not path.is_dir():
                continue
            if path.name == "run":
                values.append(1)
            elif path.name.startswith("run.r") and path.name[5:].isdigit():
                values.append(int(path.name[5:]))
    return max(values) if values else None


def _metrics_progress(path: Path) -> tuple[int, dict[str, Any]]:
    count = 0
    last: dict[str, Any] = {}
    try:
        with Path(path).open(encoding="utf-8") as source:
            for line in source:
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError:
                    break
                if isinstance(value, dict):
                    count += 1
                    last = value
    except (FileNotFoundError, OSError, UnicodeDecodeError):
        pass
    return count, last


def planned_for(job: Mapping[str, Any], config: Mapping[str, Any], train_rows: int | None,
                smoke_rows: int | None, accumulation: int) -> int | None:
    if job["kind"] != "train":
        return None
    steps = int(job["steps"])
    if steps > 0:
        return steps
    rows = train_rows if job.get("data") == "train" else smoke_rows
    if rows is None:
        return None
    return math.ceil(rows / accumulation)


def summarize_job(job: Mapping[str, Any], state_jobs: Mapping[str, Any], state_present: bool,
                  root: Path, target_updates: int | None) -> dict[str, Any]:
    out_dir: Path = job["out_dir"]
    state_entry = state_jobs.get(job["id"]) if isinstance(state_jobs.get(job["id"]), Mapping) else {}
    status = read_json(out_dir / "status.json")
    result = read_json(out_dir / "result.json")
    status = status if isinstance(status, Mapping) else {}
    result = result if isinstance(result, Mapping) else {}
    state_value = state_entry.get("state") or result.get("state") or status.get("state")
    if not state_value:
        state_value = "pending" if state_present else "not_started"
    attempt_candidates = [state_entry.get("attempt"), status.get("attempt"), result.get("attempt")]
    attempt = next((value for value in attempt_candidates if isinstance(value, int)), None)

    def get_value(key: str) -> Any:
        return _compatible_get(state_entry, status, result, attempt, key)

    gpu = get_value("gpu")
    seconds = get_value("seconds")
    peak_mib = get_value("peak_mib")
    exit_code = get_value("exit")
    problems_raw = get_value("problems")
    problems = [str(value) for value in problems_raw] if isinstance(problems_raw, list) else []
    latest_attempt = _latest_attempt_dir(out_dir)
    run_attempt = max([value for value in (attempt, latest_attempt) if isinstance(value, int)], default=None)
    run_dir = out_dir / ("run" if run_attempt == 1 else f"run.r{run_attempt}") if run_attempt else None
    live_seconds = None
    if state_value == "running":
        live_seconds = _seconds_since(status.get("started") or state_entry.get("started"))

    updates: dict[str, Any] | None = None
    worker: dict[str, Any] = {}
    if job["kind"] == "train":
        manifest = read_json(run_dir / "manifest.json") if run_dir is not None else None
        summary = read_json(run_dir / "summary.json") if run_dir is not None else None
        manifest = manifest if isinstance(manifest, Mapping) else {}
        summary = summary if isinstance(summary, Mapping) else {}
        metric_count, last_metric = _metrics_progress(run_dir / "metrics.jsonl") if run_dir is not None else (0, {})
        planned = manifest.get("planned_updates") if isinstance(manifest.get("planned_updates"), int) else target_updates
        completed_raw = summary.get("completed_updates")
        completed = completed_raw if isinstance(completed_raw, int) else metric_count
        if completed == 0 and isinstance(result.get("metrics_rows"), int):
            completed = int(result["metrics_rows"])
        coverage_value = summary.get("coverage")
        if coverage_value is None:
            coverage_value = last_metric.get("coverage")
        unique_value = summary.get("unique_samples_seen")
        if unique_value is None:
            unique_value = last_metric.get("unique_samples_seen")
        updates = {
            "planned": planned,
            "completed": completed,
            "last_step": last_metric.get("step"),
            "coverage": coverage_value,
            "unique_samples_seen": unique_value,
            "dataset_rows": manifest.get("rows", summary.get("dataset_rows")),
        }
        worker_training_seconds = summary.get("elapsed_seconds")
        if worker_training_seconds is None:
            worker_training_seconds = last_metric.get("elapsed_seconds")
        reserved = summary.get("peak_reserved_bytes")
        if reserved is None:
            reserved = last_metric.get("peak_reserved_bytes")
        allocated = summary.get("peak_allocated_bytes")
        if allocated is None:
            allocated = last_metric.get("peak_allocated_bytes")
        worker = {
            "training_seconds": worker_training_seconds,
            "total_seconds": summary.get("total_seconds"),
            "peak_reserved_mib": round(reserved / 2**20, 1) if isinstance(reserved, (int, float)) else None,
            "peak_allocated_mib": round(allocated / 2**20, 1) if isinstance(allocated, (int, float)) else None,
            "expression_context_used": summary.get("expression_context_used", last_metric.get("expression_context_used")),
        }

    paths: dict[str, Any] = {"out": rel_ref(out_dir, root)}
    for key, path in (("result", out_dir / "result.json"), ("run_log", out_dir / "run.log"),
                      ("run_dir", run_dir)):
        if path is not None and path.exists():
            paths[key] = rel_ref(path, root)
    if job["kind"] == "eval":
        resolved = eval_paths(out_dir, root)
        for key in ("source_dir", "predictions", "raw", "metrics", "config"):
            if resolved.get(key) is not None:
                paths[key] = rel_ref(resolved[key], root)

    return {
        "id": job["id"],
        "kind": job["kind"],
        "group": job["group"],
        "stage": job["stage"],
        "tag": job["tag"],
        "out": rel_ref(out_dir, root),
        "state": state_value,
        "attempt": attempt,
        "gpu": gpu,
        "exit": exit_code,
        "seconds": seconds,
        "peak_mib": peak_mib,
        "live_seconds": live_seconds,
        "problems": problems,
        "paths": paths,
        "updates": updates,
        "worker": worker,
    }


def queue_alive(queue_meta: Mapping[str, Any]) -> bool | None:
    pid = queue_meta.get("pid")
    if not isinstance(pid, int):
        return None
    try:
        command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
    except OSError:
        return False
    return "v4_queue.py" in command


# ---------------------------------------------------------------------- report


def fmt_fraction(correct: Any, total: Any) -> str:
    if not isinstance(correct, (int, float)) or not isinstance(total, (int, float)) or not total:
        return "—"
    value = float(correct) / float(total)
    whole_correct = int(correct) if float(correct).is_integer() else f"{float(correct):.1f}"
    whole_total = int(total) if float(total).is_integer() else f"{float(total):.1f}"
    return f"{100 * value:.2f}% ({whole_correct}/{whole_total})"


def fmt_metric(metric: Any) -> str:
    if not isinstance(metric, Mapping):
        return "—"
    return fmt_fraction(metric.get("correct"), metric.get("total"))


def fmt_pct(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "—"
    return f"{100 * float(value):.2f}%"


def fmt_seconds(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "—"
    return f"{float(value):.1f}"


def short_gpu(value: Any) -> str:
    if not isinstance(value, str) or not value:
        return "—"
    if value.startswith("GPU-"):
        return value[:12]
    return value


def md_link(target: Path, label: str, base: Path) -> str:
    try:
        relative = os.path.relpath(str(target.resolve()), str(base.resolve())).replace(os.sep, "/")
    except OSError:
        relative = str(target)
    return f"[{label}]({relative})"


def _path_ref(value: Any) -> Path | None:
    if not isinstance(value, str) or not value:
        return None
    return from_ref(value, ROOT)


def _official_values(entry: Any) -> tuple[str, str, str, str]:
    if not isinstance(entry, Mapping) or not entry.get("complete"):
        return ("—", "—", "—", "—")
    tags = entry.get("tags") if isinstance(entry.get("tags"), Mapping) else {}

    def pct(split: str, view: str, key: str = "accuracy") -> str:
        return fmt_pct(_get(tags.get(split), "summary", view, key))

    a_raw = pct("A", "raw")
    a_calc = pct("A", "calculator")
    b_raw_answer = pct("B", "raw", "answer_accuracy")
    b_raw_pair = pct("B", "raw", "pair_accuracy")
    b_calc_answer = pct("B", "calculator", "answer_accuracy")
    b_calc_pair = pct("B", "calculator", "pair_accuracy")
    c_raw = pct("C", "raw")
    c_calc = pct("C", "calculator")
    return (f"{a_raw} / {a_calc}", f"{b_raw_answer} / {b_raw_pair}",
            f"{b_calc_answer} / {b_calc_pair}", f"{c_raw} / {c_calc}")


def render_markdown(payload: Mapping[str, Any], root: Path, out_root: Path) -> str:
    lines: list[str] = []
    lines.append("# ChartQA V4 实验结果（自动汇总）")
    lines.append("")
    lines.append(f"- 生成时间：{payload['generated_at']}；只读汇总，不使用 GPU。")
    queue = payload["queue"]
    qmeta = queue.get("queue") if isinstance(queue.get("queue"), Mapping) else {}
    if queue.get("state_present"):
        alive = qmeta.get("alive")
        alive_text = "运行中" if alive is True else ("已结束/不在线" if alive is False else "状态未知")
        lines.append(f"- 队列快照：`state.json` 更新于 {qmeta.get('updated', '—')}，PID {qmeta.get('pid', '—')}（{alive_text}）；"
                     f"`manifest.jsonl` 事件 {queue.get('manifest_events', 0)} 条。")
    else:
        lines.append("- 队列快照：`experiments/v4/state.json` 尚无真实记录（队列未启动）。")
    counts = queue.get("counts", {})
    counts_text = "，".join(f"{STATUS_ZH.get(name, name)} {counts.get(name, 0)}"
                           for name in ("done", "running", "pending", "not_started", "failed", "interrupted", "blocked")
                           if counts.get(name, 0)) or "无"
    lines.append(f"- 队列作业：{queue.get('expected_jobs', 0)} 个（{counts_text}）；"
                 f"更新进度 {queue.get('updates', {}).get('completed', 0)}/{queue.get('updates', {}).get('planned', 0)}。")
    audit = payload["data_audit"]
    cf_audit = audit["cf_pairs"]
    lines.append(f"- 固定题集：`shared/dev.jsonl` {audit['shared_dev']['rows']} 题（SHA-256 `{audit['shared_dev']['sha256']}`），"
                 f"其中算术 {audit['arithmetic_rows']} 题；真 CF 有效 {cf_audit['valid_pairs']} 对、无效 {cf_audit['invalid_pairs']} 对、"
                 f"Redraw {cf_audit['redraw_rows']} 行（Redraw 单独统计，不混入 CF）；CF 中改答 {cf_audit['changed_pairs']} 对。")
    lines.append("- 口径：直接回答为原始 `predictions.jsonl` 经 `reward_v2.grade_row` 重算；证据/算式/格式为对应布尔；"
                 "官方指标中的 `raw` 是原始输出，`T1` 是 calculator 后处理。CF 对仅在核实 pair_id、干预类型及干预后表后，"
                 "要求 original 与 counterfactual 两侧答案都正确。")
    lines.append("")

    lines.append("## Dev 128 题（全题）")
    lines.append("")
    lines.append("| 组 | 阶段 | 状态 | 已评/128 | 直接回答 | 证据 | 格式 | 真CF配对 | Redraw |")
    lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for record in payload["dev_metrics"]:
        state_text = STATUS_ZH.get(record.get("state"), str(record.get("state")))
        summary = record.get("dev128") or {}
        pair = record.get("cf_pairs") or {}
        if pair.get("graded_complete_pairs"):
            pair_text = fmt_fraction(pair.get("answer_pair_correct"), pair.get("graded_complete_pairs"))
        else:
            pair_text = "—"
        redraw = record.get("redraw") or {}
        if redraw.get("rows", 0) == 0:
            redraw_text = "0 题"
        else:
            redraw_text = f"{redraw['rows']} 题；直接回答 " + (
                fmt_metric(_get(redraw, "metrics", "answer")) if redraw.get("metrics") else "—")
        lines.append(f"| {record['group']} | {record['stage'] if record['stage'] != 'baseline' else 'dev基准'} | {state_text} | "
                     f"{record.get('graded_rows', 0)}/128 | {fmt_metric(summary.get('answer'))} | {fmt_metric(summary.get('evidence'))} | "
                     f"{fmt_metric(summary.get('format'))} | {pair_text} | {redraw_text} |")
    lines.append("")

    lines.append("## 算术 64 子集")
    lines.append("")
    lines.append("| 组 | 阶段 | 已评/64 | 直接回答 | 证据 | 算式 | 格式 |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for record in payload["dev_metrics"]:
        summary = record.get("arithmetic64") or {}
        lines.append(f"| {record['group']} | {record['stage'] if record['stage'] != 'baseline' else 'dev基准'} | "
                     f"{record.get('arithmetic_graded_rows', 0)}/64 | {fmt_metric(summary.get('answer'))} | "
                     f"{fmt_metric(summary.get('evidence'))} | {fmt_metric(summary.get('calculation'))} | "
                     f"{fmt_metric(summary.get('format'))} |")
    lines.append("")

    lines.append("## 完整 ABC 官方指标")
    lines.append("")
    lines.append("| 组 | 阶段/来源 | A raw / T1 | B raw 答/对 | B T1 答/对 | C raw / T1 | ABC 目录 |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | --- |")
    groups = [*BASELINE_ORDER, *[group for group in queue.get("groups", []) if group not in BASELINE_ORDER]]
    for group in groups:
        entry = payload["official_abc"].get(group, {})
        values = _official_values(entry)
        stage_text = "既有官方" if group in BASELINE_ORDER else "full"
        tags = entry.get("tags") if isinstance(entry, Mapping) and isinstance(entry.get("tags"), Mapping) else {}
        links: list[str] = []
        for tag in OFFICIAL_TAGS:
            tag_entry = tags.get(tag) if isinstance(tags.get(tag), Mapping) else {}
            ref = tag_entry.get("out") or tag_entry.get("run_dir") or tag_entry.get("source_dir")
            target = _path_ref(ref)
            if target is not None and target.exists():
                links.append(md_link(target, tag, out_root))
        dir_text = " · ".join(links) if links else "—"
        lines.append(f"| {group} | {stage_text} | {values[0]} | {values[1]} | {values[2]} | {values[3]} | {dir_text} |")
    lines.append("")
    lines.append("E0/E1 为自动匹配同 adapter、同官方 inputs 的既有 v3 评测；E2–E7 仅在队列 full 的 A/B/C 全为 done 时计入本表。")
    lines.append("")

    lines.append("## GPU 开销、更新进度与路径")
    lines.append("")
    gpu_cost = queue.get("gpu", {})
    lines.append(f"- 已记录队列 GPU 时间 {fmt_seconds(gpu_cost.get('recorded_seconds'))} s"
                 f"（{float(gpu_cost.get('gpu_hours') or 0):.3f} GPU·h；训练 {fmt_seconds(_get(gpu_cost, 'by_kind_seconds', 'train'))} s，"
                 f"评测 {fmt_seconds(_get(gpu_cost, 'by_kind_seconds', 'eval'))} s），已结算峰值显存 "
                 f"{gpu_cost.get('max_peak_mib', '—')} MiB；运行中已观察 {fmt_seconds(gpu_cost.get('running_observed_seconds'))} s。")
    baseline_cost_bits: list[str] = []
    for record in payload["dev_metrics"]:
        if record["group"] in BASELINE_ORDER and record["stage"] == "baseline":
            cost = record.get("cost") or {}
            pred_path = _path_ref(record.get("predictions"))
            pred_text = md_link(pred_path, "predictions", out_root) if pred_path is not None and pred_path.exists() else "predictions（缺失）"
            baseline_cost_bits.append(f"{record['group']} {pred_text}（{fmt_seconds(cost.get('seconds'))} s / {cost.get('peak_mib', '—')} MiB）")
    if baseline_cost_bits:
        lines.append("- E0/E1 dev 基准：" + "；".join(baseline_cost_bits) + "（既有评测读数，不计入队列累计）。")
    lines.append("")
    lines.append("| 组 | 阶段 | 状态 | GPU | 更新 | 队列秒 | 峰值MiB | 训练路径 | Dev 预测来源 |")
    lines.append("| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |")
    jobs_by_id = {job["id"]: job for job in queue.get("jobs", [])}
    records_by_stage = {(record["group"], record["stage"]): record for record in payload["dev_metrics"]}
    for group in queue.get("groups", []):
        for stage in queue.get("stages", []):
            job = jobs_by_id.get(f"{group}.{stage}")
            if job is None:
                continue
            state_text = STATUS_ZH.get(job.get("state"), str(job.get("state")))
            updates = job.get("updates") or {}
            update_text = f"{updates.get('completed', 0)}/{updates.get('planned', '—')}" if updates else "—"
            seconds_text = fmt_seconds(job.get("seconds"))
            if job.get("seconds") is None and job.get("live_seconds") is not None:
                seconds_text = f"运行中≈{float(job['live_seconds']):.0f}"
            peak_value = job.get("peak_mib")
            worker = job.get("worker") or {}
            if peak_value is None and worker.get("peak_reserved_mib") is not None:
                peak_value = f"≈{float(worker['peak_reserved_mib']):.0f}"
            elif peak_value is None:
                peak_value = "—"
            out_path = _path_ref(job.get("out"))
            out_text = (md_link(out_path, f"{group}/{stage}", out_root) if out_path is not None and out_path.exists()
                        else f"`{job.get('out', '—')}`")
            record = records_by_stage.get((group, stage)) or {}
            pred_path = _path_ref(record.get("predictions"))
            pred_text = (md_link(pred_path, "predictions", out_root) if pred_path is not None and pred_path.exists() else "—")
            lines.append(f"| {group} | {stage} | {state_text} | {short_gpu(job.get('gpu'))} | {update_text} | "
                         f"{seconds_text} | {peak_value} | {out_text} | {pred_text} |")
    lines.append("")
    lines.append("仅统计 `state.json`/`manifest.jsonl` 所载队列作业；非队列测试目录不计入。训练峰值列优先为队列进程组读数，运行中回退为 worker 最新显存预留。")
    lines.append("")

    lines.append("## 失败、告警与核验")
    lines.append("")
    failures = queue.get("failure_events", [])
    resolved_ids = {job.get("id") for job in queue.get("resolved_failures", [])}
    if failures:
        for event in failures:
            pieces = [f"{k}={event[k]}" for k in ("at", "job", "kind", "attempt", "exit", "problems") if event.get(k) not in (None, "", [])]
            suffix = "（历史，已由 rescore-import 解决）" if event.get("job") in resolved_ids else ""
            lines.append("- 失败事件：" + "；".join(pieces) + suffix)
    else:
        lines.append("- 队列失败/中断/阻塞/歧义评测事件：无。")
    current_failures = queue.get("current_failures", [])
    if current_failures:
        for job in current_failures:
            lines.append(f"- 当前异常：{job.get('id')} {STATUS_ZH.get(job.get('state'), job.get('state'))} "
                         f"问题：{'; '.join(job.get('problems') or []) or '—'}")
    else:
        lines.append("- 当前失败/中断/阻塞/歧义评测：0。")
    unexpected = queue.get("unexpected_state_job_ids", [])
    if unexpected:
        lines.append(f"- state 中非计划作业 ID：{', '.join(unexpected)}")
    issues: list[str] = []
    issues.extend(audit.get("errors", []))
    if cf_audit.get("invalid_pairs"):
        issues.append(f"无效 CF 对 {cf_audit['invalid_pairs']}（详见 results.json）")
    if audit.get("arithmetic_expression_matches_gold") is False:
        issues.append("算术子集与 dev_master calculation 不一致")
    raw_mismatch_count = 0
    raw_compared_count = 0
    for record in payload["dev_metrics"]:
        issues.extend(f"{record['group']}/{record['stage']}: {text}" for text in record.get("errors", []))
        comparison = record.get("raw_grade_comparison")
        if isinstance(comparison, Mapping):
            raw_mismatch_count += int(comparison.get("mismatches", 0) or 0)
            raw_compared_count += int(comparison.get("compared", 0) or 0)
    if raw_mismatch_count:
        issues.append(f"raw.jsonl 与重算等级不一致 {raw_mismatch_count} 行")
    if issues:
        for issue in issues:
            lines.append("- 核验问题：" + issue)
    else:
        lines.append(f"- 核验：原始预测重算与既有 raw 等级 {raw_compared_count} 行比较、差异 {raw_mismatch_count}；"
                     "无评分错误、无覆盖缺口或无效 CF。")
    if queue.get("manifest_bad_lines"):
        lines.append(f"- manifest.jsonl 读取到 {queue['manifest_bad_lines']} 行未完成/损坏（可能正在追加）。")
    lines.append("")
    lines.append("刷新命令：`cd /data/models2/mlm-post && source scripts/env.sh && python scripts/v4_results.py`。")
    lines.append("产出：`experiments/v4/results.md`、`experiments/v4/results.json`。")
    lines.append("")
    return "\n".join(lines)


# ----------------------------------------------------------------------- main


def collect(root: Path) -> dict[str, Any]:
    global ROOT
    ROOT = root.resolve()
    queue_config_path = ROOT / "configs/experiments/v4/queue.yaml"
    experiments_path = ROOT / "configs/experiments/v4/experiments.yaml"
    benchmarks_path = ROOT / "configs/datasets/benchmarks.yaml"
    with queue_config_path.open(encoding="utf-8") as source:
        queue_config = yaml.safe_load(source)
    with experiments_path.open(encoding="utf-8") as source:
        experiments_config = yaml.safe_load(source)
    with benchmarks_path.open(encoding="utf-8") as source:
        benchmarks = yaml.safe_load(source)
    out_root = ROOT / queue_config.get("out_root", "experiments/v4")
    groups = list(queue_config.get("groups", []))
    stages = list(queue_config.get("stages", {}).keys())
    context = load_dev_context(ROOT, out_root)
    state_path = out_root / "state.json"
    manifest_path = out_root / "manifest.jsonl"
    state = read_json(state_path)
    state_present = isinstance(state, Mapping)
    state = state if state_present else {}
    state_jobs = state.get("jobs") if isinstance(state.get("jobs"), Mapping) else {}
    events, bad_manifest_lines = read_events(manifest_path)
    event_counts = dict(sorted(Counter(str(event.get("kind")) for event in events).items()))

    train_rows = count_nonblank(out_root / "shared" / "train.jsonl")
    smoke_rows = count_nonblank(out_root / "shared" / "smoke32.jsonl")
    if smoke_rows is None:
        smoke_value = _get(queue_config, "shared", "smoke_samples")
        smoke_rows = int(smoke_value) if isinstance(smoke_value, int) else None
    accumulation = _get(experiments_config, "invariants", "optim", "grad_accum", default=16)
    accumulation = int(accumulation) if isinstance(accumulation, int) and accumulation > 0 else 16

    plan = expected_jobs(queue_config, out_root)
    jobs: list[dict[str, Any]] = []
    for job in plan:
        target = planned_for(job, queue_config, train_rows, smoke_rows, accumulation)
        jobs.append(summarize_job(job, state_jobs, state_present, ROOT, target))
    jobs_by_id = {job["id"]: job for job in jobs}

    # Baselines and V4 dev predictions are graded on the exact shared 128-row order.
    dev_metrics: list[dict[str, Any]] = []
    baseline_records: dict[str, dict[str, Any]] = {}
    baseline_adapters: dict[str, str | None] = {}
    for group in BASELINE_ORDER:
        run_dir = ROOT / BASELINE_DIRS[group]
        config = read_json(run_dir / "config.json")
        if isinstance(config, Mapping):
            adapter_value = _get(config, "experiment", "adapter")
        else:
            adapter_value = None
        baseline_adapters[group] = adapter_value if isinstance(adapter_value, str) else None
        record = grade_predictions(group, "baseline", run_dir / "predictions.jsonl", run_dir / "raw.jsonl", "done", context, ROOT)
        record["run_dir"] = rel_ref(run_dir, ROOT)
        record["config"] = rel_ref(run_dir / "config.json", ROOT) if (run_dir / "config.json").exists() else None
        record["reported_metrics"] = read_json(run_dir / "metrics.json")
        performance = read_json(run_dir / "performance.json")
        gpu_json = read_json(run_dir / "gpu.json")
        record["cost"] = {
            "seconds": performance.get("seconds") if isinstance(performance, Mapping) else None,
            "requests": performance.get("requests") if isinstance(performance, Mapping) else None,
            "peak_mib": gpu_json.get("process_group_peak_mib") if isinstance(gpu_json, Mapping) else None,
        }
        baseline_records[group] = record
        dev_metrics.append(record)

    for group in groups:
        for stage in stages:
            job_id = f"{group}.{stage}.eval.dev128"
            job = jobs_by_id.get(job_id)
            out_dir = from_ref(job["out"], ROOT) if job is not None else out_root / group / stage / "eval" / "dev128"
            job_state = job.get("state", "not_started") if job is not None else "missing_job"
            paths = eval_paths(out_dir, ROOT)
            if paths["predictions"] is not None:
                record = grade_predictions(group, stage, paths["predictions"], paths["raw"], job_state, context, ROOT)
                record["queue_out"] = rel_ref(out_dir, ROOT)
                if paths["source_dir"] is not None:
                    record["source_dir"] = rel_ref(paths["source_dir"], ROOT)
                if paths["config"] is not None:
                    record["config"] = rel_ref(paths["config"], ROOT)
                if paths["metrics"] is not None:
                    record["queue_metrics"] = rel_ref(paths["metrics"], ROOT)
            else:
                record = empty_dev_record(group, stage, job_state, context["arithmetic_expected"], len(context["redraw_ids"]))
                record["queue_out"] = rel_ref(out_dir, ROOT)
                if job_state == "done":
                    record["errors"].append("predictions_missing")
            dev_metrics.append(record)

    official: dict[str, Any] = {}
    for group in BASELINE_ORDER:
        official[group] = discover_baseline_official(ROOT, baseline_adapters.get(group), benchmarks)
    for group in groups:
        official[group] = v4_official(group, jobs_by_id, ROOT)

    counts = Counter(job["state"] for job in jobs)
    planned_updates = sum((job.get("updates") or {}).get("planned") or 0 for job in jobs)
    completed_updates = sum((job.get("updates") or {}).get("completed") or 0 for job in jobs)
    recorded_seconds_by_kind: dict[str, float] = {"train": 0.0, "eval": 0.0}
    recorded_seconds = 0.0
    peak_values: list[float] = []
    for job in jobs:
        seconds = job.get("seconds")
        if isinstance(seconds, (int, float)):
            recorded_seconds += float(seconds)
            recorded_seconds_by_kind[job["kind"]] = recorded_seconds_by_kind.get(job["kind"], 0.0) + float(seconds)
        peak = job.get("peak_mib")
        if isinstance(peak, (int, float)):
            peak_values.append(float(peak))
    running_observed = sum(float(job["live_seconds"]) for job in jobs if isinstance(job.get("live_seconds"), (int, float)))
    failure_events = [event for event in events if event.get("kind") in FAILURE_KINDS]
    resolved_rescore = {job_id for job_id, entry in state_jobs.items()
                        if isinstance(entry, Mapping) and entry.get("resolved_by") == "rescore-import"
                        and entry.get("state") == "done"}
    current_failures = [job for job in jobs if job.get("state") in {"failed", "interrupted", "blocked"}
                        or (job.get("problems") and job["id"] not in resolved_rescore)]
    resolved_failures = [job for job in jobs if job["id"] in resolved_rescore]
    queue_meta = state.get("queue") if isinstance(state.get("queue"), Mapping) else {}
    queue_payload = {
        "state_path": rel_ref(state_path, ROOT),
        "state_present": state_present,
        "state_updated": state_path.stat().st_mtime if state_path.exists() else None,
        "manifest_path": rel_ref(manifest_path, ROOT),
        "manifest_present": manifest_path.exists(),
        "manifest_events": len(events),
        "manifest_bad_lines": bad_manifest_lines,
        "manifest_event_counts": event_counts,
        "queue": {**dict(queue_meta), "alive": queue_alive(queue_meta) if queue_meta else None},
        "expected_jobs": len(plan),
        "counts": dict(counts),
        "groups": groups,
        "stages": stages,
        "unexpected_state_job_ids": sorted(set(state_jobs) - set(jobs_by_id)),
        "updates": {"planned": planned_updates, "completed": completed_updates,
                    "fraction": _ratio(completed_updates, planned_updates)},
        "gpu": {
            "by_kind_seconds": recorded_seconds_by_kind,
            "recorded_seconds": recorded_seconds,
            "gpu_hours": recorded_seconds / 3600.0,
            "max_peak_mib": max(peak_values) if peak_values else None,
            "running_observed_seconds": running_observed,
            "jobs_with_settled_cost": sum(1 for job in jobs if isinstance(job.get("seconds"), (int, float))),
        },
        "jobs": jobs,
        "failure_events": failure_events,
        "current_failures": current_failures,
        "resolved_failures": resolved_failures,
    }
    shared_audit = {
        "path": rel_ref(context["shared_path"], ROOT),
        "sha256": context["shared_sha256"],
        "rows": len(context["rows"]),
        "arithmetic_rows": len(context["arithmetic_ids"]),
        "order": "shared dev.jsonl order",
    }
    cf = context["cf"]
    data_audit = {
        "shared_dev": shared_audit,
        "gold": {"path": rel_ref(context["gold_path"], ROOT), "sha256": context["gold_sha256"],
                 "rows": len(context["gold_rows"])},
        "arithmetic_rows": len(context["arithmetic_ids"]),
        "arithmetic_expression_matches_gold": set(context["arithmetic_ids"]) ==
            {sample_id for sample_id in context["expected_ids"] if context["gold_by"][sample_id].get("calculation") is not None},
        "cf_pairs": {
            "valid_pairs": len(cf["valid"]),
            "invalid_pairs": len(cf["invalid"]),
            "invalid_details": cf["invalid"][:20],
            "unpaired_rows": len(cf["unpaired"]),
            "redraw_rows": len(cf["redraw"]),
            "changed_pairs": cf["changed_pairs"],
            "modification_types": cf["modification_types"],
        },
        "errors": list(context["errors"]),
    }
    return {
        "schema": SCHEMA,
        "generated_at": now_iso(),
        "root": str(ROOT),
        "script": rel_ref(SCRIPT_PATH, ROOT),
        "script_sha256": sha256_file(SCRIPT_PATH),
        "data_audit": data_audit,
        "dev_metrics": dev_metrics,
        "official_abc": official,
        "queue": queue_payload,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize ChartQA V4 queue/evaluation results (read-only; no GPU)")
    parser.add_argument("--root", type=Path, default=ROOT_DEFAULT)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    payload = collect(root)
    out_root = root / "experiments/v4"
    markdown = render_markdown(payload, root, out_root)
    json_text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    atomic_write(out_root / "results.json", json_text.encode("utf-8"))
    atomic_write(out_root / "results.md", markdown.encode("utf-8"))
    counts = payload["queue"]["counts"]
    print(f"results written: {out_root / 'results.md'} and results.json")
    print("jobs:", ", ".join(f"{key}={counts[key]}" for key in sorted(counts)),
          "updates:", f"{payload['queue']['updates']['completed']}/{payload['queue']['updates']['planned']}",
          "failures:", len(payload["queue"]["current_failures"]),
          "historical_events:", len(payload["queue"]["failure_events"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
