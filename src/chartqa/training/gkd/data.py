"""Prepare the shared ChartQA V4 GKD rows and their teacher-side fields.

The student sees only the original image, question, and response-format
instruction.  The final three columns are text inputs for the optional
teacher conditions: the complete active table, the grounded evidence object,
and the unevaluated (left-hand-side) arithmetic expression.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import tempfile
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

from chartqa.data.chart_records import PROMPT, evidence_text, swift_input
from chartqa.rewards.arithmetic import parse_calculation, parse_expression, signature
from chartqa.tools.calculator import half_up


ROOT = Path(__file__).resolve().parents[4]
DATA_ROOT = ROOT / "data" / "chartqa-cf-v2" / "data"
DEV_INPUTS = ROOT / "data" / "chartqa-cf-v2" / "dev_inputs.jsonl"
OUTPUT_ROOT = ROOT / "experiments" / "v4" / "shared"
TRAIN_FILE = "train.jsonl"
DEV_FILE = "dev.jsonl"
SEED = 42
DEV_SIZE = 128
FIELDS = ("sample_id", "messages", "images", "table", "evidence", "expression")
ARITHMETIC_OPERATIONS = frozenset({
    "subtract", "sum", "mean", "share", "growth", "top_gap", "total_gap", "above_mean",
})
NON_ARITHMETIC_OPERATIONS = frozenset({
    "lookup", "highest", "lowest", "greater", "rank_ascending", "trend",
})
ROUNDED_OPERATIONS = frozenset({"mean", "share", "growth"})
PROTECTED_KEYS = ("family_id", "source_group_id", "source_chart_id")
PROTECTED_FILES = ("dev_master.jsonl", "test_b_fresh_master.jsonl", "master.jsonl")


class DataValidationError(ValueError):
    """A source row is not safe to expose to the shared teacher conditions."""


def _require(condition: object, reason: str) -> None:
    if not condition:
        raise DataValidationError(reason)


def _rate(count: int, total: int) -> float:
    return count / total if total else 0.0


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def _jsonl_bytes(rows: Iterable[Mapping[str, Any]]) -> bytes:
    chunks = []
    for row in rows:
        chunks.append(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
    return "".join(chunks).encode("utf-8")


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]], *, overwrite: bool = False) -> bool:
    """Write atomically; never replace different existing content by default."""
    path = Path(path)
    data = _jsonl_bytes(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() == data:
            return False
        if not overwrite:
            raise FileExistsError(f"{path} already exists with different content; pass overwrite=True to replace it")
    handle, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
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
    return True


def _active_table(row: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    variant = row.get("variant_type")
    if variant == "counterfactual":
        original = row.get("original_data")
        table = row.get("modified_data")
        _require(isinstance(original, dict) and bool(original), "counterfactual_original_table_missing")
        _require(isinstance(table, dict) and bool(table), "counterfactual_modified_table_missing")
        _require(table != original, "counterfactual_table_unchanged")
    elif variant in {"original", "redraw"}:
        table = row.get("original_data")
        _require(isinstance(table, dict) and bool(table), "original_table_missing")
    else:
        _require(False, "variant_type_invalid")
    assert isinstance(table, dict)
    _require(all(isinstance(key, str) and bool(key) for key in table), "table_key_invalid")
    try:
        text = json.dumps(table, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except (TypeError, ValueError) as error:
        raise DataValidationError("table_not_json") from error
    _require(bool(text), "table_text_empty")
    return table, text


def _grounded_evidence(row: Mapping[str, Any], table: Mapping[str, Any]) -> tuple[str, list[str]]:
    raw = row.get("evidence")
    _require(isinstance(raw, list) and bool(raw), "evidence_missing")
    mapped: dict[str, str] = {}
    values: list[str] = []
    for item in raw:
        _require(isinstance(item, dict), "evidence_item_invalid")
        key = item.get("key")
        value = item.get("value")
        _require(isinstance(key, str) and bool(key), "evidence_key_invalid")
        _require(key not in mapped, "evidence_duplicate_key")
        _require(isinstance(value, str) and bool(value.strip()), "evidence_value_missing")
        _require(value == value.strip(), "evidence_value_whitespace")
        _require(key in table, "evidence_key_not_in_table")
        try:
            number = Fraction(value)
            ground = Fraction(str(table[key]))
        except (ValueError, TypeError, ZeroDivisionError) as error:
            raise DataValidationError("evidence_or_table_value_not_numeric") from error
        _require(number == ground, "evidence_value_not_in_active_table")
        mapped[key] = value
        values.append(value)
    text = evidence_text(mapped)
    _require(isinstance(text, str) and bool(text), "evidence_text_empty")
    try:
        decoded = json.loads(text, parse_float=Fraction, parse_int=Fraction)
    except (TypeError, ValueError) as error:
        raise DataValidationError("evidence_text_not_json") from error
    _require(isinstance(decoded, dict) and set(decoded) == set(mapped), "evidence_text_keys_invalid")
    _require(all(Fraction(decoded[key]) == Fraction(mapped[key]) for key in mapped), "evidence_text_values_invalid")
    return text, values


def _expected_expression(operation: str, values: Sequence[str]) -> Any:
    count = len(values)
    if operation == "subtract":
        _require(count == 2, "subtract_evidence_count")
        text = f"abs({values[0]} - {values[1]})"
    elif operation == "sum":
        _require(count >= 2, "sum_evidence_count")
        text = " + ".join(values)
    elif operation == "mean":
        _require(count >= 2, "mean_evidence_count")
        text = f"({' + '.join(values)}) / {count}"
    elif operation == "share":
        _require(count >= 2, "share_evidence_count")
        text = f"{values[0]} / ({' + '.join(values)}) * 100"
    elif operation == "growth":
        _require(count == 2, "growth_evidence_count")
        text = f"({values[1]} - {values[0]}) / {values[0]} * 100"
    elif operation == "top_gap":
        _require(count >= 2, "top_gap_evidence_count")
        ordered = sorted(values, key=Fraction, reverse=True)
        text = f"{ordered[0]} - {ordered[1]}"
    elif operation == "total_gap":
        _require(count == 4, "total_gap_evidence_count")
        text = f"abs(({values[0]} + {values[1]}) - ({values[2]} + {values[3]}))"
    elif operation == "above_mean":
        _require(count >= 2, "above_mean_evidence_count")
        text = f"count_above_mean({', '.join(values)})"
    else:
        _require(False, "operation_not_arithmetic")
        raise AssertionError("unreachable")
    try:
        return parse_expression(text)
    except (ArithmeticError, ValueError) as error:
        raise DataValidationError(f"expected_expression_invalid:{operation}") from error


def _arithmetic_expression(row: Mapping[str, Any], operation: str, values: Sequence[str]) -> str:
    calculation = row.get("calculation")
    _require(isinstance(calculation, str) and bool(calculation.strip()), "missing_calculation")
    assert isinstance(calculation, str)
    expression, rhs = parse_calculation(calculation)
    _require(expression is not None and bool(rhs), "calculation_invalid")
    expected = _expected_expression(operation, values)
    _require(signature(expression) == signature(expected), "expression_semantics_mismatch")
    shown = half_up(expected.value, 2) if operation in ROUNDED_OPERATIONS else expected.value
    try:
        rhs_value = Fraction(rhs)
        answer_value = Fraction(str(row.get("answer")).strip())
    except (ValueError, TypeError, ZeroDivisionError) as error:
        raise DataValidationError("calculation_result_not_numeric") from error
    _require(rhs_value == shown, "calculation_result_mismatch")
    _require(answer_value == shown, "answer_result_mismatch")
    lhs = calculation.partition("=")[0].strip()
    _require(bool(lhs) and "=" not in lhs, "expression_not_unevaluated")
    return lhs


def teacher_fields(row: Mapping[str, Any]) -> dict[str, str]:
    """Validate one source row and return table, evidence and expression text."""
    sample_id = row.get("sample_id")
    try:
        _require(isinstance(sample_id, str) and bool(sample_id), "sample_id_invalid")
        table, table_text = _active_table(row)
        evidence, values = _grounded_evidence(row, table)
        operation = row.get("operation")
        _require(isinstance(operation, str) and bool(operation), "operation_missing")
        calculation = row.get("calculation")
        if operation in NON_ARITHMETIC_OPERATIONS:
            _require(calculation is None, "unexpected_calculation_for_non_arithmetic_operation")
            expression = ""
        elif operation in ARITHMETIC_OPERATIONS:
            expression = _arithmetic_expression(row, operation, values)
        else:
            _require(False, "operation_unknown")
            raise AssertionError("unreachable")
        return {"table": table_text, "evidence": evidence, "expression": expression}
    except DataValidationError as error:
        raise DataValidationError(f"{sample_id}: {error}") from None


def _absolute_images(images: Any, data_root: Path) -> list[str]:
    _require(isinstance(images, list) and len(images) == 1, "images_shape_invalid")
    image = images[0]
    _require(isinstance(image, str) and bool(image), "image_path_invalid")
    root = Path(data_root).resolve(strict=True)
    path = Path(image)
    if not path.is_absolute():
        path = root / path
    try:
        path = path.resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise DataValidationError("image_missing") from error
    _require(path.is_file(), "image_not_a_file")
    _require(path.is_relative_to(root), "image_outside_data_root")
    return [str(path)]


def _student_fields(row: Mapping[str, Any], data_root: Path) -> tuple[list[dict[str, str]], list[str]]:
    question = row.get("question")
    _require(isinstance(question, str) and bool(question.strip()), "question_missing")
    try:
        student = swift_input(row)
        messages = student["messages"]
        images = student["images"]
    except (KeyError, TypeError) as error:
        raise DataValidationError("student_fields_missing") from error
    _require(isinstance(messages, list) and len(messages) == 1, "student_prompt_shape_invalid")
    message = messages[0]
    _require(isinstance(message, dict) and set(message) == {"role", "content"}, "student_prompt_keys_invalid")
    _require(message.get("role") == "user", "student_prompt_role_invalid")
    content = message.get("content")
    _require(isinstance(content, str) and content.startswith("<image>\n") and content.endswith(PROMPT),
             "student_prompt_format_invalid")
    return messages, _absolute_images(images, data_root)


def _output_row(sample_id: str, messages: list[dict[str, str]], images: list[str],
                fields: Mapping[str, str]) -> dict[str, Any]:
    row = {
        "sample_id": sample_id,
        "messages": messages,
        "images": images,
        "table": fields["table"],
        "evidence": fields["evidence"],
        "expression": fields["expression"],
    }
    assert tuple(row) == FIELDS
    return row


def validate_counterfactual_pairs(rows: Sequence[Mapping[str, Any]]) -> int:
    """Check paired CF rows refer to their original row and post-intervention table."""
    groups: dict[str, dict[str, Mapping[str, Any]]] = {}
    for row in rows:
        pair_id = row.get("pair_id")
        if not isinstance(pair_id, str) or not pair_id:
            continue
        variant = row.get("variant_type")
        _require(isinstance(variant, str) and bool(variant), f"pair {pair_id}: variant missing")
        group = groups.setdefault(pair_id, {})
        _require(variant not in group, f"pair {pair_id}: duplicate variant {variant}")
        group[variant] = row
    checked = 0
    for pair_id, group in groups.items():
        if "counterfactual" not in group:
            continue
        _require("original" in group, f"pair {pair_id}: counterfactual without original")
        original = group["original"]
        counterfactual = group["counterfactual"]
        _require(counterfactual.get("question") == original.get("question"), f"pair {pair_id}: question differs")
        _require(counterfactual.get("original_data") == original.get("original_data"), f"pair {pair_id}: original table differs")
        _require(counterfactual.get("modified_data") != counterfactual.get("original_data"), f"pair {pair_id}: unchanged intervention table")
        _require(counterfactual.get("original_answer") == original.get("answer"), f"pair {pair_id}: original answer differs")
        _require(original.get("answer") == original.get("original_answer"), f"pair {pair_id}: original answer is not original")
        _require((counterfactual.get("answer") != counterfactual.get("original_answer")) == counterfactual.get("answer_changed"),
                 f"pair {pair_id}: answer_changed flag differs")
        if "redraw" in group:
            redraw = group["redraw"]
            _require(redraw.get("question") == original.get("question"), f"pair {pair_id}: redraw question differs")
            _require(redraw.get("original_data") == original.get("original_data"), f"pair {pair_id}: redraw table differs")
            _require(redraw.get("answer") == original.get("answer"), f"pair {pair_id}: redraw answer differs")
        checked += 1
    return checked


def protected_index(data_root: Path = DATA_ROOT) -> dict[str, set[str]]:
    index = {key: set() for key in PROTECTED_KEYS}
    for name in PROTECTED_FILES:
        path = Path(data_root) / name
        _require(path.is_file(), f"protected_file_missing:{name}")
        for row in read_jsonl(path):
            for key in PROTECTED_KEYS:
                value = row.get(key)
                if isinstance(value, str) and value:
                    index[key].add(value)
    return index


def is_protected(row: Mapping[str, Any], index: Mapping[str, set[str]]) -> bool:
    return any(row.get(key) in index[key] for key in PROTECTED_KEYS)


def build(output_dir: Path = OUTPUT_ROOT, data_root: Path = DATA_ROOT,
          dev_inputs: Path = DEV_INPUTS, *, overwrite: bool = False) -> dict[str, Any]:
    """Validate the source, select/shuffle train, keep the dev prefix, and write outputs."""
    output_dir = Path(output_dir)
    data_root = Path(data_root)
    dev_inputs = Path(dev_inputs)

    master = read_jsonl(data_root / "sft_master.jsonl")
    _require(bool(master), "sft_master_empty")
    sample_ids = [row.get("sample_id") for row in master]
    _require(all(isinstance(value, str) and bool(value) for value in sample_ids), "train_sample_id_invalid")
    _require(len(set(sample_ids)) == len(sample_ids), "duplicate_train_sample_id")
    counterfactual_pairs = validate_counterfactual_pairs(master)

    protected = protected_index(data_root)
    fields_by_id: dict[str, dict[str, str]] = {}
    available = Counter()
    intersection: list[tuple[Mapping[str, Any], dict[str, str]]] = []
    for row in master:
        fields = teacher_fields(row)
        fields_by_id[row["sample_id"]] = fields
        for key in ("table", "evidence", "expression"):
            if fields[key]:
                available[key] += 1
        if all(fields[key] for key in ("table", "evidence", "expression")):
            intersection.append((row, fields))

    kept = [(row, fields) for row, fields in intersection if not is_protected(row, protected)]
    random.Random(SEED).shuffle(kept)
    train_rows = []
    for row, fields in kept:
        messages, images = _student_fields(row, data_root)
        train_rows.append(_output_row(row["sample_id"], messages, images, fields))

    dev_source = read_jsonl(dev_inputs)
    _require(len(dev_source) >= DEV_SIZE, "dev_inputs_shorter_than_128")
    dev_master = read_jsonl(data_root / "dev_master.jsonl")
    dev_by_id = {row.get("sample_id"): row for row in dev_master}
    _require(len(dev_by_id) == len(dev_master) and None not in dev_by_id, "dev_master_sample_id_invalid")
    dev_rows: list[dict[str, Any]] = []
    seen_dev: set[str] = set()
    for entry in dev_source[:DEV_SIZE]:
        sample_id = entry.get("sample_id")
        _require(isinstance(sample_id, str) and bool(sample_id), "dev_sample_id_invalid")
        _require(sample_id not in seen_dev, "duplicate_dev_sample_id")
        _require(sample_id in dev_by_id, f"dev master lacks {sample_id}")
        seen_dev.add(sample_id)
        source = dev_by_id[sample_id]
        fields = teacher_fields(source)
        messages, images = _student_fields(source, data_root)
        _require(entry.get("messages") == messages, f"dev input messages differ for {sample_id}")
        _require(entry.get("images") == [source.get("image")], f"dev input images differ for {sample_id}")
        dev_rows.append(_output_row(sample_id, messages, images, fields))

    train_ids = [row["sample_id"] for row in train_rows]
    _require(len(set(train_ids)) == len(train_ids), "duplicate_output_train_sample_id")
    _require(all(not is_protected(row, protected) for row, _ in kept), "protected_train_sample")
    _require(all(row["sample_id"] in fields_by_id for row in train_rows), "train_sample_id_unknown")

    paths = ((output_dir / TRAIN_FILE, train_rows), (output_dir / DEV_FILE, dev_rows))
    if not overwrite:
        for path, rows in paths:
            if path.exists() and path.read_bytes() != _jsonl_bytes(rows):
                raise FileExistsError(f"{path} already exists with different content; pass overwrite=True to replace it")
    write_jsonl(paths[0][0], train_rows, overwrite=overwrite)
    write_jsonl(paths[1][0], dev_rows, overwrite=overwrite)

    dev_counts = Counter()
    for row in dev_rows:
        for key in ("table", "evidence", "expression"):
            if row[key]:
                dev_counts[key] += 1
    train_fields = [fields_by_id[row["sample_id"]] for row in train_rows]
    train_counter = Counter(row["variant_type"] for row, _ in kept)
    operations = Counter(row["operation"] for row, _ in kept)
    report: dict[str, Any] = {
        "seed": SEED,
        "source_rows": len(master),
        "table_available": available["table"],
        "evidence_available": available["evidence"],
        "expression_available": available["expression"],
        "intersection_available": len(intersection),
        "intersection_coverage": _rate(len(intersection), len(master)),
        "counterfactual_pairs_checked": counterfactual_pairs,
        "protected_key_counts": {key: len(protected[key]) for key in PROTECTED_KEYS},
        "protected_removed": len(intersection) - len(kept),
        "train_rows": len(train_rows),
        "train_coverage": _rate(len(train_rows), len(master)),
        "train_coverage_of_intersection": _rate(len(train_rows), len(intersection)),
        "train_variants": dict(sorted(train_counter.items())),
        "train_operations": dict(sorted(operations.items())),
        "dev_source_rows": len(dev_source),
        "dev_rows": len(dev_rows),
        "dev_table_available": dev_counts["table"],
        "dev_evidence_available": dev_counts["evidence"],
        "dev_expression_available": dev_counts["expression"],
        "dev_expression_blank": len(dev_rows) - dev_counts["expression"],
        "dev_table_coverage": _rate(dev_counts["table"], len(dev_rows)),
        "dev_evidence_coverage": _rate(dev_counts["evidence"], len(dev_rows)),
        "dev_expression_coverage": _rate(dev_counts["expression"], len(dev_rows)),
    }
    assert all(len(row) == len(FIELDS) for row in train_rows + dev_rows)
    assert all(fields for fields in train_fields)
    return report


prepare = build


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--dev-inputs", type=Path, default=DEV_INPUTS)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--overwrite", action="store_true", help="replace existing output files with different content")
    args = parser.parse_args(argv)
    report = build(args.output_dir, args.data_root, args.dev_inputs, overwrite=args.overwrite)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
