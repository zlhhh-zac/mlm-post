"""ChartQA structured grading and the opt-in GRPO reward revision."""

from decimal import Decimal
from fractions import Fraction

from .arithmetic import parse_calculation, signature
from .measurement import at_precision, magnitude, reference_unit

from chartqa.data.chart_records import evidence_dict
from chartqa.evaluation.chart_metrics import STRUCTURE, answer_correct, answer_text, field, parse_evidence


VERSION = "chartqa-reward-v2.0"
NUMERIC = {"number", "percentage"}
MAX_COMPLETION = 4096
WEIGHT_CANDIDATES = {
    "answer_first": {"answer": 1.0, "evidence": 0.25, "calculation": 0.15, "format": 0.10},
    "evidence_ablation": {"answer": 1.0, "evidence": 0.15, "calculation": 0.10, "format": 0.05},
    "arithmetic_ablation": {"answer": 1.0, "evidence": 0.25, "calculation": 0.25, "format": 0.05},
}


def grade(completion, solution, answer_type, evidence, calculation, operation, supervision_unit):
    if not isinstance(completion, str) or len(completion) > MAX_COMPLETION:
        completion = ""
    answer = answer_text(completion)
    expected_evidence = {key: Decimal(value) for key, value in evidence.items()}
    parsed_evidence = parse_evidence(field(completion, "evidence"))
    evidence_ok = parsed_evidence == expected_evidence
    calc_text = field(completion, "calculation")
    format_ok = bool(STRUCTURE.fullmatch(completion) and parsed_evidence and calc_text and answer)
    number = gold = precision_number = None
    if answer_type in NUMERIC:
        expected_unit = reference_unit(answer_type, supervision_unit)
        gold = magnitude(solution, expected_unit)
        if gold is None:
            raise ValueError("Invalid numeric gold or its unit")
        number = magnitude(answer, expected_unit)
        precision_number = at_precision(number, operation)
        answer_ok = precision_number == gold
    else:
        answer_ok = answer_correct(solution, answer, answer_type)

    calculation_ok = operation_ok = operands_ok = equation_ok = final_consistent = None
    no_arithmetic = None
    if calculation is not None:
        if gold is None:
            raise ValueError("Arithmetic supervision requires a typed numeric answer")
        expected, expected_rhs = parse_calculation(calculation)
        if expected is None or at_precision(expected.value, operation) != gold or magnitude(expected_rhs, expected_unit) != gold:
            raise ValueError(f"Inconsistent arithmetic supervision for {operation}")
        actual, actual_rhs = parse_calculation(calc_text)
        result = magnitude(actual_rhs, expected_unit)
        operation_ok = actual is not None and signature(actual, shape=True) == signature(expected, shape=True)
        operands_ok = bool(operation_ok and evidence_ok and signature(actual) == signature(expected))
        equation_ok = bool(actual is not None and result is not None
                           and at_precision(actual.value, operation) == at_precision(result, operation))
        final_consistent = bool(equation_ok and precision_number is not None and at_precision(result, operation) == precision_number)
        calculation_ok = bool(operands_ok and final_consistent and answer_ok)
    else:
        no_arithmetic = calc_text is not None and calc_text.casefold().strip() == "none"

    exact = number == gold if gold is not None else None
    absolute = abs(number - gold) if number is not None else None
    relative = absolute / abs(gold) if absolute is not None and gold else None
    return {"parsed_answer": answer, "answer": answer_ok, "format": format_ok, "evidence": evidence_ok,
            "operation": operation_ok, "calculation": calculation_ok, "no_arithmetic": no_arithmetic,
            "grounded_operands": operands_ok, "equation_valid": equation_ok, "agrees_with_final": final_consistent,
            "normalized_exact": exact, "gold_magnitude": float(gold) if gold is not None else None,
            "prediction_magnitude": float(number) if number is not None else None,
            "absolute_error": float(absolute) if absolute is not None else None,
            "relative_error": float(relative) if relative is not None else None}


def grade_row(row, completion):
    return grade(completion, row["answer"], row["answer_type"], evidence_dict(row), row["calculation"],
                 row["operation"], row["supervision_unit"])


def components(result):
    format_ok = result["format"] and result["no_arithmetic"] is not False
    return {"answer": float(result["answer"]), "evidence": float(format_ok and result["evidence"]),
            "calculation": float(format_ok and bool(result["calculation"])),
            "format": float(format_ok and (result["evidence"] or result["answer"]))}


def scalar(result, weights=None):
    weights = WEIGHT_CANDIDATES["answer_first"] if weights is None else weights
    return sum(weights[key] * value for key, value in components(result).items())
