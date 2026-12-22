"""Route by final-answer intent, evidence grounding and arithmetic consistency."""
from fractions import Fraction
import re
from time import perf_counter_ns

from chartqa.evaluation.chart_metrics import answer_text, field
from chartqa.rewards.arithmetic import parse_calculation
from .calculator import checked_evidence, execute, ToolFailure

NUMBER = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)")
NON_NUMERIC = re.compile(r"(?i)(?:^|[?,;]\s*)(?:is|are|was|were|do|does|did|can|will|which|who|when|where|rank|name)\b"
                         r"|\b(?:what year|what month|what country|yes or no|true or false|which year)\b")
INTENT = {
    "count_above_mean": r"above (?:the )?(?:mean|average)",
    "+": r"\b(sum|total|combined|altogether|add)\b",
    "-": r"\b(difference|gap|more|less|fewer|change|increase|decrease|subtract|exceed|higher|lower)\b",
    "/": r"\b(mean|average|ratio|divide|times|fraction)\b",
    "*": r"\b(percentage|percent|share|product|multiply|times)\b|%",
}


def leaves(expr):
    if expr.op == "number":
        return {expr.value}
    return set().union(*(leaves(child) for child in expr.args))


def route(completion, question):
    # A formula can be an intermediate step in a comparison or label selection.
    try:
        _, evidence = checked_evidence(completion)
    except ToolFailure as error:
        return error.code
    formula = field(completion, "calculation")
    if not formula or formula.casefold() == "none":
        return "no_arithmetic"
    answer = answer_text(completion)
    if len(answer) > 32 or not NUMBER.fullmatch(answer):
        return "non_scalar_or_unit"
    expr, rhs = parse_calculation(formula)
    if expr is None or expr.op == "number":
        return "invalid_expression"
    if len(rhs) > 32 or not NUMBER.fullmatch(rhs) or Fraction(rhs) != Fraction(answer):
        return "intermediate_or_unit"
    q = question.split("\nIn the <answer>")[0].strip().lower()
    if NON_NUMERIC.search(q) or q.count("?") > 1:
        return "non_numeric_intent"
    op = expr.args[0].op if expr.op == "abs" else expr.op
    if op not in INTENT or not re.search(INTENT[op], q):
        return "operation_uncertain"
    values = {Fraction(v) for v in evidence.values()}
    if op == "/" and expr.args[1].op == "number" and re.search(r"\b(mean|average)\b", q):
        if expr.args[1].value != len(evidence):
            return "mean_denominator"
        values.add(Fraction(len(evidence)))
    if op == "*" and re.search(r"percent|%|share", q):
        values.add(Fraction(100))
    if not leaves(expr) <= values:
        return "unbound_operand"
    return "calculate"


def adaptive_outcome(completion, question):
    start = perf_counter_ns()
    reason = route(completion, question)
    if reason == "calculate":
        result = execute("T1", completion, question)
    else:
        result = dict(status="no_arithmetic" if reason == "no_arithmetic" else "abstain", completion=completion)
    return dict(result, decision=reason, called=reason == "calculate",
                latency_ms=(perf_counter_ns() - start) / 1e6)
