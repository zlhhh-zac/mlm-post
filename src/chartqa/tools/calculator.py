"""Gold-free deterministic execution for the ChartQA tool ablation."""

import json
import re
from fractions import Fraction
from pathlib import Path



from chartqa.rewards.arithmetic import parse_calculation, parse_expression
from chartqa.evaluation.chart_metrics import STRUCTURE, field, parse_evidence, unique_object


PLAN_PROMPT = (
    'Return exactly <evidence>, <calculation>, <answer>, in that order. In <evidence> output a JSON object '
    'with chart labels as keys and their numeric values. Use category / series for legends. For reading, '
    'largest/smallest label, comparison, ranking or trend, write none in <calculation> and answer directly. '
    'For arithmetic, write only a compact JSON plan in <calculation> and tool in <answer>. Plan keys are op, args, unit. '
    'args are zero-based indices into your evidence keys in the order written. Use subtract for an absolute difference; '
    'sum or mean with all selected values; share with the numerator first and every denominator term once including it; '
    'growth with the baseline then the reporting value; top_gap with largest then second-largest; total_gap with the '
    'first group of two then the second group of two; above_mean with all compared values. Use unit percent for share '
    'and growth, pp for an explicit percentage-point difference, count for above_mean, otherwise chart. '
    'Example plan for adding the first two evidence values: {"op":"sum","args":[0,1],"unit":"chart"}.'
)
COUNTS = {"subtract": (2, 2), "sum": (2, 5), "mean": (2, 5), "share": (2, 5), "growth": (2, 2),
          "top_gap": (2, 2), "total_gap": (4, 4), "above_mean": (2, 5)}
ROUNDED = {"mean", "share", "growth"}


class ToolFailure(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def half_up(value, places):
    step = 10 ** places
    num, div = abs(value.numerator) * step, value.denominator
    q, r = divmod(num, div)
    units = q + (2 * r >= div)
    return Fraction(-units if value < 0 else units, step)


def decimal_literal(value):
    denominator = value.denominator
    for places in range(25):
        step = 10 ** places
        if step % denominator:
            continue
        whole, decimal = divmod(abs(value.numerator) * (step // denominator), step)
        sign = "-" if value < 0 else ""
        if len(str(whole)) + places > 30:
            break
        return f"{sign}{whole}.{decimal:0{places}d}" if places else f"{sign}{whole}"
    raise ToolFailure("precision_failure", "Arithmetic result needs undeclared rounding or exceeds numeric bound")


def outcome(expression, round_two):
    value = half_up(expression.value, 2) if round_two else expression.value
    literal = decimal_literal(value)
    if Fraction(literal) != value:
        raise ToolFailure("result_failure", "Decimal roundtrip disagrees")
    return literal


def checked_evidence(completion):
    if len(completion) > 4096 or not STRUCTURE.fullmatch(completion):
        raise ToolFailure("parse_failure", "Expected three complete, unique fields")
    evidence_text = field(completion, "evidence")
    evidence = parse_evidence(evidence_text)
    if not evidence or len(evidence) > 12 or any(abs(v.adjusted()) > 24 or len(v.as_tuple().digits) > 24
                                                  for v in evidence.values()):
        raise ToolFailure("evidence_failure", "Missing, duplicate, invalid or out-of-range evidence")
    return evidence_text, evidence


def t1(completion, question):
    evidence_text, _ = checked_evidence(completion)
    calculation = (field(completion, "calculation") or "").strip()
    if calculation.casefold() in ("", "none"):
        return {"status": "no_arithmetic", "completion": completion}
    expression, _ = parse_calculation(calculation)
    if expression is None or expression.op == "number":
        raise ToolFailure("parse_failure", "No executable arithmetic expression")
    lhs = calculation.partition("=")[0].strip()
    result = outcome(expression, "round to two decimal places" in question.casefold())
    return issued(evidence_text, lhs, result, "", expression.value)


def compile_plan(op, selected):
    terms = [decimal_literal(value) for value in selected]
    joined = " + ".join(terms)
    a, b = terms[:2]
    if op == "subtract":
        return f"abs({a} - {b})"
    if op == "sum":
        return joined
    if op == "mean":
        return f"({joined}) / {len(terms)}"
    if op == "share":
        return f"{a} / ({joined}) * 100"
    if op == "growth":
        return f"({b} - {a}) / {a} * 100"
    if op == "top_gap":
        return f"{a} - {b}"
    if op == "total_gap":
        c, d = terms[2:]
        return f"abs(({a} + {b}) - ({c} + {d}))"
    return f"count_above_mean({', '.join(terms)})"


def plan_unit(code, op, question):
    explicit_points = "percentage point" in question.casefold()
    expected = "percent" if op in {"share", "growth"} else "count" if op == "above_mean" else "pp" if explicit_points else "chart"
    permissive = expected == "chart" and op in {"subtract", "top_gap", "total_gap"} and code == "pp"
    if code != expected and not permissive:
        raise ToolFailure("unit_failure", f"Declared unit differs from the operation/question contract ({expected})")
    return {"chart": "", "count": "", "pp": " pp", "percent": "%"}[code]


def t2(completion, question):
    evidence_text, evidence = checked_evidence(completion)
    text = field(completion, "calculation").strip()
    if text.casefold() == "none":
        if field(completion, "answer").strip().casefold() == "tool":
            raise ToolFailure("parse_failure", "Missing direct answer")
        return {"status": "no_arithmetic", "completion": completion}
    if len(text) > 700:
        raise ToolFailure("parse_failure", "Plan exceeds the length limit")
    try:
        plan = json.loads(text, object_pairs_hook=unique_object)
    except (ValueError, RecursionError) as error:
        raise ToolFailure("parse_failure", "Calculation tag is not one unique JSON plan") from error
    if not isinstance(plan, dict) or set(plan) != {"op", "args", "unit"}:
        raise ToolFailure("parse_failure", "Expected op, args and unit")
    op, args, code = plan["op"], plan["args"], plan["unit"]
    if not isinstance(op, str) or op not in COUNTS or not isinstance(args, list):
        raise ToolFailure("parse_failure", "Unknown operation or operand list")
    if not COUNTS[op][0] <= len(args) <= COUNTS[op][1]:
        raise ToolFailure("grounding_failure", "Operand arity differs from the operation")
    if any(type(i) is not int or not 0 <= i < len(evidence) for i in args) or len(set(args)) != len(args):
        raise ToolFailure("grounding_failure", "Bad or repeated evidence index")
    values = [Fraction(value) for value in evidence.values()]
    selected = [values[i] for i in args]
    if op == "top_gap" and selected != sorted(values, reverse=True)[:2]:
        raise ToolFailure("grounding_failure", "Selected operands are not largest then second-largest in evidence")
    suffix = plan_unit(code, op, question)
    lhs = compile_plan(op, selected)
    expression = parse_expression(lhs)
    result = outcome(expression, op in ROUNDED)
    return issued(evidence_text, lhs, result, suffix, expression.value, plan)


def issued(evidence_text, formula, answer, suffix, exact, plan=None):
    text = f"<evidence>{evidence_text}</evidence>\n<calculation>{formula} = {answer}{suffix}</calculation>\n<answer>{answer}{suffix}</answer>"
    return {"status": "success", "completion": text, "formula": formula, "exact_result": str(exact),
            "display_result": answer + suffix, "plan": plan}


def execute(variant, completion, question):
    tool = {"T1": t1, "T2": t2}[variant]
    try:
        return tool(completion, question)
    except ToolFailure as error:
        return {"status": error.code, "reason": str(error), "completion": completion}
    except (ArithmeticError, ValueError) as error:
        return {"status": "execution_failure", "reason": str(error), "completion": completion}
