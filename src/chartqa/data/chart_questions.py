"""Deterministic question programs, evidence and answers for ChartSpec tables."""

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP

from chartqa.data.chart_spec import number_text


TASKS = ("lookup", "extreme", "comparison", "arithmetic", "ratio", "trend", "multi_step")
OPERATIONS = {
    "lookup": ("lookup",), "extreme": ("highest", "lowest"),
    "comparison": ("greater", "rank_ascending"), "arithmetic": ("subtract", "sum", "mean"),
    "ratio": ("share", "growth"), "trend": ("trend",),
    "multi_step": ("top_gap", "total_gap", "above_mean"),
}
ROUNDING = " Round to two decimal places if needed."


@dataclass(frozen=True, slots=True)
class Question:
    operation: str
    cells: tuple

    @property
    def task(self):
        return next(task for task, operations in OPERATIONS.items() if self.operation in operations)

    def as_dict(self):
        return {"operation": self.operation, "cells": [list(cell) for cell in self.cells]}

    @classmethod
    def from_dict(cls, row):
        return cls(row["operation"], tuple(tuple(cell) for cell in row["cells"]))

    def text(self, chart):
        names = [f'"{chart.key(cell)}"' for cell in self.cells]
        group = ", ".join(names)
        a = names[0]
        op = self.operation
        if op == "lookup":
            return f"What is the value for {a}?"
        if op in {"highest", "lowest"}:
            return f"Which entry has the {op} value among {group}?"
        if op == "greater":
            return f"Is the value for {a} greater than the value for {names[1]}? Answer Yes or No."
        if op == "rank_ascending":
            return f"Rank {group} from lowest to highest by value. Separate entries with |."
        if op == "subtract":
            return f"What is the absolute difference between the values for {a} and {names[1]}?"
        if op == "sum":
            return f"What is the sum of the values for {group}?"
        if op == "mean":
            return f"What is the mean of the values for {group}?" + ROUNDING
        if op == "share":
            return f"What percentage of the combined value for {group} is contributed by {a}?" + ROUNDING
        if op == "growth":
            return (f"What is the signed percentage change from the value for {a} to the value for "
                    f"{names[1]}?" + ROUNDING)
        if op == "trend":
            return (f"Considering {group} in that order, is the sequence strictly increasing, "
                    "strictly decreasing, or neither? Answer increasing, decreasing, or neither.")
        if op == "top_gap":
            return f"What is the difference between the largest two values among {group}?"
        if op == "total_gap":
            return (f"What is the absolute difference between the sum for {a} and {names[1]}, and the sum "
                    f"for {names[2]} and {names[3]}?")
        if op == "above_mean":
            return f"How many entries among {group} are strictly above the mean of those entries?"
        raise ValueError(f"Unknown question operation {op}")


@dataclass(frozen=True, slots=True)
class Gold:
    answer: str
    answer_type: str
    evidence: dict
    calculation: str | None


def trend(values):
    if all(a < b for a, b in zip(values, values[1:])):
        return "increasing"
    if all(a > b for a, b in zip(values, values[1:])):
        return "decreasing"
    return "neither"


def evaluate(chart, question, data):
    op = question.operation
    cells = question.cells
    values = [data[i][j] for i, j in cells]
    names = [chart.key(cell) for cell in cells]
    evidence = {name: number_text(value) for name, value in zip(names, values, strict=True)}
    a = values[0]
    answer_type = "number"
    expression = None
    if op == "lookup":
        answer = a
    elif op in {"highest", "lowest"}:
        result = (max if op == "highest" else min)(values)
        if values.count(result) != 1:
            raise ValueError("Tied extremum")
        answer, answer_type = names[values.index(result)], "label"
    elif op == "greater":
        answer, answer_type = ("Yes" if a > values[1] else "No"), "boolean"
    elif op == "rank_ascending":
        if len(set(values)) != len(values):
            raise ValueError("Tied rank")
        answer = " | ".join(name for value, name in sorted(zip(values, names, strict=True)))
        answer_type = "ranking"
    elif op == "trend":
        answer, answer_type = trend(values), "trend"
    else:
        operands = list(map(number_text, values))
        if op == "subtract":
            answer = abs(a - values[1])
            expression = f"abs({operands[0]} - {operands[1]})"
        elif op == "sum":
            answer = sum(values)
            expression = " + ".join(operands)
        elif op == "mean":
            answer = sum(values) / len(values)
            expression = f"({' + '.join(operands)}) / {len(values)}"
        elif op == "share":
            total = sum(values)
            if min(values) < 0 or total <= 0:
                raise ValueError("A share needs nonnegative operands and a positive total")
            answer = 100 * a / total
            expression = f"{operands[0]} / ({' + '.join(operands)}) * 100"
            answer_type = "percentage"
        elif op == "growth":
            if a <= 0:
                raise ValueError("Percentage change needs a positive starting value")
            answer = 100 * (values[1] - a) / a
            expression = f"({operands[1]} - {operands[0]}) / {operands[0]} * 100"
            answer_type = "percentage"
        elif op == "top_gap":
            largest, second = sorted(values, reverse=True)[:2]
            answer = largest - second
            expression = f"{number_text(largest)} - {number_text(second)}"
        elif op == "total_gap":
            answer = abs(sum(values[:2]) - sum(values[2:]))
            expression = f"abs(({operands[0]} + {operands[1]}) - ({operands[2]} + {operands[3]}))"
        elif op == "above_mean":
            total = sum(values)
            answer = Decimal(sum(value * len(values) > total for value in values))
            expression = f"count_above_mean({', '.join(operands)})"
        else:
            raise ValueError(f"Unknown question operation {op}")
    if isinstance(answer, Decimal):
        if op in {"share", "growth", "mean"}:
            answer = answer.quantize(Decimal(".01"), rounding=ROUND_HALF_UP)
        answer = number_text(answer)
    return Gold(answer, answer_type, evidence, f"{expression} = {answer}" if expression else None)


def question_candidates(chart, task, rng, count=48, compact=False):
    """Sample diverse, unambiguous programs for a chart and task."""
    operations = OPERATIONS[task]
    if task == "ratio" and chart.chart_type == "pie":
        operations = ("share",)
    cells = chart.cells
    seen = set()
    for i in range(count):
        op = operations[i % len(operations)]
        if op == "trend":
            if not chart.ordered:
                return
            width = 3 if compact or rng.random() < .8 else 4
            series = rng.randrange(len(chart.series))
            if not compact and rng.random() < .35:
                indexes = sorted(rng.sample(range(len(chart.categories)), width))
            else:
                start = rng.randrange(len(chart.categories) - width + 1)
                indexes = range(start, start + width)
            selected = [(index, series) for index in indexes]
        else:
            sizes = {
                "lookup": 1, "greater": 2, "rank_ascending": 3, "subtract": 2,
                "highest": 3, "lowest": 3, "sum": 2, "mean": 3,
                "share": 2 if compact else 3, "growth": 2, "top_gap": 3,
                "total_gap": 4, "above_mean": 3 if compact else 4,
            }
            width = sizes[op]
            if width > len(cells):
                continue
            if task == "extreme" and not compact and rng.random() < .3:
                width = min(len(cells), 5)
            selected = rng.sample(cells, width)
            if op == "growth" and chart.ordered:
                series = rng.randrange(len(chart.series))
                selected = sorted(rng.sample([(idx, series) for idx in range(len(chart.categories))], 2))
        if op == "share":
            selected = selected[:1] + sorted(selected[1:])
        elif op == "total_gap":
            selected = sorted(sorted(selected[start:start + 2]) for start in (0, 2))
            selected = selected[0] + selected[1]
        elif op not in {"greater", "growth"}:
            selected.sort()
        question = Question(op, tuple(selected))
        if question in seen:
            continue
        seen.add(question)
        try:
            evaluate(chart, question, chart.values)
        except ValueError:
            continue
        yield question
