"""Expose typed answer, evidence, calculation and format rewards to ms-swift."""

import sys
from pathlib import Path

from swift.rewards import ORM, orms

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from chartqa.evaluation.chart_metrics import grade_completion


class ComponentReward(ORM):
    component = ""

    def __call__(self, completions, solution, answer_type, evidence, calculation, **kwargs):
        rewards = []
        for reply, gold, kind, cells, expression in zip(
            completions, solution, answer_type, evidence, calculation, strict=True,
        ):
            reference = {cell["key"]: cell["value"] for cell in cells}
            grades = grade_completion(reply, gold, kind, reference, expression)
            rewards.append(float(bool(grades[self.component])))
        return rewards


class AnswerReward(ComponentReward):
    component = "answer"


class EvidenceReward(ComponentReward):
    component = "evidence"


class CalculationReward(ComponentReward):
    component = "calculation"


class FormatReward(ComponentReward):
    component = "format"


orms.update({
    "chartqa_answer": AnswerReward, "chartqa_evidence": EvidenceReward,
    "chartqa_calculation": CalculationReward, "chartqa_format": FormatReward,
})
