import sys
import unittest
from collections import Counter
from decimal import Decimal
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from chartqa.data.chart_build import balance_arithmetic, replace_samples, sample_record  # noqa: E402
from chartqa.data.chart_questions import Question, evaluate  # noqa: E402
from chartqa.data.chart_review_status import review_summary  # noqa: E402
from chartqa.data.chart_spec import make_chart  # noqa: E402


class ArithmeticRebalanceTests(unittest.TestCase):
    def test_match_pair_and_control_operations_with_fixed_images_and_values(self):
        charts, training, controls = {}, [], []
        for index in range(3):
            values = tuple((Decimal(value + index),) for value in (10, 23, 31, 25, 19))
            chart = make_chart(f"chart_{index}", "bar", {"kind": "synthetic"}, "Example", tuple("ABCDE"),
                               ("Sample",), values, "units", "Category", "Value", 0)
            charts[chart.chart_id] = chart
            edit_cell = 4 if index == 0 else 0
            modified = tuple((value + (5 if i == edit_cell else 0),) for i, (value,) in enumerate(values))
            question = Question("subtract", ((0, 0), (1, 0)))
            control = Question("subtract", ((2, 0), (3, 0)))
            original = evaluate(chart, question, values)
            gold = evaluate(chart, control, values)
            for variant, table in (("original", values), ("counterfactual", modified)):
                training.append(sample_record(chart, "sft", 1, question, evaluate(chart, question, table), modified,
                                              "single_value", index != 0, original, variant))
            controls.append(sample_record(chart, "sft_original_control", 1, control, gold, None, None, None, gold,
                                          "control"))
        quota = {"subtract": 1, "sum": 1, "mean": 1}
        updates, extra = balance_arithmetic(charts, training, controls, 42, quota)
        updated = replace_samples(training, updates)
        for variant in ("original", "counterfactual"):
            self.assertEqual(Counter(row["operation"] for row in updated if row["variant_type"] == variant), quota)
        for old, new in zip(training, updated, strict=True):
            for field in ("sample_id", "image", "original_data", "modified_data", "modification_type", "answer_changed"):
                self.assertEqual(old[field], new[field])
        for original, edited, control in zip(updated[::2], updated[1::2], replace_samples(controls, extra), strict=True):
            self.assertEqual(original["operation"], control["operation"])
            self.assertNotEqual(original["question"], control["question"])
            self.assertEqual(original["answer"] != edited["answer"], original["answer_changed"])

    def test_waiver_counts_as_covered_without_a_manual_pass(self):
        decisions = {"unchanged_a": True, "unchanged_b": True, "revised": None}
        self.assertEqual(review_summary(decisions, minimum=3)["status"], "pending")
        self.assertEqual(review_summary(decisions, {"revised"}, minimum=3), {
            "status": "waived", "reviewed": 2, "total": 3, "correct": 2, "accuracy": 1.0, "waived": 1,
        })
