import importlib.util
import random
import sys
import tempfile
import types
import unittest
from collections import Counter
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chartqa.data.chart_interventions import changed_cells, construct_pair  # noqa: E402
from chartqa.data.chart_questions import TASKS  # noqa: E402
from chartqa.data.chart_records import jsonl  # noqa: E402
from chartqa.data.chart_spec import parse_number, synthetic_chart  # noqa: E402
from chartqa.evaluation.chart_benchmarks import official_correct  # noqa: E402
from chartqa.evaluation.chart_metrics import grade_completion, score_pairs  # noqa: E402
from chartqa.training.chart_grpo import DIFFICULTIES, select_exact  # noqa: E402


class ScoringRegressionTests(unittest.TestCase):
    def test_parsing_and_official_tolerance(self):
        self.assertEqual(parse_number("1 000.50"), Decimal("1000.5"))
        self.assertEqual(parse_number(".5"), Decimal("0.5"))
        self.assertIsNone(parse_number("1+2"))
        self.assertTrue(official_correct("YES", "yes"))
        self.assertFalse(official_correct("0", "0.0"))
        self.assertTrue(official_correct("100", "104"))
        self.assertFalse(official_correct("100", "106"))

    def test_wrong_evidence_and_calculation_do_not_get_credit_for_correct_answer(self):
        result = grade_completion(
            '<evidence>{"A": 12, "A": 20}</evidence><calculation>1+1=2</calculation><answer>10</answer>',
            "10", "number", {"A": "20", "B": "30"}, "abs(20 - 30) = 10",
        )
        self.assertTrue(result["answer"])
        self.assertFalse(result["evidence"])
        self.assertFalse(result["calculation"])
        self.assertFalse(result["format"])

    def test_rewards_match_the_public_grpo_plugin(self):
        rewards = types.ModuleType("swift.rewards")
        rewards.ORM = object
        rewards.orms = {}
        path = ROOT / "scripts/chartqa_rewards.py"
        spec = importlib.util.spec_from_file_location("chartqa_test_rewards", path)
        plugin = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"swift.rewards": rewards}):
            spec.loader.exec_module(plugin)
        first = '<evidence>{"A": 20, "B": 30}</evidence><calculation>abs(20 − 30) = 10</calculation><answer>10</answer>'
        second = '<evidence>{"A": 20, "B": 30}</evidence><calculation>abs(20 - 30) = 10</calculation><answer>11</answer>'
        inputs = {
            "solution": ["10", "10"], "answer_type": ["number", "number"],
            "evidence": [[{"key": "A", "value": "20"}, {"key": "B", "value": "30"}]] * 2,
            "calculation": ["abs(20 - 30) = 10"] * 2,
        }
        for kind in ("answer", "evidence", "calculation", "format"):
            expected = [1.0, 0.0] if kind == "answer" else [1.0, 1.0]
            with self.subTest(kind=kind):
                self.assertEqual(rewards.orms[f"chartqa_{kind}"]()([first, second], **inputs), expected)

    def test_pair_and_invariance_metrics(self):
        rows, replies = [], []
        for name, cf_gold in (("changed", "20"), ("same", "10")):
            for variant, gold in (("original", "10"), ("counterfactual", cf_gold)):
                key = f"{name}_{variant}"
                rows.append({
                    "sample_id": key, "role": "test", "variant_type": variant, "answer": gold,
                    "answer_type": "number", "original_answer": "10", "answer_changed": name == "changed",
                    "evidence": [{"key": "A", "value": gold}], "calculation": None, "pair_id": name,
                    "chart_type": "bar", "question_type": "lookup", "source_kind": "synthetic",
                    "modification_type": "single_value",
                })
                replies.append({"sample_id": key, "completion": '<evidence>{"A": 10}</evidence>'
                                "<calculation>none</calculation><answer>10</answer>"})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            predictions = root / "predictions.jsonl"
            jsonl(root / "master.jsonl", rows)
            jsonl(root / "test_inputs.jsonl", [{"sample_id": row["sample_id"]} for row in rows])
            jsonl(predictions, replies)
            metrics = score_pairs(root, [predictions])["metrics"]
        self.assertEqual(metrics["pair_accuracy"]["accuracy"], .5)
        self.assertEqual(metrics["stale_answer_rate"]["accuracy"], 1)
        self.assertEqual(metrics["invariance_accuracy"]["accuracy"], 1)
        self.assertEqual(metrics["calculation_accuracy"]["total"], 0)

    def test_invariant_pie_edits_preserve_total_and_question_evidence(self):
        rng = random.Random(42)
        chart = synthetic_chart(1, "pie", rng)
        query, edited, before, after = construct_pair(chart, "lookup", "multiple_values", False, rng, set())
        changed = changed_cells(chart.values, edited)
        self.assertEqual(sum(row[0] for row in edited), 100)
        self.assertEqual(len(changed), 2)
        self.assertTrue(changed.isdisjoint(query.cells))
        self.assertEqual(before, after)

    def test_grpo_enforces_difficulty_task_and_variant_quotas_together(self):
        rows = [
            {"question_type": task, "difficulty": difficulty, "variant_type": variant, "reward_variance": .25}
            for task in TASKS for difficulty in DIFFICULTIES for variant in ("original", "counterfactual")
            for _ in range(4)
        ]
        selected = select_exact(rows, 20, mixed=True)
        self.assertEqual(Counter(row["difficulty"] for row in selected), {"easy": 4, "medium": 10, "hard": 6})
        self.assertEqual(Counter(row["variant_type"] for row in selected), {"original": 10, "counterfactual": 10})
        self.assertEqual(Counter(row["question_type"] for row in selected), dict(zip(TASKS, (1, 1, 3, 5, 4, 2, 4))))


if __name__ == "__main__":
    unittest.main()
