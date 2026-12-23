"""Regression tests for the V4 E4-C scoring crash.

chartqapro_1730 wrote two <calculation> blocks.  ``field(completion, "calculation")``
returns None unless exactly one block exists, so ``t1`` called ``.strip()`` on None
and scoring died with AttributeError.  The fix sends an empty calculation (None or
blank after strip) to the existing no-arithmetic branch.  Everything else -- a
single ``none`` field, a valid expression, an invalid expression, a completion that
fails the three-field structure check -- keeps its previous result.
"""

import unittest

from chartqa.evaluation.chart_metrics import STRUCTURE, field
from chartqa.tools.calculator import execute
from chartqa.tools.router import parsed, tool_outcome

QUESTION = "What is the difference between A and B?"
EVIDENCE = '<evidence>{"A": 7, "B": 4}</evidence>\n'


class MissingCalculationTests(unittest.TestCase):
    def test_ambiguous_duplicate_calculation_follows_the_none_path(self):
        doubled = (EVIDENCE + "<calculation>7 - 4 = 2</calculation>\n"
                   "<calculation>7 - 4 = 2</calculation>\n<answer>3</answer>")
        self.assertIsNone(field(doubled, "calculation"))
        self.assertTrue(STRUCTURE.fullmatch(doubled))
        self.assertEqual(execute("T1", doubled, QUESTION),
                         {"status": "no_arithmetic", "completion": doubled})
        outcome = tool_outcome(doubled, QUESTION)
        self.assertEqual(outcome["status"], "no_arithmetic")
        self.assertEqual(outcome["completion"], doubled)
        self.assertFalse(outcome["has_formula_to_try"])
        self.assertFalse(outcome["fallback"])

    def test_empty_and_whitespace_calculation_do_not_crash(self):
        for block in ("<calculation></calculation>", "<calculation>   </calculation>"):
            completion = EVIDENCE + block + "\n<answer>3</answer>"
            outcome = tool_outcome(completion, QUESTION)
            self.assertEqual(outcome["status"], "no_arithmetic", block)
            self.assertEqual(outcome["completion"], completion)
            self.assertFalse(outcome["fallback"])

    def test_missing_or_broken_structure_is_still_a_parse_failure(self):
        for completion in (EVIDENCE + "<answer>3</answer>", "34"):
            outcome = tool_outcome(completion, QUESTION)
            self.assertEqual(outcome["status"], "parse_failure", completion)
            self.assertEqual(outcome["completion"], completion)
            self.assertTrue(outcome["fallback"])

    def test_normal_scoring_is_unchanged(self):
        written = EVIDENCE + "<calculation>7 - 4 = 2</calculation>\n<answer>2</answer>"
        outcome = tool_outcome(written, QUESTION)
        self.assertEqual(outcome["status"], "success")
        self.assertEqual(parsed(outcome["completion"])["answer"], "3")

        none = EVIDENCE + "<calculation>none</calculation>\n<answer>7</answer>"
        outcome = tool_outcome(none, QUESTION)
        self.assertEqual(outcome["status"], "no_arithmetic")
        self.assertEqual(outcome["completion"], none)
        self.assertFalse(outcome["has_formula_to_try"])

        broken = EVIDENCE + "<calculation>not an expression</calculation>\n<answer>2</answer>"
        self.assertEqual(tool_outcome(broken, QUESTION)["status"], "parse_failure")


if __name__ == "__main__":
    unittest.main()