import unittest
from chartqa.tools.adaptive import adaptive_outcome


class AdaptiveTest(unittest.TestCase):
    def test_order_verification(self):
        from chartqa.tools.verify_order import verified_outcome, relation
        raw = '<evidence>{"June":4,"May":5}</evidence><calculation>none</calculation><answer>No</answer>'
        question = 'Is "May" greater than "June"?'
        self.assertEqual(verified_outcome(raw, question)["display_result"], "Yes")
        self.assertIsNone(relation(question, {"May": 5, "April": 4}))
        self.assertIsNone(relation('Which entry has the lowest value among "x", "y"?', {"x": 1, "y": 1}))
        self.assertIsNone(relation('Is "May" greater than "June" by two?', {"May": 5, "June": 4}))
        self.assertEqual(relation('Rank "x", "y" from lowest to highest by value. Separate entries with |.',
                                  {"x": 4, "y": -2}), "y | x")

    def test_routing(self):
        for q, expr, answer, expected in [
            ("What is the sum?", "39 + 26 = 64", "64", "calculate"),
            ("Is the sum over 60?", "39 + 26 = 65", "yes", "non_scalar_or_unit"),
            ("In which year was the gap smallest?", "39 - 26 = 13", "2017", "intermediate_or_unit"),
            ("What is the sum?", "39 + 27 = 65", "65", "unbound_operand"),
            ("What is the total?", "39 + 26 = 65", "65%", "non_scalar_or_unit"),
            ("What is the mean?", "(39+26)/3 = 21", "21", "mean_denominator"),
            ("Is the sum greater than 10?", "39+26 = 65", "65", "non_numeric_intent"),
        ]:
            with self.subTest(q=q, answer=answer):
                raw = '<evidence>{"x":39,"y":26}</evidence>' + f"<calculation>{expr}</calculation><answer>{answer}</answer>"
                result = adaptive_outcome(raw, q)
                self.assertEqual(result["decision"], expected)
                if expected == "calculate":
                    self.assertEqual(result["display_result"], "65")
                else:
                    self.assertEqual(result["completion"], raw)
                    self.assertFalse(result["called"])
