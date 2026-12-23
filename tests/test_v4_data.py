import copy
import json
import random
import tempfile
import unittest
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

from chartqa.data.chart_records import PROMPT, swift_input
from chartqa.rewards.arithmetic import parse_expression, signature
from chartqa.training.gkd import data as v4


class V4DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="chartqa-v4-data-")
        cls.output = Path(cls.temp.name)
        cls.report = v4.build(output_dir=cls.output)
        cls.train = v4.read_jsonl(cls.output / v4.TRAIN_FILE)
        cls.dev = v4.read_jsonl(cls.output / v4.DEV_FILE)
        cls.master = v4.read_jsonl(v4.DATA_ROOT / "sft_master.jsonl")
        cls.by_id = {row["sample_id"]: row for row in cls.master}
        cls.dev_master = v4.read_jsonl(v4.DATA_ROOT / "dev_master.jsonl")
        cls.dev_by_id = {row["sample_id"]: row for row in cls.dev_master}
        cls.dev_inputs = v4.read_jsonl(v4.DEV_INPUTS)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_coverage_report(self):
        report = self.report
        self.assertEqual(report["seed"], 42)
        self.assertEqual(report["source_rows"], 16000)
        self.assertEqual(report["table_available"], 16000)
        self.assertEqual(report["evidence_available"], 16000)
        self.assertEqual(report["expression_available"], 8400)
        self.assertEqual(report["intersection_available"], 8400)
        self.assertAlmostEqual(report["intersection_coverage"], 0.525)
        self.assertEqual(report["counterfactual_pairs_checked"], 4000)
        self.assertEqual(report["protected_removed"], 0)
        self.assertEqual(set(report["protected_key_counts"].values()), {551})
        self.assertEqual(report["train_rows"], 8400)
        self.assertAlmostEqual(report["train_coverage"], 0.525)
        self.assertEqual(report["train_coverage_of_intersection"], 1.0)
        self.assertEqual(report["train_variants"], {"counterfactual": 2100, "original": 4200, "redraw": 2100})
        self.assertEqual(report["train_operations"], {
            "above_mean": 800, "growth": 1600, "mean": 1000, "share": 1600,
            "subtract": 1200, "sum": 1000, "top_gap": 600, "total_gap": 600,
        })
        self.assertEqual(report["dev_source_rows"], 600)
        self.assertEqual(report["dev_rows"], 128)
        for key in ("table", "evidence"):
            self.assertEqual(report["dev_" + key + "_available"], 128)
            self.assertEqual(report["dev_" + key + "_coverage"], 1.0)
        self.assertEqual(report["dev_expression_available"], 64)
        self.assertEqual(report["dev_expression_blank"], 64)
        self.assertEqual(report["dev_expression_coverage"], 0.5)

    def test_train_schema_and_student_prompt(self):
        self.assertEqual(len(self.train), 8400)
        self.assertEqual(len({row["sample_id"] for row in self.train}), 8400)
        for row in self.train:
            self.assertEqual(tuple(row), v4.FIELDS)
            self.assertEqual(set(row), set(v4.FIELDS))
            for key in ("table", "evidence", "expression"):
                self.assertIsInstance(row[key], str)
                self.assertTrue(row[key])
            self.assertNotIn("=", row["expression"])
            source = self.by_id[row["sample_id"]]
            self.assertEqual(row["messages"], swift_input(source)["messages"])
            self.assertEqual(len(row["messages"]), 1)
            self.assertEqual(row["messages"][0]["role"], "user")
            self.assertTrue(row["messages"][0]["content"].startswith("<image>\n"))
            self.assertTrue(row["messages"][0]["content"].endswith(PROMPT))
            self.assertEqual(row["images"], [str((v4.DATA_ROOT / source["image"]).resolve())])
            self.assertEqual(len(row["images"]), 1)
            self.assertTrue(Path(row["images"][0]).is_absolute())
            self.assertTrue(Path(row["images"][0]).is_file())
            self.assertIsInstance(json.loads(row["table"]), dict)
            self.assertIsInstance(json.loads(row["evidence"]), dict)

    def test_train_selection_and_seed_42_shuffle(self):
        protected = v4.protected_index(v4.DATA_ROOT)
        expected = []
        for row in self.master:
            fields = v4.teacher_fields(row)
            if all(fields.values()) and not v4.is_protected(row, protected):
                expected.append(row["sample_id"])
        random.Random(42).shuffle(expected)
        self.assertEqual([row["sample_id"] for row in self.train], expected)
        self.assertFalse(any(v4.is_protected(self.by_id[row["sample_id"]], protected) for row in self.train))
        self.assertEqual(Counter(self.by_id[row["sample_id"]]["variant_type"] for row in self.train),
                         Counter({"original": 4200, "counterfactual": 2100, "redraw": 2100}))
        for row in self.train:
            self.assertIn(self.by_id[row["sample_id"]]["operation"], v4.ARITHMETIC_OPERATIONS)

    def test_dev_is_original_128_with_unsupported_expression_blank(self):
        self.assertEqual(len(self.dev), 128)
        self.assertEqual([row["sample_id"] for row in self.dev],
                         [row["sample_id"] for row in self.dev_inputs[:128]])
        for row, entry in zip(self.dev, self.dev_inputs[:128], strict=True):
            source = self.dev_by_id[row["sample_id"]]
            self.assertEqual(tuple(row), v4.FIELDS)
            self.assertEqual(row["messages"], entry["messages"])
            self.assertEqual(row["messages"], swift_input(source)["messages"])
            self.assertEqual(row["images"], [str((v4.DATA_ROOT / source["image"]).resolve())])
            self.assertTrue(row["table"])
            self.assertTrue(row["evidence"])
            fields = v4.teacher_fields(source)
            self.assertEqual(row["table"], fields["table"])
            self.assertEqual(row["evidence"], fields["evidence"])
            self.assertEqual(row["expression"], fields["expression"])
            if source["calculation"] is None:
                self.assertEqual(row["expression"], "")
                self.assertIn(source["operation"], v4.NON_ARITHMETIC_OPERATIONS)
            else:
                self.assertTrue(row["expression"])
                self.assertNotIn("=", row["expression"])
        ops = Counter(self.dev_by_id[row["sample_id"]]["operation"] for row in self.dev)
        self.assertEqual(dict(ops), {"trend": 64, "growth": 62, "total_gap": 2})
        self.assertEqual(sum(not row["expression"] for row in self.dev), 64)
        self.assertEqual(sum(bool(row["expression"]) for row in self.dev), 64)

    def test_counterfactual_uses_post_intervention_table_and_evidence(self):
        for row in self.train:
            source = self.by_id[row["sample_id"]]
            table = json.loads(row["table"])
            expected_table = (source["modified_data"] if source["variant_type"] == "counterfactual"
                              else source["original_data"])
            self.assertEqual(table, expected_table)
            self.assertEqual(row["table"], v4.teacher_fields(source)["table"])
            if source["variant_type"] == "counterfactual":
                self.assertNotEqual(table, source["original_data"])
            evidence = json.loads(row["evidence"], parse_float=Decimal, parse_int=Decimal)
            self.assertEqual(list(evidence), [item["key"] for item in source["evidence"]])
            for item in source["evidence"]:
                value = Fraction(item["value"])
                self.assertEqual(Fraction(evidence[item["key"]]), value)
                self.assertEqual(Fraction(str(table[item["key"]])), value)
            self.assertEqual(row["evidence"], v4.teacher_fields(source)["evidence"])

    def test_expression_is_unevaluated_grounded_and_correct(self):
        for row in self.train:
            source = self.by_id[row["sample_id"]]
            expression = row["expression"]
            self.assertNotIn("=", expression)
            self.assertEqual(expression, source["calculation"].partition("=")[0].strip())
            parsed = parse_expression(expression)
            expected = v4._expected_expression(source["operation"], [item["value"] for item in source["evidence"]])
            self.assertEqual(signature(parsed), signature(expected))
            shown = v4.half_up(parsed.value, 2) if source["operation"] in v4.ROUNDED_OPERATIONS else parsed.value
            self.assertEqual(Fraction(source["answer"]), shown)
            self.assertEqual(Fraction(source["calculation"].partition("=")[2].strip()), shown)

    def test_invalid_cf_evidence_or_expression_is_rejected(self):
        cf = next(row for row in self.master if row["variant_type"] == "counterfactual"
                  and row["calculation"] is not None and row["answer_changed"] is True)
        original = next(row for row in self.master if row["variant_type"] == "original"
                        and row["pair_id"] == cf["pair_id"])
        bad = copy.deepcopy(cf)
        bad["evidence"] = copy.deepcopy(original["evidence"])
        with self.assertRaises(ValueError):
            v4.teacher_fields(bad)
        bad = copy.deepcopy(cf)
        bad["modified_data"] = {}
        with self.assertRaises(ValueError):
            v4.teacher_fields(bad)
        arithmetic = next(row for row in self.master if row["operation"] == "sum" and row["calculation"] is not None)
        bad = copy.deepcopy(arithmetic)
        left, _, _ = bad["calculation"].partition("=")
        bad["calculation"] = left + " = 99999999"
        with self.assertRaises(ValueError):
            v4.teacher_fields(bad)
        bad = copy.deepcopy(arithmetic)
        bad["calculation"] = bad["answer"] + " = " + bad["answer"]
        with self.assertRaises(ValueError):
            v4.teacher_fields(bad)
        bad = copy.deepcopy(arithmetic)
        bad["calculation"] = None
        with self.assertRaises(ValueError):
            v4.teacher_fields(bad)
        non_arithmetic = next(row for row in self.master if row["calculation"] is None)
        self.assertEqual(v4.teacher_fields(non_arithmetic)["expression"], "")
        bad = copy.deepcopy(non_arithmetic)
        bad["calculation"] = "1 = 1"
        with self.assertRaises(ValueError):
            v4.teacher_fields(bad)

    def test_repeat_is_idempotent_and_protects_existing_content(self):
        names = (v4.TRAIN_FILE, v4.DEV_FILE)
        before = {name: (self.output / name).read_bytes() for name in names}
        self.assertEqual(v4.build(output_dir=self.output), self.report)
        self.assertEqual({name: (self.output / name).read_bytes() for name in names}, before)
        with tempfile.TemporaryDirectory(prefix="chartqa-v4-write-") as directory:
            path = Path(directory) / "rows.jsonl"
            self.assertTrue(v4.write_jsonl(path, [{"a": 1}]))
            self.assertFalse(v4.write_jsonl(path, [{"a": 1}]))
            with self.assertRaises(FileExistsError):
                v4.write_jsonl(path, [{"a": 2}])
            self.assertEqual(path.read_text(encoding="utf-8"), '{"a":1}\n')
            self.assertTrue(v4.write_jsonl(path, [{"a": 2}], overwrite=True))
            self.assertEqual(path.read_text(encoding="utf-8"), '{"a":2}\n')


if __name__ == "__main__":
    unittest.main()
