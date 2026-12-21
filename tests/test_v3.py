import unittest
from unittest.mock import patch

from chartqa.data.counterfactual import main
from chartqa.infrastructure.runtime import ROOT, resolve, select
from chartqa.rewards.reward_v2 import WEIGHT_CANDIDATES
from chartqa.tools.router import parsed, tool_outcome


class V3(unittest.TestCase):
    def experiment(self, name):
        return resolve(ROOT / "configs/experiments" / (name + ".yaml"))

    def test_budget(self):
        h3 = self.experiment("sft_h3")["training"]
        self.assertEqual((h3["stop"], h3["swift"]["max_steps"]), (750, 1000))
        for name in ("smoke", "smoke_grpo"):
            self.assertEqual(self.experiment(name)["training"]["swift"]["max_steps"], 3)

    def test_grpo(self):
        cfg = self.experiment("grpo50")
        self.assertEqual(cfg["rewards"], WEIGHT_CANDIDATES["answer_first"])
        flags = cfg["training"]["swift"]
        self.assertFalse(flags["use_vllm"])
        self.assertEqual(flags["max_steps"], 50)
        self.assertEqual(flags["num_generations"], 8)

    def test_router(self):
        completion = '<evidence>{"A": 7, "B": 4}</evidence>\n<calculation>7 - 4 = 2</calculation>\n<answer>2</answer>'
        self.assertEqual(parsed(tool_outcome(completion, "What is the difference?")["completion"])["answer"], "3")
        self.assertEqual(tool_outcome("unstructured", "?")["completion"], "unstructured")

    @patch.dict("os.environ", {"CHARTQA_GPU": ""})
    @patch("chartqa.infrastructure.runtime.devices")
    def test_recheck(self, devices):
        pool = [("busy", 50000, 80), ("shared", 35000, 2)]
        devices.return_value = pool
        self.assertEqual(select(1, 30000), "shared")
        devices.side_effect = [pool, pool[:1]]
        with self.assertRaises(ValueError):
            select(1, 30000)

    def test_legacy_alias(self):
        from chartqa.data import chart_render
        from chartqa.data.rendering import chart_render as implementation
        self.assertIs(chart_render, implementation)
        self.assertTrue(callable(main))
