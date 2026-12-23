import copy
import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from chartqa.data.chart_records import PROMPT


HAS_TORCH = find_spec("torch") is not None
if HAS_TORCH:
    from chartqa.training.gkd import worker
else:  # pragma: no cover - keeps pure-data environments collectable
    worker = None


def make_row(tmpdir, index=0, **updates):
    image = Path(tmpdir) / f"image_{index}.png"
    image.write_bytes(b"unit-test-image-placeholder")
    row = {
        "sample_id": f"sample_{index}",
        "messages": [{"role": "user", "content": f"<image>\nQuestion {index}?\n{PROMPT}"}],
        "images": [str(image.resolve())],
        "table": '{"A": "1", "B": "2"}',
        "evidence": '{"A": "1", "B": "2"}',
        "expression": "2 - 1",
    }
    row.update(updates)
    return row


def write_rows(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="\n") as target:
        for row in rows:
            target.write(json.dumps(row, ensure_ascii=False) + "\n")


@unittest.skipUnless(HAS_TORCH, "requires training environment")
class GKDWorkerAlgorithmTest(unittest.TestCase):
    def test_teacher_conditions_are_exact_and_do_not_mutate_student(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            row = make_row(tmpdir)
            original = copy.deepcopy(row)
            original_content = row["messages"][0]["content"]
            for exp in worker.EXPERIMENTS:
                content = worker.build_teacher_content(original_content, row, exp)
                messages = worker.build_teacher_messages(row, exp)
                self.assertEqual(len(messages), 1)
                self.assertEqual(messages[0]["content"], content)
                self.assertEqual(row, original)
                if exp == "E2":
                    self.assertEqual(content, original_content)
                    continue
                self.assertTrue(content.endswith(PROMPT))
                self.assertTrue(content.startswith("<image>\nQuestion 0?"))
            self.assertIn("Full table:\n" + row["table"], worker.build_teacher_content(original_content, row, "E3"))
            self.assertIn("Full table:\n" + row["table"], worker.build_teacher_content(original_content, row, "E4"))
            self.assertIn("Full table:\n" + row["table"], worker.build_teacher_content(original_content, row, "E7"))
            e5 = worker.build_teacher_content(original_content, row, "E5")
            self.assertIn("Relevant evidence:\n" + row["evidence"], e5)
            self.assertNotIn("Full table:", e5)
            self.assertNotIn("Correct unevaluated expression:", e5)
            e6 = worker.build_teacher_content(original_content, row, "E6")
            self.assertIn("Relevant evidence:\n" + row["evidence"], e6)
            self.assertIn("Correct unevaluated expression:\n" + row["expression"], e6)
            self.assertNotIn("Full table:", e6)
            for exp in ("E3", "E4", "E7"):
                content = worker.build_teacher_content(original_content, row, exp)
                self.assertNotIn("Relevant evidence:", content)
                self.assertNotIn("Correct unevaluated expression:", content)

    def test_e6_skips_blank_expression_without_inventing_one(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            row = make_row(tmpdir, expression="")
            content = worker.build_teacher_content(row["messages"][0]["content"], row, "E6")
            self.assertIn("Relevant evidence:", content)
            self.assertNotIn("Correct unevaluated expression:", content)
            self.assertTrue(content.endswith(PROMPT))

    def test_teacher_kinds(self):
        self.assertEqual(worker._teacher_kind("E2"), "frozen_7b")
        self.assertEqual(worker._teacher_kind("E3"), "self")
        self.assertEqual(worker._teacher_kind("E4"), "frozen_7b")
        self.assertEqual(worker._teacher_kind("E5"), "self")
        self.assertEqual(worker._teacher_kind("E6"), "self")
        self.assertEqual(worker._teacher_kind("E7"), "frozen_initial_h3")

    def test_dataset_schema_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            row = make_row(tmpdir)
            data = Path(tmpdir) / "train.jsonl"
            write_rows(data, [row])
            loaded = worker.load_dataset(data, "E3")
            self.assertEqual(loaded, [row])

            bad = dict(row)
            bad["answer"] = "1"  # gold-like fields are never allowed in the student contract
            with self.assertRaises(ValueError):
                worker.validate_row(bad, "E3")
            bad = dict(row, images=["images/relative.png"])
            with self.assertRaises(ValueError):
                worker.validate_row(bad, "E3")
            bad = dict(row, messages=[{"role": "assistant", "content": row["messages"][0]["content"]}])
            with self.assertRaises(ValueError):
                worker.validate_row(bad, "E3")
            bad = dict(row, messages=[{"role": "user", "content": "<image>\nQuestion only"}])
            with self.assertRaises(ValueError):
                worker.validate_row(bad, "E3")
            with self.assertRaises(ValueError):
                worker.validate_row(dict(row, table=""), "E3")
            with self.assertRaises(ValueError):
                worker.validate_row(dict(row, evidence=""), "E5")
            write_rows(data, [row, dict(row)])
            with self.assertRaises(ValueError):
                worker.load_dataset(data, "E3")

    def test_deterministic_effective16_batches_and_coverage(self):
        batches = worker.training_batches(32, 10, seed=42)
        self.assertEqual(len(batches), 10)
        self.assertTrue(all(len(group) == 16 for group in batches))
        self.assertEqual(len({index for group in batches for index in group}), 32)
        self.assertEqual(batches, worker.training_batches(32, 10, seed=42))

        full = worker.training_batches(37, -1, seed=42)
        self.assertEqual(len(full), 3)  # ceil(37 / 16), tail is filled rather than dropped
        self.assertTrue(all(len(group) == 16 for group in full))
        flattened = [index for group in full for index in group]
        self.assertEqual(set(flattened), set(range(37)))
        self.assertEqual(len(flattened), 48)
        self.assertEqual(full, worker.training_batches(37, -1, seed=42))

    def test_response_extraction_keeps_eos_and_removes_padding(self):
        import torch

        sequences = torch.tensor([
            [90, 90, 11, 12, 2, 0, 0],
            [90, 90, 13, 2, 0, 0, 0],
            [90, 90, 14, 15, 0, 0, 0],
        ])
        responses = worker.extract_responses(sequences, prompt_width=2, eos_token_id=2,
                                             pad_token_id=0, max_new_tokens=5)
        self.assertEqual(responses, [[11, 12, 2], [13, 2], [14, 15]])
        with self.assertRaises(ValueError):
            worker.extract_responses(torch.zeros((1, 8), dtype=torch.long), prompt_width=1,
                                     eos_token_id=2, pad_token_id=0, max_new_tokens=5)

    def test_left_padding_and_attention_mask(self):
        import torch

        encoded = [
            {"input_ids": [1, 2], "pixel_values": torch.ones((2, 3)),
             "image_grid_thw": torch.tensor([[1, 2, 2]])},
            {"input_ids": [3, 4, 5], "pixel_values": torch.ones((2, 3)),
             "image_grid_thw": torch.tensor([[1, 2, 2]])},
        ]
        batch = worker.collate_prompts(encoded, pad_token_id=0)
        self.assertEqual(batch["input_ids"].tolist(), [[0, 1, 2], [3, 4, 5]])
        self.assertEqual(batch["attention_mask"].tolist(), [[0, 1, 1], [1, 1, 1]])
        self.assertEqual(batch["pixel_values"].shape, (4, 3))
        self.assertEqual(batch["image_grid_thw"].shape, (2, 3))

    def test_answer_token_alignment_assertions_reject_drift(self):
        worker.assert_response_alignment([1, 2, 3, 4], 2, [9, 8, 3, 4], 2, [3, 4])
        with self.assertRaises(ValueError):
            worker.assert_response_alignment([1, 2, 3, 4], 2, [9, 8, 3, 5], 2, [3, 4])
        with self.assertRaises(ValueError):
            worker.assert_response_alignment([1, 2, 3, 4], 3, [9, 8, 3, 4], 2, [3, 4])
        with self.assertRaises(ValueError):
            worker.assert_response_alignment([1, 2], 2, [9, 8], 2, [])

    @unittest.skipUnless(find_spec("swift"), "requires ms-swift GKD loss")
    def test_reverse_kl_is_exact_and_only_answer_tokens_get_gradient(self):
        import torch

        torch.manual_seed(7)
        student = torch.randn(1, 4, 11, requires_grad=True)
        teacher = torch.randn(1, 4, 11)
        labels_window = torch.tensor([[-100, 5, 6, 7]])
        loss, count = worker.reverse_kl_loss(student, teacher, labels_window)
        self.assertEqual(count, 3)
        student_log = torch.log_softmax(student[0, :3], dim=-1)
        teacher_log = torch.log_softmax(teacher[0, :3], dim=-1)
        expected = (student_log.exp() * (student_log - teacher_log)).sum() / 3
        self.assertTrue(torch.allclose(loss, expected, atol=1e-5))
        loss.backward()
        self.assertIsNotNone(student.grad)
        self.assertEqual(float(student.grad[0, 3].abs().max()), 0.0)
        self.assertGreater(float(student.grad[0, :3].abs().sum()), 0.0)

    @unittest.skipUnless(find_spec("swift"), "requires ms-swift GKD loss")
    def test_reverse_kl_accepts_3b_7b_vocab_mismatch(self):
        import torch

        torch.manual_seed(11)
        student = torch.randn(1, 2, 11, requires_grad=True)
        teacher = torch.randn(1, 2, 13)
        loss, count = worker.reverse_kl_loss(student, teacher, torch.tensor([[-100, 5]]))
        self.assertEqual(count, 1)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        self.assertEqual(tuple(student.grad.shape), (1, 2, 11))

    def test_run_refuses_to_overwrite_existing_output(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            row = make_row(tmpdir)
            data = Path(tmpdir) / "train.jsonl"
            write_rows(data, [row])
            out = Path(tmpdir) / "existing"
            out.mkdir()
            marker = out / "old.txt"
            marker.write_text("keep", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                worker.run("E3", data, out, 1)
            self.assertEqual(marker.read_text(encoding="utf-8"), "keep")


if __name__ == "__main__":
    unittest.main()
