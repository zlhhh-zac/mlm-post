import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class EntrypointTests(unittest.TestCase):
    def test_cli_help_works_outside_project_directory(self):
        scripts = {
            "chartqa_data.py": "select-grpo",
            "check_training_model.py": "model",
            "smoke_chartqa.py": "--model",
        }
        for script, option in scripts.items():
            with self.subTest(script=script):
                result = subprocess.run(
                    [sys.executable, "-B", str(ROOT / "scripts" / script), "--help"],
                    cwd=ROOT.parent,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(option, result.stdout)


if __name__ == "__main__":
    unittest.main()
