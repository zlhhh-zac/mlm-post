"""Load the project's Qwen2.5-VL template as an ms-swift external plugin."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from chartqa.training import qwen_template  # noqa: E402,F401
