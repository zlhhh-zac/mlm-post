"""Compatibility entry point for chartqa.training.check_training_model."""

import sys
from pathlib import Path


source_directory = Path(__file__).resolve().parent.parent / "src"
if source_directory.is_dir() and str(source_directory) not in sys.path:
    sys.path.insert(0, str(source_directory))

if __name__ == "__main__":
    from runpy import run_module

    run_module("chartqa.training.check_training_model", run_name="__main__")
else:
    from importlib import import_module

    sys.modules[__name__] = import_module("chartqa.training.check_training_model")
