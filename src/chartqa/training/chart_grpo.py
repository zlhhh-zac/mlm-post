"""Compatibility entry point for chartqa.training.grpo.selection."""
import sys
from chartqa.training.grpo import selection as implementation

sys.modules[__name__] = implementation
