"""Compatibility entry point for chartqa.inference.policy."""
import sys
from chartqa.inference import policy as implementation

sys.modules[__name__] = implementation
