"""Compatibility alias for chartqa.data.rendering.chart_spec."""
import sys
from .rendering import chart_spec

sys.modules[__name__] = chart_spec
