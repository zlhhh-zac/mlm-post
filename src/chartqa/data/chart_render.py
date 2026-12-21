"""Compatibility alias for chartqa.data.rendering.chart_render."""
import sys
from .rendering import chart_render

sys.modules[__name__] = chart_render
