"""Compatibility alias for chartqa.data.counterfactual.chart_build."""
import sys
from .counterfactual import chart_build

sys.modules[__name__] = chart_build
