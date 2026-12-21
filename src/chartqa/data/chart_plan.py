"""Compatibility alias for chartqa.data.counterfactual.chart_plan."""
import sys
from .counterfactual import chart_plan

sys.modules[__name__] = chart_plan
