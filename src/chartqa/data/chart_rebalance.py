"""Compatibility alias for chartqa.data.counterfactual.chart_rebalance."""
import sys
from .counterfactual import chart_rebalance

sys.modules[__name__] = chart_rebalance
