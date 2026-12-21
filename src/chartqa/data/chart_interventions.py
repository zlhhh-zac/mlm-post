"""Compatibility alias for chartqa.data.counterfactual.chart_interventions."""
import sys
from .counterfactual import chart_interventions

sys.modules[__name__] = chart_interventions
