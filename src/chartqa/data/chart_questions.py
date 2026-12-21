"""Compatibility alias for chartqa.data.counterfactual.chart_questions."""
import sys
from .counterfactual import chart_questions

sys.modules[__name__] = chart_questions
