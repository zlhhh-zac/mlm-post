"""Compatibility alias for chartqa.data.validation.chart_review."""
import sys
from .validation import chart_review

sys.modules[__name__] = chart_review
