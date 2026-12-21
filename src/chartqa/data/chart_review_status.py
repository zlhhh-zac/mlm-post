"""Compatibility alias for chartqa.data.validation.chart_review_status."""
import sys
from .validation import chart_review_status

sys.modules[__name__] = chart_review_status
