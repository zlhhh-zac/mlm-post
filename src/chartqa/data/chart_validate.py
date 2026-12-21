"""Compatibility alias for chartqa.data.validation.chart_validate."""
import sys
from .validation import chart_validate

sys.modules[__name__] = chart_validate
