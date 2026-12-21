"""Compatibility alias for chartqa.data.sources.chart_records."""
import sys
from .sources import chart_records

sys.modules[__name__] = chart_records
