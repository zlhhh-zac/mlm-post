"""Compatibility alias for chartqa.data.sources.chartqa_sources."""
import sys
from .sources import chartqa_sources

sys.modules[__name__] = chartqa_sources
