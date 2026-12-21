"""Compatibility entry point for chartqa.infrastructure.check_node."""
import sys
from chartqa.infrastructure import check_node as implementation

if __name__ == "__main__":
    implementation.main()
sys.modules[__name__] = implementation
