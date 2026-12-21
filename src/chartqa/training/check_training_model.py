"""Compatibility entry point for chartqa.models.check_training_model."""
import sys
from chartqa.models import check_training_model as implementation

if __name__ == "__main__":
    implementation.main()
sys.modules[__name__] = implementation
