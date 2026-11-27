"""Convenience entry point: `python main.py [--data ...] [--folds 5] [--sample 0.2]`."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from fraud_detection.pipeline import main  # noqa: E402

if __name__ == "__main__":
    main()
