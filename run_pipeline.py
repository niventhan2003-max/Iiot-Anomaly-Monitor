"""Run the whole pipeline from the project root without installing anything:

    python run_pipeline.py                      # all stages
    python run_pipeline.py --stages validate evaluate

Same as `python -m iiot_ad.pipeline` (which needs `pip install -e .` or PYTHONPATH=src).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from iiot_ad.pipeline import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
