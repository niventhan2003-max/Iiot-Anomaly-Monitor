"""Run the whole project with one command (Week 5 / Week 9 requirement).

    python -m iiot_ad.pipeline                     # all stages
    python -m iiot_ad.pipeline --stages validate evaluate

Stages, in order (each re-runnable on its own and writing its output to disk):

  download   scripts/download_data.py        data/raw/                (read-only)
  validate   iiot_ad.validate                data/interim/validation_report.csv,
                                             data/processed/skab_runs.csv.gz
  eda        scripts/run_eda.py              reports/figures/eda_*, reports/results/eda_*
  tune       scripts/tune_operating_points.py  DEV only -> tuning_dev_operating_points.csv
  evaluate   scripts/run_experiments.py      results_*.csv, figures, MLflow runs,
                                             models/released_model.json
  solution   scripts/evaluate_solution.py    Week 7: gap, errors, business case,
                                             robustness, latency, drift
"""
from __future__ import annotations

import argparse
import runpy
import sys
import time

from .config import PROJECT_ROOT

SCRIPTS = PROJECT_ROOT / "scripts"
STAGES = ["download", "validate", "eda", "tune", "evaluate", "solution"]


def _script(name: str):
    def run():
        runpy.run_path(str(SCRIPTS / name), run_name="__main__")
    return run


def _validate():
    from .validate import build_processed_table, validate_all
    report = validate_all()
    table = build_processed_table()
    print(f"{report['valid'].sum()}/{len(report)} files valid; "
          f"processed table {table.shape[0]:,} rows x {table.shape[1]} columns")


RUNNERS = {
    "download": _script("download_data.py"),
    "validate": _validate,
    "eda": _script("run_eda.py"),
    "tune": _script("tune_operating_points.py"),
    "evaluate": _script("run_experiments.py"),
    "solution": _script("evaluate_solution.py"),
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    args = parser.parse_args(argv)
    for stage in [s for s in STAGES if s in args.stages]:
        t0 = time.time()
        print(f"\n===== {stage} =====")
        RUNNERS[stage]()
        print(f"----- {stage} done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    sys.exit(main())
