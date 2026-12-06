"""Loading SKAB experiment files."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .config import CALIBRATION_ROWS, FAULT_GROUPS, RAW_DIR


@dataclass
class Experiment:
    """One SKAB run: a single multivariate time series with one fault."""

    key: str          # e.g. "valve1/3"
    group: str        # valve1 | valve2 | other
    df: pd.DataFrame  # indexed by datetime

    @property
    def calibration(self) -> pd.DataFrame:
        return self.df.iloc[:CALIBRATION_ROWS]

    @property
    def test(self) -> pd.DataFrame:
        return self.df.iloc[CALIBRATION_ROWS:]


def read_skab_csv(path) -> pd.DataFrame:
    """SKAB files are ';'-separated with a datetime column."""
    df = pd.read_csv(path, sep=";", parse_dates=["datetime"])
    return df.set_index("datetime").sort_index()


def load_anomaly_free() -> pd.DataFrame:
    return read_skab_csv(RAW_DIR / "anomaly-free" / "anomaly-free.csv")


def load_experiments(groups=FAULT_GROUPS) -> list[Experiment]:
    if not RAW_DIR.exists():
        raise FileNotFoundError(
            f"No data in {RAW_DIR}. Run `python scripts/download_data.py` first."
        )
    experiments = []
    for group in groups:
        files = sorted((RAW_DIR / group).glob("*.csv"), key=lambda p: int(p.stem))
        for path in files:
            experiments.append(
                Experiment(key=f"{group}/{path.stem}", group=group, df=read_skab_csv(path))
            )
    return experiments
