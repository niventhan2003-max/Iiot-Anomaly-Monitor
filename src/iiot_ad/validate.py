"""Data validation: the pipeline stage between download and modelling.

Week 5 rule: "check expected columns, types and row counts before anything
downstream uses the data. Fail loudly." Every raw SKAB file is checked for

* schema      - all sensor, label and datetime columns present, numeric types
* completeness - no missing values, enough rows for calibration + monitoring
* consistency - timestamps strictly increasing, roughly 1 Hz, no duplicates
* validity    - labels in {0, 1}, sensor values inside physical ranges
                (ranges in config.yaml -> validation.ranges)

`validate_frame` returns a list of problems (empty = valid). `validate_all`
checks every file, writes data/interim/validation_report.csv and raises
DataValidationError if any file fails, so a broken download or a changed
provider schema stops the run before a wrong number is produced.

The same range rules are reused by the StreamingMonitor to flag individual
live readings (see stream.py).
"""
from __future__ import annotations

import pandas as pd

from .config import (CALIBRATION_ROWS, CHANGEPOINT, FAULT_GROUPS, INTERIM_DIR, LABEL,
                     PROCESSED_DIR, RAW_DIR, SENSORS, VALIDATION)
from .data import read_skab_csv

RANGES: dict[str, tuple[float, float]] = {k: tuple(v) for k, v in VALIDATION["ranges"].items()}
MIN_ROWS: int = VALIDATION["min_rows_per_run"]


class DataValidationError(ValueError):
    """Raised when a data file breaks the expected schema or value rules."""


def validate_frame(df: pd.DataFrame, labelled: bool = True) -> list[str]:
    problems: list[str] = []
    required = SENSORS + ([LABEL, CHANGEPOINT] if labelled else [])
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        return [f"missing columns: {missing_cols}"]  # nothing else can be checked

    non_numeric = [c for c in required if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        problems.append(f"non-numeric columns: {non_numeric}")
    if not isinstance(df.index, pd.DatetimeIndex):
        problems.append("index is not a datetime index")
    else:
        if df.index.has_duplicates:
            problems.append(f"{int(df.index.duplicated().sum())} duplicate timestamps")
        if not df.index.is_monotonic_increasing:
            problems.append("timestamps not in increasing order")
        step = df.index.to_series().diff().dt.total_seconds().median()
        if step is not None and not 0.5 <= step <= 2.0:
            problems.append(f"median sampling interval {step:.2f}s, expected ~1s")

    n_missing = int(df[required].isna().sum().sum())
    if n_missing:
        problems.append(f"{n_missing} missing values")
    if len(df) < MIN_ROWS:
        problems.append(f"only {len(df)} rows (< {MIN_ROWS})")

    if labelled and not set(df[LABEL].dropna().unique()) <= {0, 1}:
        problems.append(f"label values {sorted(df[LABEL].unique())} not in {{0, 1}}")

    for s in SENSORS:
        lo, hi = RANGES[s]
        bad = int(((df[s] < lo) | (df[s] > hi)).sum())
        if bad:
            problems.append(f"{s}: {bad} values outside [{lo}, {hi}]")
    return problems


def out_of_range(reading: pd.Series) -> list[str]:
    """Sensors whose single live reading is outside its physical range."""
    return [s for s in SENSORS
            if pd.notna(reading.get(s)) and not RANGES[s][0] <= reading[s] <= RANGES[s][1]]


def validate_all(raise_on_error: bool = True) -> pd.DataFrame:
    """Validate every raw file, write a report, optionally fail loudly."""
    if not RAW_DIR.exists():
        raise FileNotFoundError(f"No data in {RAW_DIR}. Run `python scripts/download_data.py` first.")
    rows = []
    files = [("anomaly-free", RAW_DIR / "anomaly-free" / "anomaly-free.csv", False)]
    for g in FAULT_GROUPS:
        files += [(f"{g}/{p.stem}", p, True)
                  for p in sorted((RAW_DIR / g).glob("*.csv"), key=lambda p: int(p.stem))]
    for key, path, labelled in files:
        df = read_skab_csv(path)
        problems = validate_frame(df, labelled=labelled)
        first_fault = int(df[LABEL].to_numpy().argmax()) if labelled and df[LABEL].any() else None
        rows.append({"file": key, "rows": len(df), "valid": not problems,
                     "problems": "; ".join(problems),
                     "first_anomaly_row": first_fault,
                     "fault_in_calibration": first_fault is not None and first_fault < CALIBRATION_ROWS})
    report = pd.DataFrame(rows)
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    report.to_csv(INTERIM_DIR / "validation_report.csv", index=False)
    if raise_on_error and not report["valid"].all():
        bad = report.loc[~report["valid"], ["file", "problems"]].to_string(index=False)
        raise DataValidationError(f"Data validation failed:\n{bad}")
    return report


def build_processed_table() -> pd.DataFrame:
    """One long, validated table of all labelled runs with run metadata.

    Raw files stay untouched; this file is always regenerated by the pipeline
    (data/processed/skab_runs.csv.gz) and is what the data dictionary documents.
    """
    from .data import load_experiments
    from .evaluate import split_of
    from .config import CONTAMINATED_FILES

    parts = []
    for e in load_experiments():
        d = e.df.reset_index()
        d.insert(0, "run", e.key)
        d.insert(1, "group", e.group)
        d.insert(2, "split", split_of(e.group))
        d.insert(3, "t", range(len(d)))
        d["phase"] = ["calibration" if t < CALIBRATION_ROWS else "monitoring" for t in d["t"]]
        d["contaminated"] = e.key in CONTAMINATED_FILES
        parts.append(d)
    table = pd.concat(parts, ignore_index=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(PROCESSED_DIR / "skab_runs.csv.gz", index=False)
    return table
