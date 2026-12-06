"""Drift monitoring (Week 7: "monitor the model after go-live").

Population Stability Index (PSI) compares the distribution of each sensor in
a *current* window with a *reference* window:

    PSI = sum_i (cur_i - ref_i) * ln(cur_i / ref_i)

over decile bins of the reference. Common reading: < 0.10 stable,
0.10-0.25 moderate shift, > 0.25 major shift.

Two uses in this project:
1. Between runs - each run's calibration window vs the anomaly-free reference
   run. Large values confirm why every run is calibrated on its own data
   (the plant's "normal" moves between days).
2. Within a run, after go-live - the latest window of *non-alerting*
   readings vs the run's own calibration window. If normal operation has
   drifted (PSI above monitoring.drift_psi_threshold on any sensor) while no
   alert is active, the detector is out of date: recalibrate.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import MONITORING, SENSORS

PSI_THRESHOLD: float = MONITORING["drift_psi_threshold"]


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10, eps: float = 1e-4) -> float:
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if edges.size < 3:  # (near-)constant reference: compare means instead
        return 0.0 if np.allclose(reference.mean(), current.mean()) else np.inf
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(reference, edges)[0] / len(reference)
    cur = np.histogram(current, edges)[0] / len(current)
    ref, cur = np.clip(ref, eps, None), np.clip(cur, eps, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def psi_table(reference: pd.DataFrame, current: pd.DataFrame) -> pd.Series:
    return pd.Series({s: psi(reference[s], current[s]) for s in SENSORS}, name="psi")


def needs_recalibration(calibration: pd.DataFrame, recent_normal: pd.DataFrame,
                        threshold: float = PSI_THRESHOLD) -> tuple[bool, pd.Series]:
    """Recalibration rule used after go-live (see module docstring)."""
    table = psi_table(calibration, recent_normal)
    return bool((table > threshold).any()), table
