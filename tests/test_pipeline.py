"""Tests for the data-validation, robustness, drift and episode logic added
in Weeks 5 and 7. All use synthetic data, so they run in CI without SKAB."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without `pip install -e .`

from iiot_ad.config import CALIBRATION_ROWS, CFG, LABEL, SENSORS  # noqa: E402
from iiot_ad.drift import psi, psi_table  # noqa: E402
from iiot_ad.metrics import alert_episodes, episode_outcomes  # noqa: E402
from iiot_ad.models import PCAT2QDetector, SigmaRule  # noqa: E402
from iiot_ad.stream import StreamingMonitor  # noqa: E402
from iiot_ad.validate import DataValidationError, out_of_range, validate_frame  # noqa: E402

# Mid-points of the physical ranges: a realistic "normal" reading.
MID = {s: (lo + hi) / 2 for s, (lo, hi) in CFG["validation"]["ranges"].items()}


def _run(n=600, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({s: MID[s] + rng.normal(0, 0.1, n) for s in SENSORS},
                      index=pd.date_range("2020-01-01", periods=n, freq="s"))
    df[LABEL] = 0.0
    df["changepoint"] = 0.0
    return df


def test_config_is_loaded_from_yaml():
    assert CALIBRATION_ROWS == CFG["split"]["calibration_rows"]
    assert len(SENSORS) == 8


def test_valid_frame_has_no_problems():
    assert validate_frame(_run()) == []


@pytest.mark.parametrize("breakage, expected", [
    (lambda d: d.drop(columns="Pressure"), "missing columns"),
    (lambda d: d.assign(Current=np.nan), "missing values"),
    (lambda d: d.assign(**{LABEL: 2.0}), "label values"),
    (lambda d: d.assign(Temperature=999.0), "outside"),
    (lambda d: d.iloc[:100], "only 100 rows"),
    (lambda d: d.iloc[::-1], "increasing order"),
])
def test_validation_catches_broken_data(breakage, expected):
    problems = validate_frame(breakage(_run()))
    assert any(expected in p for p in problems), problems


def test_out_of_range_single_reading():
    r = pd.Series(MID)
    assert out_of_range(r) == []
    r["Voltage"] = -5
    assert out_of_range(r) == ["Voltage"]


def test_monitor_fills_gaps_and_flags_them():
    run = _run()[SENSORS]
    run.iloc[500, 0] = np.nan
    mon = StreamingMonitor(lambda: SigmaRule(6.0))
    for ts, r in run.iterrows():
        mon.update(ts, r)
    h = mon.history_frame()
    assert h.loc[500, "data_issue"].startswith("imputed")
    assert np.isfinite(h.loc[500, "score"])


def test_monitor_stops_on_schema_change():
    mon = StreamingMonitor(lambda: SigmaRule(6.0))
    bad = pd.Series(MID).rename({"Pressure": "pressure_bar"})
    with pytest.raises(DataValidationError):
        mon.update(pd.Timestamp("2020-01-01"), bad)


def test_out_of_range_reading_is_flagged_and_alerts():
    run = _run()[SENSORS]
    run.iloc[CALIBRATION_ROWS + 50:CALIBRATION_ROWS + 60, SENSORS.index("Temperature")] = 400.0
    mon = StreamingMonitor(PCAT2QDetector)
    for ts, r in run.iterrows():
        mon.update(ts, r)
    h = mon.history_frame()
    assert h["data_issue"].str.contains("out_of_range").sum() == 10
    assert h.loc[CALIBRATION_ROWS + 55:CALIBRATION_ROWS + 60, "alert"].any()


def test_psi_detects_shift_and_ignores_same_distribution():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, 2000), rng.normal(0, 1, 2000)
    assert psi(a, b) < 0.1
    assert psi(a, b + 2) > 0.25
    t = psi_table(_run(seed=1), _run(seed=2))
    assert (t < 0.1).all()


def test_alert_episodes_and_outcomes():
    y_pred = [0, 1, 1, 0, 0, 1, 0, 1, 1, 1]
    assert alert_episodes(y_pred) == [(1, 3), (5, 6), (7, 10)]
    y_true = [0, 0, 0, 0, 0, 0, 0, 1, 1, 1]
    out = episode_outcomes(y_true, y_pred)
    assert out == {"episodes": 3, "true_episodes": 1, "false_episodes": 2, "fault_detected": True}
