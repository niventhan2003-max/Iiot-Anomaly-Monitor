"""Unit tests for metrics and detectors (run with `pytest`)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without `pip install -e .`

from iiot_ad.config import SENSORS  # noqa: E402
from iiot_ad.metrics import confusion, detection_delay, scores_from_counts  # noqa: E402
from iiot_ad.models import IsolationForestDetector, PCAT2QDetector, SigmaRule, smooth_alerts  # noqa: E402


def _frame(n, shift=0.0, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(shift, 1.0, size=(n, len(SENSORS))), columns=SENSORS)


def _correlated(n, seed=0, break_correlation=False):
    """Sensors driven by two hidden factors, like a real process."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 2))
    w = np.random.default_rng(99).normal(size=(2, len(SENSORS)))
    x = z @ w + 0.1 * rng.normal(size=(n, len(SENSORS)))
    if break_correlation:
        x[:, 0] = -x[:, 0]  # same range of values, broken relationship
    return pd.DataFrame(x, columns=SENSORS)


def test_metrics_perfect_prediction():
    y = [0, 0, 1, 1]
    s = scores_from_counts(confusion(y, y))
    assert s["precision"] == s["recall"] == s["f1"] == 1.0
    assert s["false_alarm_rate"] == 0.0


def test_detection_delay():
    assert detection_delay([0, 0, 1, 1, 1], [0, 0, 0, 0, 1]) == 2
    assert detection_delay([0, 1, 1], [0, 0, 0]) is None
    assert detection_delay([0, 0, 0], [1, 1, 1]) is None


def test_baseline_flags_large_shift_only():
    det = SigmaRule(3.0).fit(_frame(500))
    assert det.predict(_frame(200, shift=10)).mean() == 1.0
    assert det.predict(_frame(200, seed=1)).mean() < 0.1


def test_isolation_forest_separates_shift():
    det = IsolationForestDetector(alert_scale=1.0, k=1, n=1).fit(_frame(500))
    assert det.predict(_frame(200, shift=10)).mean() > 0.95
    assert det.predict(_frame(200, seed=1)).mean() < 0.1


def test_isolation_forest_default_threshold_flags_shift():
    det = IsolationForestDetector().fit(_frame(500))
    assert det.predict(_frame(200, shift=10)).mean() > 0.9


def test_pca_q_statistic_catches_broken_correlation():
    """A fault that breaks the relationship between sensors without pushing any
    single sensor out of range is invisible to a sigma rule but not to Q."""
    det = PCAT2QDetector(alert_scale=1.0).fit(_correlated(400))
    assert det.predict(_correlated(300, seed=1, break_correlation=True)).mean() > 0.9
    assert det.predict(_correlated(300, seed=2)).mean() < 0.1


def test_smoothing_suppresses_isolated_flags():
    raw = np.zeros(30, dtype=bool)
    raw[5] = True  # one isolated spike
    raw[15:25] = True  # a sustained event
    out = smooth_alerts(raw, k=5, n=10)
    assert out[:15].sum() == 0
    assert out[20:25].all()


def test_streaming_monitor_matches_batch_evaluation():
    """The live monitor, fed one reading at a time, must raise exactly the
    alerts the batch evaluation computed: proof that evaluation never uses
    future data."""
    from iiot_ad.config import CALIBRATION_ROWS
    from iiot_ad.stream import SensorReplay, StreamingMonitor

    run = pd.concat([_correlated(CALIBRATION_ROWS), _correlated(150, seed=3),
                     _correlated(100, seed=4, break_correlation=True)], ignore_index=True)
    monitor = StreamingMonitor(lambda: PCAT2QDetector(alert_scale=1.0))
    for ts, reading in SensorReplay(run):
        monitor.update(ts, reading)
    live = monitor.history_frame()["alert"].to_numpy()[CALIBRATION_ROWS:]

    batch_det = PCAT2QDetector(alert_scale=1.0).fit(run.iloc[:CALIBRATION_ROWS])
    batch = batch_det.predict(run)[CALIBRATION_ROWS:]
    assert np.array_equal(live.astype(int), batch)
    assert monitor.episodes and monitor.episodes[0].top_sensors
