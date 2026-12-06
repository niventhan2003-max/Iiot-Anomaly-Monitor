"""Streaming layer: turns recorded SKAB runs into a live sensor feed and
monitors it one reading at a time, as the system would run in a plant.

    SensorReplay  ->  StreamingMonitor  ->  alerts / dashboard
    (sensor feed)     (calibrate, score, smooth, track alert episodes)

In a real deployment SensorReplay would be replaced by a live source (for
example an MQTT subscriber); nothing downstream would change.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import CALIBRATION_ROWS, SENSORS
from .validate import DataValidationError, out_of_range


class SensorReplay:
    """Simulated sensor feed: yields one reading (a pandas Series) at a time,
    in recorded order. Labels are stripped so the monitor cannot see them."""

    def __init__(self, run: pd.DataFrame):
        self._readings = run[SENSORS]

    def __len__(self):
        return len(self._readings)

    def __iter__(self):
        for ts, row in self._readings.iterrows():
            yield ts, row


@dataclass
class Reading:
    t: int                     # seconds since start of run
    timestamp: pd.Timestamp
    phase: str                 # "calibrating" | "monitoring"
    score: float = np.nan
    threshold: float = np.nan
    raw_flag: bool = False     # score above threshold this second
    alert: bool = False        # after smoothing
    data_issue: str = ""       # "", "imputed: ..." and/or "out_of_range: ..."


@dataclass
class AlertEpisode:
    start: int
    end: int | None = None     # None while still active
    peak_score: float = 0.0
    top_sensors: list = field(default_factory=list)


class StreamingMonitor:
    """Online anomaly monitor.

    1. Calibration: buffers the first `calibration_rows` readings, assumed to
       be normal operation, then fits the detector on them.
    2. Monitoring: scores each new reading, applies k-of-n alert smoothing
       and groups consecutive alert seconds into episodes.

    Robustness (Week 7, "does the pipeline survive new data?"):
    * schema change  - a reading without one of the expected sensors raises
                       DataValidationError: no prediction is better than a wrong one.
    * missing values - a NaN sensor value is replaced by that sensor's last
                       valid value and the reading is flagged ("imputed: ...").
    * out-of-range   - values outside the physical range in config.yaml are
                       flagged ("out_of_range: ..."): the model is extrapolating.
    Flags are stored in Reading.data_issue and shown in the dashboard.
    """

    def __init__(self, make_detector, calibration_rows: int = CALIBRATION_ROWS):
        self.make_detector = make_detector
        self.calibration_rows = calibration_rows
        self.detector = None
        self._calib = []
        self._recent_flags = None
        self.t = 0
        self.history: list[Reading] = []
        self.episodes: list[AlertEpisode] = []
        self._last_valid: pd.Series | None = None

    @property
    def phase(self):
        return "calibrating" if self.detector is None else "monitoring"

    def _clean(self, reading: pd.Series) -> tuple[pd.Series, str]:
        """Schema check, gap filling and range flags for one live reading."""
        missing = [s for s in SENSORS if s not in reading.index]
        if missing:
            raise DataValidationError(f"reading at t={self.t} lacks sensors {missing}")
        reading = reading[SENSORS].astype(float)
        issues = []
        gaps = reading.index[reading.isna()].tolist()
        if gaps:
            if self._last_valid is None:
                raise DataValidationError(f"first reading has missing values {gaps}")
            reading = reading.fillna(self._last_valid)
            issues.append("imputed: " + ", ".join(gaps))
        bad = out_of_range(reading)
        if bad:
            issues.append("out_of_range: " + ", ".join(bad))
        self._last_valid = reading
        return reading, "; ".join(issues)

    def update(self, timestamp, reading: pd.Series) -> Reading:
        reading, issue = self._clean(reading)
        if self.detector is None:
            self._calib.append(reading)
            out = Reading(self.t, timestamp, "calibrating", data_issue=issue)
            if len(self._calib) == self.calibration_rows:
                calib = pd.DataFrame(self._calib)
                self.detector = self.make_detector().fit(calib)
                self._recent_flags = deque(maxlen=self.detector.n)
        else:
            row = reading.to_frame().T.astype(float)
            score = float(self.detector.score(row)[0])
            flag = score > self.detector.threshold_
            self._recent_flags.append(flag)
            alert = sum(self._recent_flags) >= self.detector.k
            out = Reading(self.t, timestamp, "monitoring", score,
                          self.detector.threshold_, bool(flag), bool(alert), issue)
            self._track_episode(out, row)
        self.history.append(out)
        self.t += 1
        return out

    def _track_episode(self, r: Reading, row: pd.DataFrame):
        active = self.episodes[-1] if self.episodes and self.episodes[-1].end is None else None
        if r.alert and active is None:
            active = AlertEpisode(start=r.t)
            self.episodes.append(active)
        if r.alert and active is not None:
            if r.score >= active.peak_score:
                active.peak_score = r.score
                active.top_sensors = self.explain(row).head(3).index.tolist()
        if not r.alert and active is not None:
            active.end = r.t

    def explain(self, row: pd.DataFrame) -> pd.Series:
        """Per-sensor contribution to the current score, largest first."""
        if self.detector is None or not hasattr(self.detector, "explain"):
            return pd.Series(dtype=float)
        return self.detector.explain(row).sort_values(ascending=False)

    def history_frame(self) -> pd.DataFrame:
        return pd.DataFrame([r.__dict__ for r in self.history])
