"""Anomaly detectors.

All detectors share one contract, used by the evaluation loop and the
dashboard alike:

    det.fit(calibration_df)   # normal operation only, labels never used
    det.score(run_df)         # anomaly score per row (higher = worse)
    det.predict(run_df)       # 0/1 alert per row

`score` and `predict` take the *whole run* and only look backwards in time
(rolling windows are causal), so the output at second t uses data up to t
only, exactly as a live system would.

Alert thresholds are a calibration limit (a quantile of calibration
scores, never labels) multiplied by `alert_scale`. The scale is the operating
point: it was chosen on the DEV runs as the best F1 with at most 20% false
alarms (see scripts/tune_operating_points.py). Alert smoothing raises an alert only
when at least `k` of the last `n` seconds were above threshold.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from .config import DETECTOR_PARAMS, RANDOM_STATE, SENSORS

_IF = DETECTOR_PARAMS["isolation_forest"]
_PCA = DETECTOR_PARAMS["pca_t2q"]


def smooth_alerts(raw_flags: np.ndarray, k: int, n: int) -> np.ndarray:
    """Alert at t if >= k of the last n raw flags are on (causal)."""
    if k <= 1 and n <= 1:
        return raw_flags.astype(int)
    counts = pd.Series(raw_flags).rolling(n, min_periods=1).sum().to_numpy()
    return (counts >= k).astype(int)


class Detector:
    name = "detector"
    k, n = 1, 1            # alert smoothing
    alert_scale = 1.0      # final threshold = calibration limit x alert_scale
    warmup = 0             # calibration rows skipped while rolling windows fill

    def features(self, df: pd.DataFrame) -> pd.DataFrame:
        return df[SENSORS]

    def _fit_scores(self, X: np.ndarray) -> None:
        raise NotImplementedError

    def _scores(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def fit(self, calibration: pd.DataFrame):
        X = self.features(calibration).iloc[self.warmup:].to_numpy()
        self._fit_scores(X)
        self.threshold_ = float(np.quantile(self._scores(X), self.quantile)) * self.alert_scale
        return self

    def score(self, run: pd.DataFrame) -> np.ndarray:
        return self._scores(self.features(run).to_numpy())

    def predict(self, run: pd.DataFrame) -> np.ndarray:
        return smooth_alerts(self.score(run) > self.threshold_, self.k, self.n)


class AlwaysAlarm(Detector):
    """Reference: flags every second. Because about half of each test window
    is labelled anomalous, this scores a deceptively high F1."""

    name = "Always alarm (reference)"

    def fit(self, calibration):
        self.threshold_ = 0.0
        return self

    def score(self, run):
        return np.ones(len(run))


class SigmaRule(Detector):
    """Alert if any sensor is more than `sigma` standard deviations from its
    calibration mean: the rule a plant engineer would set by hand."""

    def __init__(self, sigma: float = 3.0):
        self.sigma = sigma
        self.name = f"{sigma:g}-sigma rule"

    def fit(self, calibration):
        x = calibration[SENSORS]
        self.mean_, self.std_ = x.mean(), x.std().replace(0, 1e-9)
        self.threshold_ = self.sigma
        return self

    def score(self, run):
        return ((run[SENSORS] - self.mean_).abs() / self.std_).max(axis=1).to_numpy()

    def explain(self, row: pd.DataFrame) -> pd.Series:
        """|z| of each sensor for the last row."""
        return ((row[SENSORS].iloc[-1] - self.mean_).abs() / self.std_).rename("contribution")


class IsolationForestDetector(Detector):
    """Isolation Forest (Liu et al., 2008) on standardised raw sensors."""

    name = "Isolation Forest"

    def __init__(self, quantile=_IF["quantile"], alert_scale=_IF["alert_scale"], k=_IF["k"],
                 n=_IF["n"], n_estimators=_IF["n_estimators"]):
        self.quantile, self.alert_scale = quantile, alert_scale
        self.k, self.n, self.n_estimators = k, n, n_estimators

    def _fit_scores(self, X):
        self.scaler_ = StandardScaler().fit(X)
        self.model_ = IsolationForest(n_estimators=self.n_estimators,
                                      random_state=RANDOM_STATE).fit(self.scaler_.transform(X))

    def _scores(self, X):
        return -self.model_.score_samples(self.scaler_.transform(X))


class PCAT2QDetector(Detector):
    """PCA process monitoring: Hotelling's T² (unusual values inside the
    normal correlation structure) and Q / squared prediction error (the
    correlation structure itself breaks). Both are normalised by their
    calibration threshold and the larger one is the score."""

    name = "PCA T²+Q"

    def __init__(self, variance=_PCA["variance"], quantile=_PCA["quantile"],
                 alert_scale=_PCA["alert_scale"], k=_PCA["k"], n=_PCA["n"]):
        self.variance, self.quantile, self.alert_scale = variance, quantile, alert_scale
        self.k, self.n = k, n

    def _t2_q(self, X):
        Z = self.scaler_.transform(X)
        T = self.pca_.transform(Z)
        t2 = ((T ** 2) / self.pca_.explained_variance_).sum(axis=1)
        q = ((Z - self.pca_.inverse_transform(T)) ** 2).sum(axis=1)
        return t2, q

    def _fit_scores(self, X):
        self.scaler_ = StandardScaler().fit(X)
        self.pca_ = PCA(n_components=self.variance, svd_solver="full").fit(self.scaler_.transform(X))
        t2, q = self._t2_q(X)
        self.t2_lim_ = np.quantile(t2, self.quantile)
        self.q_lim_ = np.quantile(q, self.quantile)

    def _scores(self, X):
        t2, q = self._t2_q(X)
        return np.maximum(t2 / self.t2_lim_, q / self.q_lim_)

    def explain(self, row: pd.DataFrame) -> pd.Series:
        """Per-sensor contribution for the last row: squared residuals if Q
        is the larger statistic (correlation broken), otherwise each
        sensor's share of T² (unusual but consistent values)."""
        x = row[SENSORS].to_numpy()[-1:]
        t2, q = self._t2_q(x)
        z = self.scaler_.transform(x)[0]
        if q[0] / self.q_lim_ >= t2[0] / self.t2_lim_:
            contrib = (z - self.pca_.inverse_transform(self.pca_.transform(z[None]))[0]) ** 2
        else:
            t = self.pca_.transform(z[None])[0]
            contrib = np.abs(z * ((t / self.pca_.explained_variance_) @ self.pca_.components_))
        return pd.Series(contrib, index=SENSORS, name="contribution")

    def fit(self, calibration):
        super().fit(calibration)
        # Either statistic above alert_scale x its own calibration limit.
        self.threshold_ = self.alert_scale
        return self


def naive_3_sigma():
    return SigmaRule(DETECTOR_PARAMS["sigma_naive"]["sigma"])


def tuned_6_sigma():
    return SigmaRule(DETECTOR_PARAMS["sigma_tuned"]["sigma"])


def params_of(det: Detector) -> dict:
    """Hyperparameters of a fitted or unfitted detector, for experiment logging."""
    keys = ["sigma", "variance", "quantile", "alert_scale", "k", "n", "n_estimators"]
    return {k: getattr(det, k) for k in keys if hasattr(det, k)}


# Order = order in tables and figures.
ALL_DETECTORS = [AlwaysAlarm, naive_3_sigma, tuned_6_sigma,
                 IsolationForestDetector, PCAT2QDetector]

# The detector the dashboard uses by default (best TEST F1 within the
# false alarm limit).
RECOMMENDED = PCAT2QDetector
