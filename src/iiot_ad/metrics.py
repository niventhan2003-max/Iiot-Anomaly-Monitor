"""Evaluation metrics for point-wise anomaly detection."""
from __future__ import annotations

import numpy as np


def confusion(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    return {
        "tp": int(((y_true == 1) & (y_pred == 1)).sum()),
        "fp": int(((y_true == 0) & (y_pred == 1)).sum()),
        "fn": int(((y_true == 1) & (y_pred == 0)).sum()),
        "tn": int(((y_true == 0) & (y_pred == 0)).sum()),
    }


def scores_from_counts(c: dict) -> dict:
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    far = fp / (fp + tn) if fp + tn else 0.0  # false alarm rate
    return {"precision": precision, "recall": recall, "f1": f1, "false_alarm_rate": far}


def detection_delay(y_true, y_pred):
    """Seconds (rows at 1 Hz) from the first labelled anomalous row to the
    first alert at or after it. None if the fault is never detected."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    if y_true.sum() == 0:
        return None
    start = int(np.argmax(y_true == 1))
    hits = np.flatnonzero(y_pred[start:] == 1)
    return int(hits[0]) if hits.size else None


def alert_episodes(y_pred) -> list[tuple[int, int]]:
    """Consecutive runs of alerts as (start, end_exclusive) index pairs."""
    y = np.concatenate([[0], np.asarray(y_pred).astype(int), [0]])
    edges = np.flatnonzero(np.diff(y))
    return list(zip(edges[::2], edges[1::2]))


def episode_outcomes(y_true, y_pred) -> dict:
    """Event-level view used for the business case: how many alert episodes
    overlap the true fault (useful) and how many do not (false call-outs),
    and whether the fault was caught at all."""
    y_true = np.asarray(y_true).astype(int)
    eps = alert_episodes(y_pred)
    hit = [y_true[s:e].any() for s, e in eps]
    return {"episodes": len(eps), "true_episodes": int(sum(hit)),
            "false_episodes": int(len(hit) - sum(hit)),
            "fault_detected": bool(any(hit)) if y_true.any() else None}
