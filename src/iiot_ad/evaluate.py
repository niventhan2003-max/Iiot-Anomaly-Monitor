"""Run detectors over SKAB runs and aggregate the results."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from .config import CALIBRATION_ROWS, CONTAMINATED_FILES, DEV_GROUPS, LABEL
from .metrics import confusion, detection_delay, scores_from_counts


def split_of(group: str) -> str:
    return "dev" if group in DEV_GROUPS else "test"


def evaluate_detector(make_detector, experiments):
    """Fit a fresh detector on each run's calibration window and evaluate on
    the rest of that run.

    Returns (per_file metrics, pooled normalised scores for ROC analysis)."""
    rows, scores = [], []
    for exp in experiments:
        det = make_detector().fit(exp.calibration)
        y_true = exp.df[LABEL].to_numpy()[CALIBRATION_ROWS:]
        y_pred = det.predict(exp.df)[CALIBRATION_ROWS:]
        counts = confusion(y_true, y_pred)
        rows.append({
            "detector": det.name, "file": exp.key, "group": exp.group,
            "split": split_of(exp.group), "contaminated": exp.key in CONTAMINATED_FILES,
            **counts, **scores_from_counts(counts),
            "delay_s": detection_delay(y_true, y_pred),
        })
        if det.threshold_ > 0 and exp.key not in CONTAMINATED_FILES:
            # Divide by the run's own threshold so scores are comparable
            # across runs: > 1 means "above this run's alert threshold".
            s = det.score(exp.df)[CALIBRATION_ROWS:] / det.threshold_
            scores.append(pd.DataFrame({"detector": det.name, "split": split_of(exp.group),
                                        "score": s, "y": y_true}))
    return pd.DataFrame(rows), (pd.concat(scores) if scores else pd.DataFrame())


def summarise(per_file: pd.DataFrame, by=("detector",)) -> pd.DataFrame:
    """Micro-averaged metrics (counts pooled across runs) plus detection
    stats. Contaminated runs are excluded."""
    clean = per_file[~per_file["contaminated"]]
    out = []
    for keys, g in clean.groupby(list(by), sort=False):
        counts = g[["tp", "fp", "fn", "tn"]].sum().to_dict()
        delays = g["delay_s"].dropna()
        keys = keys if isinstance(keys, tuple) else (keys,)
        out.append({
            **dict(zip(by, keys)), "runs": len(g), **scores_from_counts(counts),
            "faults_detected": f"{delays.size}/{len(g)}",
            "median_delay_s": float(np.median(delays)) if delays.size else None,
        })
    return pd.DataFrame(out)


def roc_table(scores: pd.DataFrame, split="test"):
    """Threshold-free comparison: ROC curve (recall vs false alarm rate) and
    AUC per detector, pooled over the runs of one split."""
    curves, aucs = {}, {}
    for name, g in scores[scores["split"] == split].groupby("detector", sort=False):
        fpr, tpr, _ = roc_curve(g["y"], g["score"])
        curves[name] = (fpr, tpr)
        aucs[name] = roc_auc_score(g["y"], g["score"])
    return curves, aucs
