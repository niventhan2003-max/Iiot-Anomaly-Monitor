"""Evaluate all detectors on every SKAB run.

Protocol: for each run, fit on the first 400 rows (normal operation, labels
unused) and evaluate on the remaining rows. Settings were tuned on the DEV
runs (valve1); headline numbers are on the TEST runs (valve2 + other).
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without `pip install -e .`

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from iiot_ad import tracking  # noqa: E402
from iiot_ad.config import (CALIBRATION_ROWS, DEV_GROUPS, FIGURES_DIR, LABEL,  # noqa: E402
                            MAX_FALSE_ALARM_RATE, MODELS_DIR, RESULTS_DIR, TEST_GROUPS)
from iiot_ad.data import load_experiments  # noqa: E402
from iiot_ad.evaluate import evaluate_detector, roc_table, summarise  # noqa: E402
from iiot_ad.models import ALL_DETECTORS, RECOMMENDED, AlwaysAlarm, params_of  # noqa: E402

plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})
COLORS = {"Always alarm (reference)": "#BBBBBB", "3-sigma rule": "#9DB7DA", "6-sigma rule": "#4C72B0",
          "Isolation Forest": "#55A868", "PCA T²+Q": "#C44E52"}


def plot_summary(test):
    metrics = ["precision", "recall", "f1", "false_alarm_rate"]
    labels = ["Precision", "Recall", "F1", "False alarm rate\n(lower is better)"]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    width = 0.8 / len(test)
    for i, (_, row) in enumerate(test.iterrows()):
        xs = [m + i * width for m in range(len(metrics))]
        bars = ax.bar(xs, [row[m] for m in metrics], width, label=row["detector"],
                      color=COLORS.get(row["detector"], "#999999"))
        ax.bar_label(bars, fmt="%.2f", fontsize=6.5)
    ax.axhline(MAX_FALSE_ALARM_RATE, xmin=0.76, xmax=0.99, color="black", ls=":", lw=1)
    ax.set_xticks([m + width * (len(test) - 1) / 2 for m in range(len(metrics))], labels)
    ax.set_ylim(0, 1.08)
    ax.legend(fontsize=8, frameon=False, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.32))
    ax.set_title("Detector comparison on the 17 held-out TEST runs "
                 "(dotted line = 20% false alarm limit)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "results_summary.png")
    plt.close(fig)


def plot_roc(curves, aucs, test):
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    for name, (fpr, tpr) in curves.items():
        ax.plot(fpr, tpr, color=COLORS.get(name), lw=1.6, label=f"{name} (AUC {aucs[name]:.2f})")
        row = test[test["detector"] == name].iloc[0]
        ax.plot(row["false_alarm_rate"], row["recall"], "o", color=COLORS.get(name), ms=6)
    ax.plot([0, 1], [0, 1], color="#BBBBBB", ls="--", lw=1, label="Random guess (AUC 0.50)")
    ax.axvspan(0, MAX_FALSE_ALARM_RATE, color="#55A868", alpha=0.06)
    ax.set_xlabel("False alarm rate")
    ax.set_ylabel("Recall (share of fault seconds caught)")
    ax.set_title("TEST runs: every possible alert threshold\n"
                 "(dots = chosen operating point, green band = acceptable false alarms)", fontsize=9)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "results_roc_test.png")
    plt.close(fig)


def plot_detection(exp, detectors, fname):
    fig, axes = plt.subplots(len(detectors) + 1, 1, figsize=(11, 1.7 * (len(detectors) + 1)), sharex=True)
    t = np.arange(len(exp.df)) - CALIBRATION_ROWS
    fault = exp.df[LABEL].to_numpy().astype(bool)
    axes[0].plot(t, exp.df["Temperature"].to_numpy(), lw=0.8, color="#4C72B0")
    axes[0].set_ylabel("Temperature", fontsize=8)
    axes[0].set_title(f"{exp.key}: true fault (red strip) vs alerts raised (orange); dashed line = alert threshold", fontsize=10)
    for ax, make in zip(axes[1:], detectors):
        det = make().fit(exp.calibration)
        s, alerts = det.score(exp.df), det.predict(exp.df).astype(bool)
        ax.plot(t, s, lw=0.7, color="#555555")
        ax.axhline(det.threshold_, color="#DD5555", ls="--", lw=0.8)
        ax.fill_between(t, 0, 1, where=alerts, transform=ax.get_xaxis_transform(), color="#F2A900", alpha=0.35, lw=0)
        if det.name != "Isolation Forest":
            ax.set_yscale("symlog")
        ax.set_ylabel(det.name, fontsize=8)
    for ax in axes:
        ax.fill_between(t, 0, 0.06, where=fault, transform=ax.get_xaxis_transform(), color="#DD5555", alpha=0.8, lw=0)
        ax.axvline(0, color="grey", lw=0.6)
        ax.tick_params(labelsize=7)
    axes[-1].set_xlabel("seconds after calibration window (orange = alert, red strip = true fault)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / fname)
    plt.close(fig)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    experiments = load_experiments()

    results = [evaluate_detector(make, experiments) for make in ALL_DETECTORS]
    per_file = pd.concat([r[0] for r in results], ignore_index=True)
    scores = pd.concat([r[1] for r in results if len(r[1])], ignore_index=True)
    per_file.to_csv(RESULTS_DIR / "results_per_file.csv", index=False)

    by_split = summarise(per_file, by=("split", "detector"))
    by_group = summarise(per_file, by=("group", "detector"))
    curves, aucs = roc_table(scores, "test")
    _, dev_aucs = roc_table(scores, "dev")
    by_split["auc"] = [ (aucs if s == "test" else dev_aucs).get(d) for s, d in zip(by_split["split"], by_split["detector"])]
    by_split.to_csv(RESULTS_DIR / "results_by_split.csv", index=False)
    by_group.to_csv(RESULTS_DIR / "results_by_group.csv", index=False)

    test = by_split[by_split["split"] == "test"].reset_index(drop=True)
    pd.set_option("display.width", 160)
    for split in ["dev", "test"]:
        print(f"=== {split.upper()} runs ===")
        print(by_split[by_split["split"] == split].drop(columns="split").round(3).to_string(index=False), "\n")
    print("=== By fault group ===")
    print(by_group.round(3).to_string(index=False))

    plot_summary(test)
    plot_roc(curves, aucs, test)
    lookup = {e.key: e for e in experiments}
    real = [d for d in ALL_DETECTORS if d is not AlwaysAlarm]
    for key in ["valve2/0", "other/9"]:
        plot_detection(lookup[key], real, f"detection_{key.replace('/', '_')}.png")
    run_ids = log_to_mlflow(by_split)
    write_released_model(by_split, run_ids)
    print(f"\nResults written to {RESULTS_DIR}")


def log_to_mlflow(by_split):
    """One MLflow run per detector: parameters, DEV and TEST metrics, artefacts."""
    artifacts = [RESULTS_DIR / "results_by_split.csv", RESULTS_DIR / "results_by_group.csv",
                 FIGURES_DIR / "results_summary.png", FIGURES_DIR / "results_roc_test.png"]
    run_ids = {}
    for make in ALL_DETECTORS:
        det = make()
        with tracking.run(det.name, tags={"stage": "evaluation"}) as active:
            metrics = {}
            for split in ["dev", "test"]:
                row = by_split[(by_split["split"] == split) & (by_split["detector"] == det.name)].iloc[0]
                for m in ["precision", "recall", "f1", "false_alarm_rate", "median_delay_s", "auc"]:
                    if row[m] is not None and row[m] == row[m]:
                        metrics[f"{split}_{m}"] = row[m]
            tracking.log(params={"detector": det.name, **params_of(det),
                                 "calibration_rows": CALIBRATION_ROWS,
                                 "dev_groups": DEV_GROUPS, "test_groups": TEST_GROUPS},
                         metrics=metrics, artifacts=artifacts)
            run_ids[det.name] = active.info.run_id if active else None
    return run_ids


def write_released_model(by_split, run_ids):
    """Record which detector version is 'released' and the evidence behind it
    (a light-weight stand-in for a model registry entry, see MODEL_CARD.md)."""
    det = RECOMMENDED()
    test = by_split[(by_split["split"] == "test") & (by_split["detector"] == det.name)].iloc[0]
    entry = {
        "model": det.name, "class": type(det).__name__, "params": params_of(det),
        "released_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": tracking.git_commit(), "data_version": tracking.data_version(),
        "mlflow_run_id": run_ids.get(det.name),
        "test_metrics": {m: round(float(test[m]), 4) for m in
                         ["precision", "recall", "f1", "false_alarm_rate", "auc"]},
        "note": "The detector is re-fitted on the first calibration window of every run; "
                "this file pins the configuration, not fitted weights.",
    }
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (MODELS_DIR / "released_model.json").write_text(json.dumps(entry, indent=2))


if __name__ == "__main__":
    main()
