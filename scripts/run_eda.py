"""Exploratory data analysis. Writes figures to reports/figures/ and a
summary table to reports/results/."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without `pip install -e .`

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from iiot_ad.config import FIGURES_DIR, LABEL, RESULTS_DIR, SENSORS  # noqa: E402
from iiot_ad.data import load_anomaly_free, load_experiments  # noqa: E402

plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})
NORMAL, FAULT = "#4C72B0", "#DD5555"


def dataset_overview(experiments, free):
    rows = [{"file": "anomaly-free", "group": "anomaly-free", "rows": len(free),
             "anomaly_pct": 0.0, "missing": int(free.isna().sum().sum()),
             "first_anomaly_row": None}]
    for e in experiments:
        y = e.df[LABEL]
        rows.append({"file": e.key, "group": e.group, "rows": len(e.df),
                     "anomaly_pct": round(100 * y.mean(), 1),
                     "missing": int(e.df.isna().sum().sum()),
                     "first_anomaly_row": int(y.to_numpy().argmax())})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "eda_dataset_overview.csv", index=False)
    by_group = df.groupby("group").agg(files=("file", "count"), rows=("rows", "sum"),
                                       mean_anomaly_pct=("anomaly_pct", "mean"))
    by_group.to_csv(RESULTS_DIR / "eda_by_group.csv")
    return df, by_group


def plot_example_run(exp, fname):
    fig, axes = plt.subplots(len(SENSORS), 1, figsize=(11, 13), sharex=True)
    y = exp.df[LABEL].to_numpy().astype(bool)
    t = range(len(exp.df))
    for ax, s in zip(axes, SENSORS):
        v = exp.df[s].to_numpy()
        ax.plot(t, v, color=NORMAL, lw=0.8)
        ax.fill_between(t, v.min(), v.max(), where=y, color=FAULT, alpha=0.15, lw=0)
        ax.axvline(400, color="grey", ls="--", lw=0.8)
        ax.set_ylabel(s.replace("RMS", "").replace("Volume Flow Rate", "Flow"), fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0].set_title(f"{exp.key}: sensor readings (red = labelled anomaly, "
                      f"dashed = end of calibration window)", fontsize=10)
    axes[-1].set_xlabel("seconds since start of run")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / fname)
    plt.close(fig)


def plot_normal_vs_fault(experiments):
    allrows = pd.concat([e.df.assign(group=e.group) for e in experiments])
    fig, axes = plt.subplots(2, 4, figsize=(13, 6))
    for ax, s in zip(axes.flat, SENSORS):
        normal = allrows.loc[allrows[LABEL] == 0, s]
        fault = allrows.loc[allrows[LABEL] == 1, s]
        lo, hi = allrows[s].quantile([0.005, 0.995])
        bins = 50
        ax.hist(normal.clip(lo, hi), bins=bins, color=NORMAL, alpha=0.6, density=True, label="normal")
        ax.hist(fault.clip(lo, hi), bins=bins, color=FAULT, alpha=0.6, density=True, label="anomaly")
        ax.set_title(s, fontsize=9)
        ax.tick_params(labelsize=7)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Sensor distributions, normal vs anomalous rows (all fault runs pooled)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_distributions_normal_vs_anomaly.png")
    plt.close(fig)


def plot_correlation(free):
    corr = free[SENSORS].corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    labels = [s.replace("RMS", "").replace("Volume Flow Rate", "Flow") for s in SENSORS]
    ax.set_xticks(range(len(SENSORS)), labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(SENSORS)), labels, fontsize=8)
    for i in range(len(SENSORS)):
        for j in range(len(SENSORS)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Sensor correlation during normal operation (anomaly-free run)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_correlation_normal.png")
    plt.close(fig)
    corr.to_csv(RESULTS_DIR / "eda_correlation_normal.csv")


def plot_run_drift(experiments):
    """Shows why each run is calibrated separately: the 'normal' level of a
    sensor shifts between runs recorded on different days."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, s in zip(axes, ["Temperature", "Pressure"]):
        means = [e.calibration[s].mean() for e in experiments]
        ax.bar(range(len(means)), means, color=NORMAL)
        ax.set_title(f"{s}: mean during each run's calibration window", fontsize=9)
        ax.set_xlabel("run index")
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_baseline_drift_between_runs.png")
    plt.close(fig)


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    experiments = load_experiments()
    free = load_anomaly_free()

    overview, by_group = dataset_overview(experiments, free)
    print("Dataset by group:\n", by_group, "\n")
    print("Total rows:", overview["rows"].sum(), "| missing values:", overview["missing"].sum())

    stats = free[SENSORS].describe().T
    stats.to_csv(RESULTS_DIR / "eda_sensor_stats_normal.csv")
    print("\nSensor stats (anomaly-free run):\n", stats.round(3))

    lookup = {e.key: e for e in experiments}
    plot_example_run(lookup["valve1/0"], "eda_example_valve1_0.png")
    plot_example_run(lookup["other/9"], "eda_example_other_9_rotor_imbalance.png")
    plot_normal_vs_fault(experiments)
    plot_correlation(free)
    plot_run_drift(experiments)
    print(f"\nFigures written to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
