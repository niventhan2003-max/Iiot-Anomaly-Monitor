"""Week 7 - Solution evaluation beyond the headline metrics.

Writes to reports/results/ and reports/figures/:
  1. generalisation_gap.csv     train (calibration) vs DEV vs TEST false alarms / F1
     uncertainty_test.csv       95% bootstrap interval (over runs) for TEST F1 / false alarm rate
  2. confusion_matrix_test.png  recommended detector, TEST runs
  3. error_analysis_*.csv       errors by fault type and by position relative to the fault,
                                plus errors.csv (one row per error segment, with a cause label)
  4. business_case.csv          expected monthly cost / benefit per detector (assumptions in config.yaml)
  5. robustness.csv, long_run_healthy.csv             pipeline behaviour on missing values, schema change, out-of-range data
  6. latency.csv                per-reading processing time of the live monitor
  7. drift_between_runs.csv     PSI of every run's calibration window vs the anomaly-free reference
All numbers are also logged to MLflow as one run ("solution evaluation").
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without `pip install -e .`

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from iiot_ad import tracking  # noqa: E402
from iiot_ad.config import (BUSINESS, CALIBRATION_ROWS, CONTAMINATED_FILES, FIGURES_DIR,  # noqa: E402
                            LABEL, MAX_FALSE_ALARM_RATE, MONITORING, RESULTS_DIR, SENSORS,
                            describe_run)
from iiot_ad.data import load_anomaly_free, load_experiments  # noqa: E402
from iiot_ad.drift import PSI_THRESHOLD, psi_table  # noqa: E402
from iiot_ad.evaluate import split_of  # noqa: E402
from iiot_ad.metrics import (alert_episodes, confusion, episode_outcomes,  # noqa: E402
                             scores_from_counts)
from iiot_ad.models import ALL_DETECTORS, RECOMMENDED, AlwaysAlarm, smooth_alerts  # noqa: E402
from iiot_ad.stream import SensorReplay, StreamingMonitor  # noqa: E402
from iiot_ad.validate import DataValidationError  # noqa: E402

plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})
REAL = [d for d in ALL_DETECTORS if d is not AlwaysAlarm]


def fault_family(key: str) -> str:
    d = describe_run(key).lower()
    for word, fam in [("valve closed at the pump inlet", "valve (inlet)"),
                      ("valve closed at the pump outlet", "valve (outlet)"),
                      ("leak", "leak / fluid addition"), ("rotor", "rotor imbalance"),
                      ("water in the circuit", "water level"), ("cavitation", "cavitation"),
                      ("hot water", "hot water")]:
        if word in d:
            return fam
    return "other"


def predictions(experiments):
    """y_true / y_pred / calibration flags for every detector and clean run."""
    out = {}
    for make in REAL:
        rows = []
        for e in experiments:
            if e.key in CONTAMINATED_FILES:
                continue
            det = make().fit(e.calibration)
            pred = det.predict(e.df)
            rows.append(dict(run=e.key, split=split_of(e.group), det=det,
                             y_true=e.df[LABEL].to_numpy()[CALIBRATION_ROWS:].astype(int),
                             y_pred=pred[CALIBRATION_ROWS:], calib_pred=pred[:CALIBRATION_ROWS]))
        out[make().name] = rows
    return out


# ------------------------------------------------------------------ 1. gap
def generalisation_gap(preds):
    rows = []
    for name, runs in preds.items():
        calib = np.concatenate([r["calib_pred"][r["det"].n:] for r in runs])  # after smoothing warm-up
        row = {"detector": name, "train_false_alarm_rate": calib.mean()}
        for split in ["dev", "test"]:
            sel = [r for r in runs if r["split"] == split]
            c = confusion(np.concatenate([r["y_true"] for r in sel]),
                          np.concatenate([r["y_pred"] for r in sel]))
            s = scores_from_counts(c)
            row[f"{split}_false_alarm_rate"] = s["false_alarm_rate"]
            row[f"{split}_f1"] = s["f1"]
        row["far_gap_test_minus_train"] = row["test_false_alarm_rate"] - row["train_false_alarm_rate"]
        row["f1_gap_dev_minus_test"] = row["dev_f1"] - row["test_f1"]
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_ci(preds, n_boot=2000, seed=0):
    """Week 9 'give ranges, not single numbers': resample TEST runs with
    replacement and recompute pooled F1 and false alarm rate."""
    rng = np.random.default_rng(seed)
    rows = []
    for name, runs in preds.items():
        test = [r for r in runs if r["split"] == "test"]
        counts = np.array([[confusion(r["y_true"], r["y_pred"])[k] for k in ["tp", "fp", "fn", "tn"]]
                           for r in test])
        f1s, fars = [], []
        for _ in range(n_boot):
            tp, fp, fn, tn = counts[rng.integers(0, len(test), len(test))].sum(axis=0)
            s = scores_from_counts(dict(tp=tp, fp=fp, fn=fn, tn=tn))
            f1s.append(s["f1"])
            fars.append(s["false_alarm_rate"])
        per_run_f1 = [scores_from_counts(dict(zip(["tp", "fp", "fn", "tn"], c)))["f1"] for c in counts]
        rows.append({"detector": name,
                     "f1_ci_low": np.percentile(f1s, 2.5), "f1_ci_high": np.percentile(f1s, 97.5),
                     "far_ci_low": np.percentile(fars, 2.5), "far_ci_high": np.percentile(fars, 97.5),
                     "per_run_f1_median": np.median(per_run_f1),
                     "per_run_f1_iqr_low": np.percentile(per_run_f1, 25),
                     "per_run_f1_iqr_high": np.percentile(per_run_f1, 75)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 2. confusion
def plot_confusion(preds):
    name = RECOMMENDED().name
    test = [r for r in preds[name] if r["split"] == "test"]
    c = confusion(np.concatenate([r["y_true"] for r in test]), np.concatenate([r["y_pred"] for r in test]))
    m = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(m, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{m[i, j]:,}\n({m[i, j] / m[i].sum():.0%} of row)", ha="center", va="center",
                    color="white" if m[i, j] > m.max() / 2 else "black", fontsize=9)
    ax.set_xticks([0, 1], ["no alert", "alert"])
    ax.set_yticks([0, 1], ["normal", "fault"])
    ax.set_xlabel("Detector output")
    ax.set_ylabel("True state (label)")
    ax.set_title(f"{name}, TEST runs (seconds)\nMost misses are fault seconds before the alert starts",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrix_test.png")
    plt.close(fig)
    return c


# ------------------------------------------------------------------ 3. errors
def error_analysis(preds):
    by_family, by_position, segments = [], [], []
    for name, runs in preds.items():
        fam_counts, pos_counts = {}, {}
        for r in runs:
            y, p = r["y_true"], r["y_pred"]
            fam = fault_family(r["run"])
            c = confusion(y, p)
            f = fam_counts.setdefault(fam, dict(tp=0, fp=0, fn=0, tn=0, runs=0, detected=0))
            for k in ["tp", "fp", "fn", "tn"]:
                f[k] += c[k]
            f["runs"] += 1
            f["detected"] += int(episode_outcomes(y, p)["fault_detected"] or 0)
            # Where do false alarms happen: before, or after, the labelled fault?
            idx = np.flatnonzero(y)
            first, last = (idx[0], idx[-1]) if idx.size else (len(y), len(y))
            pos = np.where(np.arange(len(y)) < first, "before fault",
                           np.where(np.arange(len(y)) > last, "after fault", "during fault"))
            for where in ["before fault", "after fault"]:
                sel = (pos == where) & (y == 0)
                d = pos_counts.setdefault(where, dict(normal_s=0, false_alarm_s=0))
                d["normal_s"] += int(sel.sum())
                d["false_alarm_s"] += int((p[sel] == 1).sum())
            if name != RECOMMENDED().name:
                continue
            # Error segments for the recommended model, with a cause label.
            if idx.size:
                hits = np.flatnonzero(p[first:last + 1])
                if hits.size == 0:
                    segments.append(dict(run=r["run"], fault=describe_run(r["run"]), type="FN",
                                         start=first, length=int(last - first + 1),
                                         cause="missed fault: sensors stayed within the normal band"))
                elif hits[0] > 0:
                    segments.append(dict(run=r["run"], fault=describe_run(r["run"]), type="FN",
                                         start=first, length=int(hits[0]),
                                         cause="late detection: fault onset not yet visible in sensors"))
            for s, e in alert_episodes(p):
                if not y[s:e].any():
                    segments.append(dict(run=r["run"], fault=describe_run(r["run"]), type="FP",
                                         start=int(s), length=int(e - s),
                                         cause="post-fault: system not back to calibration state"
                                         if s > last else "pre-fault: drift within normal operation"))
        for fam, f in fam_counts.items():
            by_family.append({"detector": name, "fault_family": fam, "runs": f["runs"],
                              "faults_detected": f"{f['detected']}/{f['runs']}",
                              **{k: v for k, v in scores_from_counts(f).items()}})
        for where, d in pos_counts.items():
            by_position.append({"detector": name, "segment": where, **d,
                                "false_alarm_rate": d["false_alarm_s"] / d["normal_s"] if d["normal_s"] else None})
    seg = pd.DataFrame(segments).sort_values("length", ascending=False)
    return pd.DataFrame(by_family), pd.DataFrame(by_position), seg


# ------------------------------------------------------------------ 4. business
def false_callouts_healthy(make, every=0, lag=0):
    """Alert episodes per hour on the long anomaly-free recording (2.6 h of
    healthy operation, never used for tuning). Optional sliding
    recalibration: every `every` s, refit on the 400 s window ending `lag` s ago."""
    df = load_anomaly_free()
    n = len(df)
    det = make().fit(df.iloc[:CALIBRATION_ROWS])
    score, thr, t = np.zeros(n), np.zeros(n), CALIBRATION_ROWS
    while t < n:
        end = min(n, t + every) if every else n
        score[t:end] = det.score(df.iloc[:end])[t:end]
        thr[t:end] = det.threshold_
        t = end
        if every and t - lag - CALIBRATION_ROWS >= 0:
            det = make().fit(df.iloc[t - lag - CALIBRATION_ROWS:t - lag])
    p = smooth_alerts(score > thr, det.k, det.n)[CALIBRATION_ROWS:]
    hours = len(p) / 3600
    return {"alarm_share": p.mean(), "episodes": len(alert_episodes(p)),
            "episodes_per_hour": len(alert_episodes(p)) / hours, "hours": hours}


def business_case(preds):
    """Break-even analysis (assumptions in config.yaml -> business).

    Value side: faults per month x detection rate (TEST) x cost avoided.
    Cost side: false call-outs x cost per call-out + running cost.
    The number that decides the case is how many false call-outs per pump
    per day the fleet can afford before the system loses money; it is set
    against the call-out rate measured on 2.6 h of healthy operation."""
    b = BUSINESS
    faults_month = b["pumps_monitored"] * b["faults_per_pump_per_year"] / 12
    pump_days = b["pumps_monitored"] * b["operating_hours_per_month"] / 24
    rows = []
    for make in REAL:
        name = make().name
        test = [r for r in preds[name] if r["split"] == "test"]
        detection = float(np.mean([episode_outcomes(r["y_true"], r["y_pred"])["fault_detected"] for r in test]))
        value = faults_month * detection * b["value_detected_fault"]
        affordable = max(value - b["solution_cost_per_month"], 0) / b["cost_false_alarm_episode"]
        healthy = false_callouts_healthy(make)
        measured_per_pump_day = healthy["episodes_per_hour"] * 24
        callout_cost = measured_per_pump_day * pump_days * b["cost_false_alarm_episode"]
        net = value - callout_cost - b["solution_cost_per_month"]
        rows.append({
            "detector": name, "fault_detection_rate_test": detection,
            "value_of_detected_faults_eur_month": value,
            "break_even_false_callouts_per_pump_day": affordable / pump_days,
            "measured_false_callouts_per_pump_day": measured_per_pump_day,
            "healthy_run_alarm_share": healthy["alarm_share"],
            "net_eur_month_at_measured_rate": net,
            "callout_reduction_needed_x": measured_per_pump_day / (affordable / pump_days)
            if affordable else None,
        })
    return pd.DataFrame(rows)


def long_run_check():
    """Week 7 'feed a new period through the pipeline': the 2.6 h healthy run,
    with and without sliding recalibration (every 300 s, 600 s lag)."""
    rows = []
    for make in REAL:
        for every, lag, label in [(0, 0, "calibrate once (current design)"),
                                  (300, 600, "recalibrate every 5 min (10 min lag)")]:
            r = false_callouts_healthy(make, every, lag)
            rows.append({"detector": make().name, "strategy": label,
                         "alarm_share_healthy": r["alarm_share"], "alert_episodes": r["episodes"],
                         "hours": r["hours"]})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 5. robustness
def robustness(exp):
    make = RECOMMENDED
    base = StreamingMonitor(make)
    for ts, r in SensorReplay(exp.df):
        base.update(ts, r)
    base_alerts = base.history_frame()["alert"].to_numpy()
    rows = []

    rng = np.random.default_rng(0)
    gappy = exp.df[SENSORS].copy()
    mask = rng.random(gappy.shape) < 0.05
    mask[0] = False
    gappy = gappy.mask(mask)
    mon = StreamingMonitor(make)
    for ts, r in SensorReplay(gappy):
        mon.update(ts, r)
    h = mon.history_frame()
    rows.append({"test": "5% of sensor values missing (random)", "result": "ran to completion",
                 "readings_flagged": int(h["data_issue"].str.contains("imputed").sum()),
                 "alert_agreement_with_clean_run": float((h["alert"].to_numpy() == base_alerts).mean())})

    try:
        mon = StreamingMonitor(make)
        renamed = exp.df[SENSORS].rename(columns={"Pressure": "pressure_bar"})
        for ts, r in renamed.iterrows():
            mon.update(ts, r)
        result = "NOT caught"
    except DataValidationError as err:
        result = f"stopped before scoring: {err}"
    rows.append({"test": "schema change: provider renames 'Pressure'", "result": result,
                 "readings_flagged": None, "alert_agreement_with_clean_run": None})

    spiky = exp.df[SENSORS].copy()
    spiky.iloc[600:605, spiky.columns.get_loc("Temperature")] = 400.0
    mon = StreamingMonitor(make)
    for ts, r in SensorReplay(spiky):
        mon.update(ts, r)
    h = mon.history_frame()
    rows.append({"test": "out-of-range: Temperature 400 °C for 5 s", "result": "flagged and alerted"
                 if h.loc[600:610, "alert"].any() else "flagged only",
                 "readings_flagged": int(h["data_issue"].str.contains("out_of_range").sum()),
                 "alert_agreement_with_clean_run": None})

    rows.append({"test": "unseen fault types (TEST groups not in DEV)", "result": "see results_by_group.csv",
                 "readings_flagged": None, "alert_agreement_with_clean_run": None})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 6. latency
def latency(exp):
    rows = []
    for make in REAL:
        mon = StreamingMonitor(make)
        times = []
        fit_ms = None
        for ts, r in SensorReplay(exp.df):
            t0 = time.perf_counter()
            mon.update(ts, r)
            dt = (time.perf_counter() - t0) * 1000
            if mon.t == CALIBRATION_ROWS:
                fit_ms = dt
            elif mon.t > CALIBRATION_ROWS:
                times.append(dt)
        rows.append({"detector": mon.detector.name, "calibration_fit_ms": fit_ms,
                     "p50_ms_per_reading": np.percentile(times, 50),
                     "p95_ms_per_reading": np.percentile(times, 95),
                     "max_ms_per_reading": np.max(times),
                     "budget_ms": MONITORING["max_latency_ms"],
                     "headroom_x": MONITORING["max_latency_ms"] / np.percentile(times, 95)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 7. drift
def drift(experiments):
    ref = load_anomaly_free()
    table = pd.DataFrame({e.key: psi_table(ref, e.calibration) for e in experiments}).T
    table["max_psi"] = table[SENSORS].max(axis=1)
    table["shift_vs_reference"] = np.where(table["max_psi"] > PSI_THRESHOLD, "major", "stable")
    from matplotlib.colors import BoundaryNorm, ListedColormap
    cmap = ListedColormap(["#DCE9F5", "#F2C14E", "#C44E52"])
    norm = BoundaryNorm([0, 0.10, PSI_THRESHOLD, 1e9], cmap.N)
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.imshow(table[SENSORS].T.to_numpy(), cmap=cmap, norm=norm, aspect="auto")
    ax.set_xticks(range(len(table)), table.index, rotation=90, fontsize=6)
    ax.set_yticks(range(len(SENSORS)), [s.replace("RMS", "").replace("Volume Flow Rate", "Flow")
                                        for s in SENSORS], fontsize=7)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=l) for c, l in
                       zip(cmap.colors, ["stable (<0.10)", "moderate (0.10-0.25)", "major (>0.25)"])],
              fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title("PSI of each run's calibration window vs the anomaly-free reference: almost every "
                 "sensor shifts majorly between runs,\nso a model fitted once would drift; each run is "
                 "calibrated on its own data", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "drift_between_runs.png")
    plt.close(fig)
    return table


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    experiments = load_experiments()
    preds = predictions(experiments)
    pd.set_option("display.width", 170)

    gap = generalisation_gap(preds)
    gap.to_csv(RESULTS_DIR / "generalisation_gap.csv", index=False)
    print("1. Generalisation gap\n", gap.round(3).to_string(index=False), "\n")

    ci = bootstrap_ci(preds)
    ci.to_csv(RESULTS_DIR / "uncertainty_test.csv", index=False)
    print("1b. 95% bootstrap intervals over TEST runs\n", ci.round(3).to_string(index=False), "\n")

    c = plot_confusion(preds)
    print("2. Confusion (recommended, TEST):", c, "\n")

    fam, pos, seg = error_analysis(preds)
    fam.to_csv(RESULTS_DIR / "error_analysis_by_fault_family.csv", index=False)
    pos.to_csv(RESULTS_DIR / "error_analysis_false_alarm_position.csv", index=False)
    seg.to_csv(RESULTS_DIR / "errors.csv", index=False)
    print("3a. By fault family\n", fam[fam.detector == RECOMMENDED().name].round(3).to_string(index=False))
    print("3b. Where false alarms happen\n", pos.round(3).to_string(index=False))
    print("3c. Error causes (recommended)\n", seg.groupby(["type", "cause"])["length"]
          .agg(["count", "sum"]).to_string(), "\n")

    biz = business_case(preds)
    biz.to_csv(RESULTS_DIR / "business_case.csv", index=False)
    print("4. Business case (illustrative assumptions in config.yaml)\n", biz.round(3).to_string(index=False), "\n")

    lookup = {e.key: e for e in experiments}
    rob = robustness(lookup["valve2/0"])
    rob.to_csv(RESULTS_DIR / "robustness.csv", index=False)
    print("5. Robustness\n", rob.to_string(index=False), "\n")

    lr = long_run_check()
    lr.to_csv(RESULTS_DIR / "long_run_healthy.csv", index=False)
    print("5b. Long healthy run (2.6 h)\n", lr.round(3).to_string(index=False), "\n")

    lat = latency(lookup["valve2/0"])
    lat.to_csv(RESULTS_DIR / "latency.csv", index=False)
    print("6. Latency\n", lat.round(3).to_string(index=False), "\n")

    dr = drift(experiments)
    dr.round(3).to_csv(RESULTS_DIR / "drift_between_runs.csv")
    print(f"7. Drift: {int((dr['max_psi'] > PSI_THRESHOLD).sum())}/{len(dr)} runs show a major shift vs reference")

    rec = RECOMMENDED().name
    with tracking.run("solution evaluation", tags={"stage": "evaluation", "model": rec}):
        g = gap[gap.detector == rec].iloc[0]
        bz = biz[biz.detector == rec].iloc[0]
        lt = lat[lat.detector == rec].iloc[0]
        tracking.log(
            params={"recommended": rec, **{f"biz_{k}": v for k, v in BUSINESS.items()}},
            metrics={"train_far": g.train_false_alarm_rate, "test_far": g.test_false_alarm_rate,
                     "net_eur_month": bz.net_eur_month_at_measured_rate,
                     "break_even_callouts_pump_day": bz.break_even_false_callouts_per_pump_day,
                     "measured_callouts_pump_day": bz.measured_false_callouts_per_pump_day,
                     "p95_latency_ms": lt.p95_ms_per_reading,
                     "runs_with_major_drift": int((dr['max_psi'] > PSI_THRESHOLD).sum())},
            artifacts=[RESULTS_DIR / f for f in ["generalisation_gap.csv", "business_case.csv", "errors.csv",
                                                 "robustness.csv", "latency.csv", "long_run_healthy.csv",
                                                 "uncertainty_test.csv"]]
            + [FIGURES_DIR / "confusion_matrix_test.png", FIGURES_DIR / "drift_between_runs.png"])
    print(f"\nWritten to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
