# Week 7 · Solution Evaluation

All numbers come from `python run_pipeline.py` (stages `evaluate` and `solution`) and
are logged to MLflow. Tables: `reports/results/`. Figures: `reports/figures/`.

## 4.0 Summary – the verdict

> **Pilot in shadow mode; do not dispatch technicians from it yet.** Within the agreed
> 20% false alarm limit, PCA T²+Q catches 15 of 17 unseen faults (F1 0.66, 95% interval
> 0.49–0.79) and explains which sensors are abnormal, and it beats the naive 3-sigma rule,
> which needs 44% false alarms. But it is statistically tied with a tuned 6-sigma rule, and
> on 2.5 hours of healthy operation every detector alarms > 90% of the time because the
> fluid slowly heats up. At the measured rate the call-out cost far outweighs the value of
> detected faults. The next step is a longer, drift-aware calibration, tested in shadow mode
> before any alert reaches a technician.

## 4.1 Setup

| | |
|---|---|
| Test data | 17 TEST runs (`valve2`, `other`), never used for tuning; `other/2` excluded (fault inside calibration window) |
| Protocol | Fit on the first 400 s of each run, evaluate on the rest; one prediction per second, causal |
| Primary metric | F1 at a false alarm rate ≤ 20% (fixed in Week 1) |
| Secondary metrics | Faults detected (event level), median detection delay, ROC AUC, false alarm rate |
| Naive baseline | *Always alarm* |
| Existing benchmark | *3-sigma rule*: the rule a plant engineer would set today. External reference: SKAB leaderboard |

## 4.2 Results vs baseline and benchmark

| Detector | Precision | Recall | F1 (95% CI over runs) | False alarm rate | Faults detected | Median delay | AUC |
|---|---|---|---|---|---|---|---|
| Always alarm (naive) | 0.55 | 1.00 | 0.71 | 100% ❌ | 17/17 | 0 s | – |
| 3-sigma rule (today's rule) | 0.70 | 0.88 | 0.78 (0.72–0.83) | 44% ❌ | 17/17 | 1 s | 0.80 |
| 6-sigma rule (tuned) | 0.79 | 0.55 | 0.65 (0.47–0.78) | 17% ✅ | 15/17 | 18 s | 0.80 |
| Isolation Forest | 0.74 | 0.77 | 0.75 (0.68–0.82) | 32% ❌ | 17/17 | 5 s | 0.77 |
| **PCA T²+Q** | 0.78 | 0.57 | **0.66 (0.49–0.79)** | 19.7% ✅ | 15/17 | 61 s | 0.80 |

* **The gap that matters:** the 3-sigma rule's higher F1 comes from alarming on 44% of
  normal seconds; at the agreed limit it is not usable. Within the limit, PCA T²+Q is 0.01 F1
  ahead of the tuned 6-sigma rule, which is inside the noise (intervals overlap almost
  completely; AUC 0.80 for both).
* **Why PCA T²+Q is still recommended:** it gives per-sensor explanations for every alert,
  and its Q statistic detects faults that break the *relationship* between sensors without
  pushing any one sensor out of range (unit test `test_pca_q_statistic_catches_broken_correlation`).
  On a pure-score tie, the module's rule "simpler wins" would favour the 6-sigma rule; this
  is recorded as an open decision for the stakeholder.
* **Isolation Forest does not transfer:** its scores sit in a narrow band, so the DEV-tuned
  threshold gives 32% false alarms on TEST.

![Detector comparison](../reports/figures/results_summary.png)

## 4.3 Overfitting / generalisation gap (`generalisation_gap.csv`)

| Detector | False alarms on calibration (train) | DEV | TEST |
|---|---|---|---|
| 6-sigma rule | 0.0% | 14.5% | 17.4% |
| Isolation Forest | 0.5% | 18.4% | 31.9% |
| PCA T²+Q | 0.0% | 16.6% | 19.7% |

Every detector is silent on its own calibration window and alarms 15–32% on later normal
seconds: the model has learned a *narrow* picture of normal from 400 s. DEV → TEST F1 does
not drop (TEST has a slightly higher fault share), so tuning did not overfit DEV, but the
train → test gap in false alarms is the main weakness (see 4.5).

## 4.4 Where the model fails (error analysis)

**By fault family** (PCA T²+Q, `error_analysis_by_fault_family.csv`)

| Fault family | Runs | Detected | Recall | F1 |
|---|---|---|---|---|
| Hot water | 1 | 1/1 | 0.94 | 0.92 |
| Rotor imbalance | 5 | 5/5 | 0.81 | 0.80 |
| Water level | 2 | 2/2 | 0.53 | 0.61 |
| Valve (inlet, DEV) | 16 | 13/16 | 0.48 | 0.59 |
| Valve (outlet) | 4 | 4/4 | 0.41 | 0.53 |
| Cavitation | 2 | 1/2 | 0.41 | 0.52 |
| Leak / fluid addition | 3 | 2/3 | 0.34 | 0.50 |

**Error causes** (`errors.csv`, one row per error segment; PCA T²+Q, DEV and TEST runs)

| Type | Cause | Segments | Seconds |
|---|---|---|---|
| Miss | *Late detection*: the fault is labelled but not yet visible in the sensors (e.g. valve closure shows up only when motor temperature starts to fall, a minute later) | 24 | 2,260 |
| Miss | *Missed fault*: sensors stay inside the normal band (`other/3` leak, `other/13` cavitation) | 5 | 1,869 |
| False alarm | *Post-fault*: the system has not returned to its calibration state after the fault | 41 | 556 |
| False alarm | *Pre-fault*: drift during normal operation | 3 | 66 |

**False alarms by position** (`error_analysis_false_alarm_position.csv`): PCA T²+Q alarms on
**6%** of normal seconds *before* the fault but **32%** *after* it. Most "false" alarms are
therefore the plant still being disturbed after the labelled fault ends, which point-wise
labels count as errors. An operator would see them as the same incident.

## 4.5 Business case (`business_case.csv`, assumptions in `config.yaml → business`)

Illustrative assumptions (to be replaced with real maintenance data): 20 pumps, 2 faults
per pump per year, €8,000 per unplanned stop, €6,500 saved when a fault is caught early,
€150 per false call-out, €400/month running cost.

| | PCA T²+Q | 6-sigma |
|---|---|---|
| Value of detected faults | €19,100 / month | €19,100 / month |
| False call-outs the fleet can afford (break-even) | **0.21 per pump per day** | 0.21 |
| False call-outs measured on 2.5 h healthy run | **67 per pump per day** | 29 |
| Reduction needed to break even | ≈ 320× | ≈ 140× |

**Error costs:** a false negative (missed fault, €8,000) costs ≈ 50 false call-outs (€150),
so the threshold should lean towards recall, *but only once* false alarms during healthy
operation are near zero. The decision is most sensitive to the false call-out rate, not to
the cost assumptions: even at €50 per call-out the case stays negative by a wide margin.

**Pilot plan (shadow mode):** 3 months on 2–3 pumps; alerts logged, not dispatched.
Business metric: share of alert episodes confirmed by technicians and false episodes per
pump-day; target ≤ 0.2 false episodes per pump-day with ≥ 80% of real faults flagged before
a stop. Stop rule: > 1 false episode per pump-day after the first month. Decision owner:
maintenance team lead with the plant manager.

**Fairness and bias:** no personal data and no decisions about people, so demographic
fairness does not apply. The relevant "groups" are fault types and pumps: performance is
uneven (leak recall 0.34 vs rotor imbalance 0.81), so a quiet dashboard must not be read as
"no leak". The system is advisory only and never stops the pump; if it ever became a
safety component of machinery, it could be classed as high-risk under the EU AI Act.

## 4.6 Full solution check

**Robustness** (`robustness.csv`, replaying `valve2/0` with injected problems)

| Test | Result |
|---|---|
| 5% of sensor values missing at random | Runs to completion; 376 readings flagged `imputed`; alerts agree with the clean run on 99.2% of seconds |
| Schema change (provider renames `Pressure`) | Stops before scoring with `DataValidationError` – no silent wrong prediction |
| Out-of-range value (Temperature 400 °C for 5 s) | All 5 readings flagged `out_of_range` and an alert is raised |
| Unseen fault types | TEST contains 6 fault families not in DEV (table 4.4) |
| **New period: 2.5 h of healthy operation** | **Fails:** 93% of seconds in alert for PCA T²+Q (94–99% for the others). Fluid temperature rises steadily (≈ +43 σ of the calibration spread after 2.5 h). Recalibrating every 5 min on a 10-min-old window lowers this to 58% but does not solve it (`long_run_healthy.csv`). |

**Latency, scale and running cost** (`latency.csv`)

| Detector | Fit on calibration | p95 per reading | Headroom vs 1 s budget |
|---|---|---|---|
| PCA T²+Q | 7 ms | 0.6 ms | > 1,000× |
| 6-sigma rule | 6 ms | 0.7 ms | > 1,000× |
| Isolation Forest | 119 ms | 4.7 ms | ≈ 200× |

One small server can monitor hundreds of pumps at 1 Hz. Maintenance effort is the real cost
(recalibration after maintenance, threshold reviews): estimated 4–8 h per month.

**Monitoring after go-live** (`drift.py`, `drift_between_runs.png`)

| Signal | Threshold | Action |
|---|---|---|
| Alarm share in the last hour with no confirmed fault | > 20% (the Week 1 limit) | Recalibrate on the last 400 s of confirmed-normal data; review if it repeats |
| PSI of recent non-alerting readings vs the calibration window, per sensor | > 0.25 | Flag the detector as stale; recalibrate |
| Known change points (maintenance, restart, set-point change) | always | Recalibrate before alerts are trusted again |
| Confirmed-fault share of alert episodes (technician feedback) | < 50% over 30 episodes | Review thresholds on new DEV data |

Between runs, 34/34 calibration windows differ majorly from the anomaly-free reference
(PSI > 0.25 on accelerometers, temperatures and flow): a single model fitted once would
not work across days, which is why calibration is per run.

## 4.7 Limitations and next steps

1. **Calibration too short for continuous operation** – longest-impact limitation. Next:
   calibrate on hours of normal data covering warm-up, or model slow thermal sensors
   with a trend term, then re-run this evaluation on the anomaly-free run first.
2. **Late detection of valve faults** (median 61 s) – try change-point methods (CUSUM)
   on the most affected sensors.
3. **Point-wise labels** count post-fault recovery as false alarms – add event-based
   scoring (e.g. NAB score) next to F1.
4. **Testbed data only**, cost figures are assumptions – the shadow-mode pilot replaces
   both with real evidence.

**Appendix:** ROC curves `results_roc_test.png`, per-run results `results_per_file.csv`,
confusion matrix `confusion_matrix_test.png`, all MLflow runs (`mlflow ui`).
