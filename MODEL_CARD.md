# Model card – PCA T²+Q pump anomaly detector (v1.1)

Format after Mitchell et al. (2019). Release record: `models/released_model.json`
(parameters, git commit, data version `a5e25031864b`, MLflow run ID). Update this card with
every new model version.

## Model details
- **Type:** unsupervised multivariate statistical process control. Standardise 8 sensors →
  PCA keeping 85% of variance → Hotelling's T² (unusual values inside the normal correlation
  structure) and Q / squared prediction error (correlation structure broken). Score = the
  larger of T²/limit and Q/limit, limits = 99.5% quantile on calibration data.
- **Alert rule:** score > 3.0 (operating point chosen on DEV) in at least 5 of the last 10 s.
- **Fitting:** re-fitted on the first 400 s (calibration window) of every run; no labels.
- **Code:** `src/iiot_ad/models.py · PCAT2QDetector`; parameters in `config.yaml → detectors.pca_t2q`.

## Intended use
- **Primary use:** advisory early warning for a pump-driven water circulation loop: shows an
  operator *that* the process deviates from its calibrated normal and *which* sensors
  contribute most.
- **Intended users:** control-room operators and maintenance planners, in shadow mode first.
- **Out of scope:** automatic shutdown or any safety function; fault-type diagnosis; continuous
  multi-hour monitoring without recalibration; other machines or sensor sets without
  re-validation; any decision about people.

## Training data
- SKAB v0.9 (Katser & Kozitsin, 2020), <https://github.com/waico/SKAB>, GPL-3.0; 8 sensors at 1 Hz.
- Each run's own first 400 s (assumed normal) is the only training data for that run.
- Settings (threshold scale, smoothing, variance) chosen on DEV = 16 `valve1` runs.

## Metrics (17 held-out TEST runs, unseen fault types)

| | PCA T²+Q | 6-sigma rule | 3-sigma rule (today) | Always alarm |
|---|---|---|---|---|
| F1 (95% CI over runs) | **0.66 (0.49–0.79)** | 0.65 (0.47–0.78) | 0.78 | 0.71 |
| False alarm rate | 19.7% | 17.4% | 44% | 100% |
| Recall / precision | 0.57 / 0.78 | 0.55 / 0.79 | 0.88 / 0.70 | 1.00 / 0.55 |
| Faults detected | 15/17 | 15/17 | 17/17 | 17/17 |
| Median detection delay | 61 s | 18 s | 1 s | 0 s |
| ROC AUC | 0.80 | 0.80 | 0.80 | – |

By fault family: rotor imbalance F1 0.80, hot water 0.92, valve (outlet) 0.53, leak 0.50,
cavitation 0.52. Per-run F1: median 0.73, IQR 0.18–0.87.

## Limitations
- **Long healthy operation:** on 2.5 h of anomaly-free data the model is in alert 93% of the
  time after calibration (fluid temperature drift). Not fit for continuous use yet.
- Misses faults that stay inside the normal band (one leak, one cavitation run) and detects
  valve faults late (only when motor temperature reacts).
- Assumes the first 400 s of a run are healthy (fails for `other/2`).
- Tied with the simpler 6-sigma rule on F1; chosen for explanations and correlation-break detection.
- Testbed data only; costs in the business case are assumptions.

## Ethical considerations
- No personal data. Main harms: alarm fatigue (people ignore a real fault after many false
  alarms) and false reassurance (a quiet screen during a leak). Mitigations: false-alarm limit
  as a design constraint, data-quality flags shown on the dashboard, explicit "advisory only"
  framing, shadow-mode pilot before any dispatching, recalibration after maintenance.
