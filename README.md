# Real-Time Anomaly Detection for Industrial IoT

M516 Business Project in Big Data & AI · Gisma University of Applied Sciences

A monitoring application that watches the sensor stream of a water-pump
circulation system and raises an alert when it starts behaving abnormally,
so maintenance can act before a fault turns into downtime.

- **Report:** _link to PDF_ (draft: [`docs/report/REPORT_DRAFT.md`](docs/report/REPORT_DRAFT.md))
- **Video demo:** _link to video_
- **Dataset:** Skoltech Anomaly Benchmark (SKAB) v0.9: https://github.com/waico/SKAB (GPL-3.0)
- **Verdict:** pilot in shadow mode; not yet ready to dispatch technicians ([executive summary](docs/EXECUTIVE_SUMMARY.md))

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip                  # macOS ships pip 21, too old for some wheels
pip install -r requirements.txt                      # pinned; Python 3.9–3.12
python scripts/download_data.py                      # ~30 MB from GitHub
python run_pipeline.py                           # validate → EDA → tune (DEV) → evaluate (TEST) → Week 7 checks
pytest -q                                            # 22 tests
streamlit run app/dashboard.py                       # live demo
mlflow ui                                            # experiment tracking, http://127.0.0.1:5000
```

## Project documents

| Week | Document |
|---|---|
| 1 · Initiation | [`docs/01_project_initiation.md`](docs/01_project_initiation.md): problem statement, feasibility, stakeholders, MoSCoW, MVP, risk register |
| 3 · Design | [`docs/02_solution_design.md`](docs/02_solution_design.md): architecture, data audit, model plan, tool stack |
| 5 · Implementation | [`docs/03_implementation.md`](docs/03_implementation.md): layout, pipeline, leakage, validation, MLOps |
| 7 · Evaluation | [`docs/04_evaluation.md`](docs/04_evaluation.md): verdict, baselines, error analysis, business case, robustness, drift |
| 9 · Documentation | [`docs/05_documentation.md`](docs/05_documentation.md) · [`MODEL_CARD.md`](MODEL_CARD.md) · [`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md) · [`data/ASSUMPTIONS.md`](data/ASSUMPTIONS.md) · [`RETRAIN.md`](RETRAIN.md) · [`docs/HANDOVER.md`](docs/HANDOVER.md) · [`CHANGELOG.md`](CHANGELOG.md) · [`docs/EXECUTIVE_SUMMARY.md`](docs/EXECUTIVE_SUMMARY.md) |
| 11 · Hand-in | [`docs/report/REPORT_DRAFT.md`](docs/report/REPORT_DRAFT.md) · [`docs/VIDEO_SCRIPT.md`](docs/VIDEO_SCRIPT.md) · [`docs/PROGRESS_PRESENTATIONS.md`](docs/PROGRESS_PRESENTATIONS.md) |

![Dashboard during a live alert](reports/figures/dashboard_live_alert.png)

## Problem statement

| | |
|---|---|
| **Context** | A pump-driven water circulation loop runs continuously, monitored by 8 sensors (vibration, motor current and voltage, pressure, temperatures, flow) at 1 Hz. |
| **Problem** | Faults such as valve closures, leaks, rotor imbalance and cavitation are noticed late, so maintenance cannot step in before damage or downtime. |
| **Objective** | Flag abnormal behaviour in real time from the sensor stream, without needing labelled fault data to train, and show *which* sensors are behaving abnormally. |
| **Success metric** | The best F1 on held-out runs **with a false alarm rate of at most 20%** (agreed before tuning: a maintenance team stops trusting a system that alarms more often than that). |

## Dataset

SKAB was recorded on a physical industrial IoT testbed at Skoltech. It has 35 CSV
files and 46,806 one-second readings across 8 sensors, with no missing values. Each fault run
contains one labelled anomaly (`anomaly` = 0/1). No hardware is needed: the
recorded data is replayed as a live stream.

| Folder | Runs | Fault | Used for |
|---|---|---|---|
| `anomaly-free` | 1 | Normal operation only | EDA |
| `valve1` | 16 | Valve closed at the pump inlet | **DEV**: tuning settings |
| `valve2` | 4 | Valve closed at the pump outlet | **TEST**: final results |
| `other` | 14 | Leaks, rotor imbalance (5 shapes), water level changes, cavitation, hot water | **TEST**: final results |

The TEST runs were never used for tuning, and most of them contain fault
types the DEV runs do not, so the test results measure how well each detector
handles new kinds of fault.

## System architecture

```mermaid
flowchart LR
    A[(SKAB CSV<br/>recordings)] --> B[SensorReplay<br/>one reading per second,<br/>labels removed]
    B --> C{StreamingMonitor}
    C -->|first 400 s| D[Calibration<br/>learn normal behaviour]
    D -->|fit| E[Detector<br/>PCA T²+Q · sigma rule ·<br/>Isolation Forest]
    C -->|after 400 s| E
    E -->|score per reading| F[Alert logic<br/>threshold + 5-of-10 s smoothing<br/>alert episodes]
    E -->|per-sensor contributions| G[Explanation]
    F --> H[Streamlit dashboard<br/>status · charts · alert log]
    G --> H
    A -. labels, evaluation only .-> I[Evaluation<br/>precision · recall · F1 ·<br/>false alarm rate · delay · ROC]
    E --> I
```

| Component | Code | Role |
|---|---|---|
| Configuration | `config.yaml`, `src/iiot_ad/config.py` | All paths, sensors, split, thresholds, business assumptions |
| Data layer | `src/iiot_ad/data.py`, `validate.py` | Loads runs; validates schema, gaps, labels, ranges; writes the processed table |
| Sensor feed | `src/iiot_ad/stream.py` · `SensorReplay` | Replays a recording one reading at a time (stand-in for a live feed such as MQTT) |
| Monitor | `src/iiot_ad/stream.py` · `StreamingMonitor` | Calibrates, scores each reading, smooths alerts, tracks alert episodes |
| Detectors | `src/iiot_ad/models.py` | Same `fit` / `score` / `predict` / `explain` interface for every model |
| Evaluation | `src/iiot_ad/evaluate.py`, `metrics.py` | Per-run evaluation, pooled and event-level metrics, ROC/AUC |
| Monitoring | `src/iiot_ad/drift.py` | PSI drift checks and recalibration rule |
| Tracking | `src/iiot_ad/tracking.py` | MLflow runs tagged with git commit and data version |
| Pipeline | `src/iiot_ad/pipeline.py` | One command for all stages |
| Dashboard | `app/dashboard.py` | Streamlit front end |

**Data principles.**
- **Causal processing.** The output at second *t* uses only readings up to *t*. A unit test checks that the streaming monitor gives *exactly* the same alerts as the batch evaluation.
- **No labels in the detection path.** Labels are only used for evaluation.
- **Calibration per run.** Each recording gets its own calibration (see below).
- **Fail loudly.** Invalid data stops the pipeline; a live reading with a missing column is not scored, a missing value is filled with the last valid value and flagged.

## Method

**Calibration per run.** The "normal" level of the sensors shifts between
recordings made on different days (mean motor temperature ranges from about
67 °C to 94 °C between runs, see `eda_baseline_drift_between_runs.png`). Each
run therefore starts with a 400-second calibration window of normal operation.
The detector learns from that window and then monitors the rest of the run.
This is the same protocol as the official SKAB leaderboard.

**Detectors**

| Detector | Idea |
|---|---|
| Always alarm | Reference only: flags everything, to show how far F1 is inflated by the ~55% anomaly share in the test windows |
| 3-sigma rule | Alert if any sensor is >3 standard deviations from its calibration mean (the naive hand-set rule) |
| 6-sigma rule | The same rule with its threshold tuned on DEV to meet the false alarm limit |
| Isolation Forest | Tree ensemble that isolates unusual points (Liu, Ting and Zhou, 2008) |
| **PCA T²+Q** | Classical process-monitoring model. Hotelling's T² flags unusual values within the normal correlation structure, and the Q statistic flags readings that break that structure. It also gives per-sensor explanations. |

**Operating points.** Every threshold is a calibration limit (a quantile of
calibration scores, no labels) times a scale factor. The scale factor was
chosen on the DEV runs as the best F1 with at most 20% false alarms
(`scripts/tune_operating_points.py` → `reports/results/tuning_dev_operating_points.csv`).
An alert needs 5 of the last 10 seconds above the threshold, which suppresses one-second spikes.

## Results

Held-out **TEST** runs (17 runs, valve2 + other):

| Detector | Precision | Recall | F1 (95% CI over runs) | False alarm rate | Faults detected | Median delay | ROC AUC |
|---|---|---|---|---|---|---|---|
| Always alarm (reference) | 0.55 | 1.00 | 0.71 | 100% | 17/17 | 0 s | – |
| 3-sigma rule (naive) | 0.70 | 0.88 | 0.78 (0.72–0.83) | 44% ❌ | 17/17 | 1 s | 0.80 |
| 6-sigma rule | 0.79 | 0.55 | 0.65 (0.47–0.78) | 17% ✅ | 15/17 | 18 s | 0.80 |
| Isolation Forest | 0.74 | 0.77 | 0.75 (0.68–0.82) | 32% ❌ | 17/17 | 5 s | 0.77 |
| **PCA T²+Q** | 0.78 | 0.57 | **0.66 (0.49–0.79)** | 19.7% ✅ | 15/17 | 61 s | 0.80 |

Full tables: `reports/results/results_by_split.csv` (DEV and TEST), `results_by_group.csv`, `results_per_file.csv`.

![Detector comparison](reports/figures/results_summary.png)
![ROC curves](reports/figures/results_roc_test.png)

**Interpretation**
- **F1 alone is misleading on SKAB.** About 55% of every test window is fault, so "always alarm" already scores F1 0.71. The naive 3-sigma rule tops the F1 ranking (0.78) only by alarming on 44% of normal seconds. The SKAB leaderboard shows the same pattern: its best methods have false alarm rates of 13–40%.
- **Within the 20% false alarm limit, PCA T²+Q is best (F1 0.66)**, just ahead of the tuned 6-sigma rule (0.65), but the difference is inside the noise: the bootstrap intervals overlap almost completely and the ROC curves rank faults almost identically (AUC 0.80). PCA T²+Q is the recommended model because it also explains *which* sensors are abnormal, and because its Q statistic catches faults that break relationships between sensors, which no single-sensor rule can see (covered by a unit test).
- **Isolation Forest's threshold does not transfer.** Its scores sit in a narrow band, so on DEV moving the threshold scale from 1.00 to 0.90 raised false alarms from 4% to 49%. The value tuned on DEV gave 32% false alarms on TEST.
- **Detectors mostly catch the consequences of a fault, not its onset.** For valve closures they react when motor temperature starts to fall, a minute or more after the labelled start (see `detection_valve2_0.png`). This explains the long median delays and the low recall.

### Solution evaluation (Week 7, `scripts/evaluate_solution.py`)

| Check | Finding |
|---|---|
| Error analysis | PCA T²+Q alarms on 6% of normal seconds *before* a fault but 32% *after* it (plant not back to calibration state). Misses are mostly late detection; `other/3` (leak) and `other/13` (cavitation) are missed. |
| Robustness | 5% missing values: 99.2% of alerts unchanged · renamed column: scoring stops · 400 °C reading: flagged and alerted |
| Latency | 0.6 ms per reading (p95) vs a 1 s budget |
| **Long healthy run** | **On the 2.5 h anomaly-free recording every detector is in alert > 90% of the time**: the fluid temperature keeps rising, and 400 s of calibration does not represent hours of normal operation. Recalibrating every 5 minutes only lowers this to 58%. |
| Business case | Detected faults ≈ €19k/month; break-even ≈ 0.21 false call-outs per pump-day vs ≈ 67 measured (illustrative costs in `config.yaml`) |

**Verdict:** the detector meets the technical target on unseen fault types, but is not ready
for continuous operation: pilot in shadow mode after lengthening the calibration.
Details in [`docs/04_evaluation.md`](docs/04_evaluation.md).

## Challenges and solutions

| Challenge | Solution |
|---|---|
| Sensor levels drift between runs and within a run | Calibrate each run on its own first 400 s. Drift-robust features (short-term minus long-term mean) were also tried but did not generalise to TEST (25% false alarms) and were dropped. |
| `other/2`: the fault starts at second 104, inside the calibration window | Excluded from headline metrics and reported separately. The dashboard warns about it. |
| High anomaly share inflates F1 | Always-alarm reference, false alarm rate as a hard constraint, ROC/AUC for threshold-free comparison |
| Risk of tuning on the test data | DEV/TEST split by fault type. All settings chosen on DEV only. |
| One-second score spikes create alarm noise | 5-of-10 s alert smoothing |
| Proving the evaluation does not use future data | Streaming monitor and batch evaluation give identical alerts (unit test) |
| Live data can be incomplete or change format | Validation stage + gap filling, schema stop and range flags in the monitor |
| `int \| None` annotations crashed on Python 3.9 | `from __future__ import annotations`; CI tests Python 3.9 and 3.11 |

## The dashboard

`streamlit run app/dashboard.py` (styling: `app/assets/glass.css`, `.streamlit/config.toml`)

A dark dashboard with a navigation sidebar and four pages. The recording, detector and
replay controls sit in the header; replay speed, the sensors to chart and the true-fault
shading are in the sidebar. The replay keeps running whichever page is open.

| Page | What it shows |
|---|---|
| **Live monitor** | KPI cards (time in run, score ÷ threshold, alert episodes, seconds in alert, data-quality flags); sensor deviation from calibration (σ, 15 s average) with the anomaly score underneath and hover tooltips; a donut of time spent calibrating / normal / in alert; the alert-episode table with peak-score and status pills; which sensors drive the current score; the run evaluation when the recording ends |
| **Plant view** | Live schematic of the pump loop with every sensor at its physical position, coloured by its share of the anomaly score, plus live readings in σ from calibration |
| **Detector comparison** | Held-out TEST results from `reports/results/`: F1 against false alarms with bootstrap intervals and the 20% limit, F1 by fault family, all detectors in one table |
| **Recordings** | Every SKAB recording with its simulated fault, DEV/TEST role, length and fault start |

Processing takes under 1 ms per reading against a 1-second budget, so the monitor easily keeps up in real time.

## Repository structure

```
├── config.yaml                   all paths and parameters (nothing hard-coded)
├── run_pipeline.py               python run_pipeline.py: all stages, no install needed
├── pyproject.toml                package definition (optional `pip install -e .`)
├── requirements.txt              pinned dependencies · requirements-ci.txt for CI
├── .github/workflows/ci.yml      tests on every push
├── app/dashboard.py              Streamlit application
├── data/
│   ├── raw/                      SKAB CSVs (downloaded, read-only, not committed)
│   ├── interim/                  validation report (generated)
│   ├── processed/                validated long table (generated)
│   └── ASSUMPTIONS.md            data assumptions and gaps
├── src/iiot_ad/
│   ├── config.py                 loads config.yaml
│   ├── data.py                   loading runs
│   ├── validate.py               data validation, processed table
│   ├── stream.py                 SensorReplay + StreamingMonitor
│   ├── models.py                 detectors
│   ├── metrics.py                point-wise and event metrics
│   ├── evaluate.py               per-run evaluation, aggregation, ROC
│   ├── drift.py                  PSI drift monitoring
│   ├── tracking.py               MLflow logging
│   └── pipeline.py               stage runner (used by run_pipeline.py)
├── scripts/
│   ├── download_data.py          fetches SKAB
│   ├── run_eda.py                EDA figures and tables
│   ├── tune_operating_points.py  threshold selection on DEV
│   ├── run_experiments.py        final evaluation, figures, MLflow, release record
│   └── evaluate_solution.py      Week 7 checks: gap, errors, business, robustness, latency, drift
├── notebooks/                    exploration only
├── models/released_model.json    released configuration + MLflow run + data version
├── reports/figures/, results/    generated plots and tables
├── tests/                        22 unit tests (synthetic data, no download needed)
├── docs/                         weekly documents, data dictionary, handover, report draft
├── MODEL_CARD.md · RETRAIN.md · CHANGELOG.md
└── README.md
```

## How to run

```bash
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts/download_data.py                      # ~30 MB
python run_pipeline.py                           # all stages, ~1 min
#   or one stage at a time: --stages validate | eda | tune | evaluate | solution
pytest -q
streamlit run app/dashboard.py
mlflow ui                                            # experiment "skab-anomaly-detection"
```

All results are deterministic (`random_state: 42` in `config.yaml`). Expected TEST result
for the released model (PCA T²+Q): F1 0.656, false alarm rate 0.197, AUC 0.798
(`models/released_model.json`). Retraining and release steps: [`RETRAIN.md`](RETRAIN.md).

## Limitations and future work

- Tested on recorded data from one testbed. A live deployment would replace `SensorReplay` with a live feed (e.g. an MQTT subscriber) and nothing downstream would change.
- Detection is late for valve faults. Change-point methods (e.g. CUSUM) or sequence models (the leaderboard's Conv-AE) could catch the onset earlier.
- **The 400-second calibration does not hold for long operation** (> 90% alarm share on the 2.5 h healthy run). Next step: calibrate on hours of normal data covering warm-up, or model slow thermal sensors with a trend term.
- The 400-second calibration also assumes each run starts healthy (fails for `other/2`).
- Labels mark the whole fault period, so seconds where the system had visibly recovered still count as misses. Event-based scoring (e.g. the NAB score) would complement point-wise F1.

## References

Katser, I.D. and Kozitsin, V.O. (2020) *Skoltech Anomaly Benchmark (SKAB)*. Kaggle. doi:10.34740/KAGGLE/DSV/1693952.

Liu, F.T., Ting, K.M. and Zhou, Z.-H. (2008) 'Isolation Forest', *2008 Eighth IEEE International Conference on Data Mining*. Pisa, 15–19 December. IEEE, pp. 413–422.

MacGregor, J.F. and Kourti, T. (1995) 'Statistical process control of multivariate processes', *Control Engineering Practice*, 3(3), pp. 403–414.

Mitchell, M. *et al.* (2019) 'Model cards for model reporting', *Proceedings of the Conference on Fairness, Accountability, and Transparency (FAT\* '19)*. ACM, pp. 220–229.
