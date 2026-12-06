# IIoT Anomaly Monitor — Real-Time Fault Detection for an Industrial Pump

A streaming anomaly-detection system for an industrial IoT water-pump testbed. It learns
what normal looks like from the first minutes of sensor data, then scores every new
reading in real time, raises an alert when the pump starts behaving abnormally, and shows
**which sensors** are responsible, so maintenance can act before a fault becomes downtime.

| | |
|---|---|
| **FULL NAME**| NIVENTHAN DEVANAND (GH1045928) |
| **Dataset** | Skoltech Anomaly Benchmark (SKAB) v0.9 — <https://github.com/waico/SKAB> (GPL-3.0) |

![Live monitor during a fault: the alert fires at second 823 and the dashboard names motor temperature, fluid temperature and flow as the cause](reports/figures/dashboard_live_alert.png)

---

## Contents
1. [Quick start](#quick-start)
2. [Problem statement](#problem-statement)
3. [Dataset](#dataset)
4. [System architecture](#system-architecture)
5. [Method](#method)
6. [Results](#results)
7. [The dashboard](#the-dashboard)
8. [Challenges and solutions](#challenges-and-solutions)
9. [Limitations and future work](#limitations-and-future-work)
10. [Repository structure](#repository-structure)
11. [Project documents](#project-documents)
12. [Reproducibility](#reproducibility)
13. [References](#references)

---

## Quick start

Requires **Python 3.9–3.12** (newer versions such as 3.13+ lack prebuilt packages for the
pinned dependencies). On macOS, `/usr/bin/python3` (3.9) works.

```bash
git clone https://github.com/niventhan2003-max/Iiot-Anomaly-Monitor.git
cd Iiot-Anomaly-Monitor
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts/download_data.py      # SKAB, ~30 MB, into data/raw/
python run_pipeline.py               # validate → EDA → tune (DEV) → evaluate (TEST) → solution checks
pytest -q                            # 22 tests
streamlit run app/dashboard.py       # live dashboard at http://localhost:8501
mlflow ui                            # experiment tracking at http://127.0.0.1:5000
```

Run a single stage with `python run_pipeline.py --stages validate` (stages: `download`,
`validate`, `eda`, `tune`, `evaluate`, `solution`).

---

## Problem statement

| | |
|---|---|
| **Context** | A pump-driven water circulation loop runs continuously, monitored by 8 sensors at 1 Hz: two vibration sensors, motor current and voltage, pressure, motor temperature, fluid temperature and flow. |
| **Problem** | Faults such as valve closures, leaks, rotor imbalance and cavitation are noticed late, so maintenance cannot step in before damage or downtime. Labelled fault data for every fault type is rarely available. |
| **Objective** | Flag abnormal behaviour in real time from the sensor stream, **without labelled faults for training**, and show which sensors are behaving abnormally. |
| **Success metric** | Best F1 on held-out runs **with a false alarm rate of at most 20%**, fixed before tuning: a maintenance team stops trusting a system that alarms more often than that. |

---

## Dataset

SKAB was recorded on a physical IIoT testbed at Skoltech: 35 CSV files, 46,806 one-second
readings, 8 sensors, no missing values. Each fault run contains one labelled fault
(`anomaly` = 0/1). No hardware is needed: the recordings are replayed as a live feed.

| Folder | Runs | Fault | Role |
|---|---|---|---|
| `anomaly-free` | 1 | Normal operation only (2.6 h) | EDA, long-run test |
| `valve1` | 16 | Valve closed at the pump inlet | **DEV** — all tuning |
| `valve2` | 4 | Valve closed at the pump outlet | **TEST** |
| `other` | 14 | Leaks, rotor imbalance, water level, cavitation, hot water | **TEST** |

TEST runs were never used for tuning, and most contain fault types that DEV does not, so the
results measure how well each detector handles **new kinds of fault**. Field definitions:
[`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md) · assumptions and gaps:
[`data/ASSUMPTIONS.md`](data/ASSUMPTIONS.md).

---

## System architecture

```mermaid
flowchart LR
    A[(SKAB CSV<br/>recordings)] --> V[Validation<br/>schema · gaps · ranges]
    V --> B[SensorReplay<br/>one reading per second,<br/>labels removed]
    B --> C{StreamingMonitor}
    C -->|first 400 s| D[Calibration<br/>learn normal behaviour]
    D -->|fit| E[Detector<br/>PCA T²+Q · sigma rule ·<br/>Isolation Forest]
    C -->|after 400 s| E
    E -->|score per reading| F[Alert logic<br/>threshold + 5-of-10 s smoothing]
    E -->|per-sensor contributions| G[Explanation]
    F --> H[Streamlit dashboard]
    G --> H
    A -. labels, evaluation only .-> I[Evaluation<br/>F1 · false alarms · delay ·<br/>ROC · business case]
    E --> I
    I --> M[(MLflow runs)]
```

| Component | Code | Role |
|---|---|---|
| Configuration | `config.yaml`, `src/iiot_ad/config.py` | All paths, sensors, split, thresholds and business assumptions — nothing hard-coded |
| Data | `src/iiot_ad/data.py`, `validate.py` | Load runs; validate schema, gaps, labels, ranges; write the processed table |
| Sensor feed | `src/iiot_ad/stream.py` · `SensorReplay` | Replays a recording one reading at a time (stand-in for a live feed such as MQTT) |
| Monitor | `src/iiot_ad/stream.py` · `StreamingMonitor` | Calibrates, scores each reading, smooths alerts, tracks episodes, handles bad data |
| Detectors | `src/iiot_ad/models.py` | One `fit` / `score` / `predict` / `explain` interface for every model |
| Evaluation | `src/iiot_ad/evaluate.py`, `metrics.py` | Per-run and pooled metrics, event-level outcomes, ROC/AUC |
| Monitoring | `src/iiot_ad/drift.py` | PSI drift checks and recalibration rule |
| Tracking | `src/iiot_ad/tracking.py` | MLflow runs tagged with git commit and data version |
| Pipeline | `src/iiot_ad/pipeline.py`, `run_pipeline.py` | One command for all stages |
| Dashboard | `app/dashboard.py` | Streamlit front end |

**Data principles**
- **Causal processing.** The output at second *t* uses only readings up to *t*. A unit test proves the streaming monitor raises exactly the same alerts as the batch evaluation.
- **Labels only for evaluation.** The detector never sees them.
- **Calibration per run.** The sensors' "normal" level shifts between recordings, so each run is calibrated on its own first 400 s.
- **Fail loudly.** Invalid data stops the pipeline; a live reading with a missing column is not scored; a missing value is filled with the last valid value and flagged.

---

## Method

**Calibration per run.** Motor temperature in the calibration windows ranges from about
67 °C to 94 °C between runs, and every run's calibration window differs strongly from the
anomaly-free reference (PSI > 0.25 for 34/34 runs). Each run therefore starts with a
400-second calibration window — the same protocol as the official SKAB leaderboard.

**Detectors**

| Detector | Idea |
|---|---|
| Always alarm | Reference only: flags everything, showing how far F1 is inflated by the ≈ 55% fault share |
| 3-sigma rule | Alert if any sensor is > 3 standard deviations from its calibration mean — the hand-set rule |
| 6-sigma rule | The same rule with its threshold tuned on DEV |
| Isolation Forest | Tree ensemble that isolates unusual points (Liu, Ting and Zhou, 2008) |
| **PCA T²+Q** | Multivariate statistical process control (MacGregor and Kourti, 1995). Hotelling's T² flags unusual values within the normal correlation structure; the Q statistic flags readings that break it. Both give per-sensor explanations. |

**Operating points.** Each threshold is a calibration limit times a scale factor, chosen on
DEV as the best F1 with at most 20% false alarms (`scripts/tune_operating_points.py`). An
alert needs 5 of the last 10 seconds above the threshold, which suppresses one-second spikes.

---

## Results

Held-out **TEST** runs (17 runs; `other/2` excluded because its fault starts inside the
calibration window). 95% intervals are bootstrap percentiles over runs.

| Detector | Precision | Recall | F1 (95% CI) | False alarm rate | Faults detected | Median delay | ROC AUC |
|---|---|---|---|---|---|---|---|
| Always alarm (reference) | 0.55 | 1.00 | 0.71 | 100% ❌ | 17/17 | 0 s | – |
| 3-sigma rule (naive) | 0.70 | 0.88 | 0.78 (0.72–0.83) | 44% ❌ | 17/17 | 1 s | 0.80 |
| 6-sigma rule | 0.79 | 0.55 | 0.65 (0.47–0.78) | 17% ✅ | 15/17 | 18 s | 0.80 |
| Isolation Forest | 0.74 | 0.77 | 0.75 (0.68–0.82) | 32% ❌ | 17/17 | 5 s | 0.77 |
| **PCA T²+Q (released)** | 0.78 | 0.57 | **0.66 (0.49–0.79)** | 19.7% ✅ | 15/17 | 61 s | 0.80 |

![Detector comparison](reports/figures/results_summary.png)

**Interpretation**
- **F1 alone is misleading on SKAB.** About 55% of every test window is fault, so "always alarm" already scores 0.71, and the 3-sigma rule tops the F1 ranking only by alarming on 44% of normal seconds.
- **Within the 20% limit, PCA T²+Q and the tuned 6-sigma rule are statistically tied** (overlapping intervals, AUC 0.80 for both). PCA T²+Q is released because it explains each alert and its Q statistic catches faults that break sensor relationships without pushing any single sensor out of range (covered by a unit test).
- **Isolation Forest's threshold does not transfer**: moving its threshold scale from 1.00 to 0.90 raised DEV false alarms from 4% to 49%, and the DEV-tuned value gave 32% on TEST.
- **Errors are concentrated.** Rotor imbalance (F1 0.80) and hot water (0.92) are caught quickly; valve faults are seen late (they show up only when motor temperature reacts); one leak and one cavitation run are missed. False alarms occur mainly *after* a fault (32% of normal seconds) rather than before it (6%), while the plant is still disturbed.

### Solution evaluation (Week 7)

| Check | Finding |
|---|---|
| Robustness | 5% missing values: 99.2% of alerts unchanged · renamed column: scoring stops · 400 °C reading: flagged and alerted |
| Latency | 0.6 ms per reading (p95) against a 1 s budget |
| **Long healthy run** | On the 2.6 h anomaly-free recording every detector is in alert > 90% of the time: fluid temperature keeps rising, and 400 s of calibration does not represent hours of operation. Recalibrating every 5 minutes only lowers this to 58%. |
| Business case | Detected faults ≈ €19k/month, but break-even allows ≈ 0.21 false call-outs per pump per day vs ≈ 67 measured (illustrative costs in `config.yaml`) |

**Verdict:** the detector meets its technical target on unseen fault types but is not ready
for continuous operation — run a shadow-mode pilot after lengthening the calibration.
Full evaluation: [`docs/04_evaluation.md`](docs/04_evaluation.md).

---

## The dashboard

`streamlit run app/dashboard.py` · styling in `app/assets/glass.css` and `.streamlit/config.toml`

A dark dashboard with sidebar navigation and four pages. Recording, detector and replay
controls sit in the header; replay speed (1× real time to 200×), the sensors to chart and
the true-fault shading are in the sidebar. The replay keeps running whichever page is open.

| Page | What it shows |
|---|---|
| **Live monitor** | KPI cards (time in run, score ÷ threshold, alert episodes, seconds in alert, data-quality flags); sensor deviation from calibration (σ, 15 s average) with the anomaly score beneath and hover tooltips; a donut of time spent calibrating / normal / in alert; the alert-episode table; which sensors drive the current score; the run evaluation when the recording ends |
| **Plant view** | Live schematic of the pump loop with every sensor at its physical position, coloured by its share of the anomaly score, plus live readings in σ from calibration |
| **Detector comparison** | TEST results: F1 against false alarms with bootstrap intervals and the 20% limit, F1 by fault family, all detectors in one table |
| **Recordings** | Every SKAB recording with its simulated fault, DEV/TEST role, length and fault start |

**Plant view during the same fault**: motor temperature is the main driver (75% of the score).

![Plant view: pump-loop schematic with each sensor at its position, motor temperature highlighted as the main driver](reports/figures/dashboard_plant_view.png)

**Live monitor at the end of the run**: alert episodes, what drives the score, and the run evaluation against the true labels.

![Live monitor after the run: three alert episodes, evaluation tiles and score drivers](reports/figures/dashboard_run_complete.png)

**Detector comparison**: F1 against false alarms on the held-out runs, F1 by fault family, all detectors.

![Detector comparison page: scatter of F1 against false alarm rate with the 20% band, F1 by fault family and the detector table](reports/figures/dashboard_detector_comparison.png)

**Recordings**: every SKAB run with its fault, role and fault start.

![Recordings page listing every SKAB recording](reports/figures/dashboard_recordings.png)

---

## Challenges and solutions

| Challenge | Solution |
|---|---|
| Sensor levels drift between runs | Calibrate each run on its own first 400 s. Drift-robust rolling features were tried but gave 25% false alarms on new faults and were dropped. |
| `other/2`: fault starts at second 104, inside calibration | Detected automatically by the validation stage; excluded from headline metrics and flagged in the dashboard |
| High fault share inflates F1 | Always-alarm reference, false-alarm limit as a hard constraint, ROC/AUC and bootstrap intervals |
| Risk of tuning on test data | DEV/TEST split by fault type; all settings chosen on DEV only |
| One-second score spikes create alarm noise | 5-of-10 s alert smoothing |
| Proving no future data is used | Streaming monitor and batch evaluation give identical alerts (unit test) |
| Live data can be incomplete or change format | Validation stage, gap filling with flags, schema stop, out-of-range flags |
| Dashboard charts went blank during live replay | Chart data embedded in each chart spec; redraws limited to twice a second |
| Python 3.9 compatibility | `from __future__ import annotations`; CI tests Python 3.9 and 3.11 |

---

## Limitations and future work

- **Calibration is too short for continuous operation** (> 90% alarm share on the 2.6 h healthy run). Next: calibrate on hours of normal data covering warm-up, or model slow thermal sensors with a trend term.
- **Valve faults are detected late** (median 61 s). Change-point methods such as CUSUM could catch the onset earlier.
- **Point-wise labels** count post-fault recovery as false alarms; event-based scoring (e.g. the NAB score) would complement F1.
- **Testbed data only**, and cost figures are assumptions. A live deployment would replace `SensorReplay` with an MQTT subscriber (nothing downstream changes) and gather real evidence in a shadow-mode pilot.

---

## Repository structure

```
├── config.yaml                   all paths and parameters
├── run_pipeline.py               python run_pipeline.py — all stages, no install needed
├── requirements.txt              pinned dependencies · requirements-ci.txt for CI
├── pyproject.toml                package definition (optional `pip install -e .`)
├── .github/workflows/ci.yml      tests on every push (Python 3.9 and 3.11)
├── .streamlit/config.toml        dashboard theme
├── app/
│   ├── dashboard.py              Streamlit application (4 pages)
│   └── assets/glass.css          dashboard styling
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
│   └── pipeline.py               stage runner
├── scripts/
│   ├── download_data.py          fetches SKAB
│   ├── run_eda.py                EDA figures and tables
│   ├── tune_operating_points.py  threshold selection on DEV
│   ├── run_experiments.py        TEST evaluation, figures, MLflow, release record
│   └── evaluate_solution.py      gap, uncertainty, errors, business case, robustness, latency, drift
├── notebooks/                    exploration only
├── models/released_model.json    released configuration + MLflow run + data version
├── reports/figures/, results/    generated plots and tables
├── tests/                        22 unit tests (synthetic data, no download needed)
├── docs/                         weekly project documents, data dictionary, handover, report draft
├── MODEL_CARD.md · RETRAIN.md · CHANGELOG.md
└── README.md
```

---

## Project documents

| Week | Document |
|---|---|
| 1 · Initiation | [`docs/01_project_initiation.md`](docs/01_project_initiation.md) — problem statement, feasibility, stakeholders, MoSCoW, MVP, risk register |
| 3 · Design | [`docs/02_solution_design.md`](docs/02_solution_design.md) — architecture, data audit, model plan, tool stack |
| 5 · Implementation | [`docs/03_implementation.md`](docs/03_implementation.md) — layout, pipeline, leakage, validation, MLOps |
| 7 · Evaluation | [`docs/04_evaluation.md`](docs/04_evaluation.md) — verdict, baselines, errors, business case, robustness, drift |
| 9 · Documentation | [`docs/05_documentation.md`](docs/05_documentation.md) · [`MODEL_CARD.md`](MODEL_CARD.md) · [`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md) · [`RETRAIN.md`](RETRAIN.md) · [`docs/HANDOVER.md`](docs/HANDOVER.md) · [`CHANGELOG.md`](CHANGELOG.md) · [`docs/EXECUTIVE_SUMMARY.md`](docs/EXECUTIVE_SUMMARY.md) |
| 11 · Hand-in | [`docs/report/REPORT_DRAFT.md`](docs/report/REPORT_DRAFT.md) · [`docs/VIDEO_SCRIPT.md`](docs/VIDEO_SCRIPT.md) · [`docs/PROGRESS_PRESENTATIONS.md`](docs/PROGRESS_PRESENTATIONS.md) |

---

## Reproducibility

- **Deterministic:** `random_state: 42` in `config.yaml`; every other step is deterministic.
- **Expected result** for the released model (PCA T²+Q) on TEST: F1 0.656, false alarm rate 0.197, AUC 0.798 ([`models/released_model.json`](models/released_model.json)).
- **Traceable:** every MLflow run is tagged with the git commit and a hash of the raw data (`data_version a5e25031864b`).
- **Tested:** 22 unit tests run on every push via GitHub Actions (Python 3.9 and 3.11).
- **Version:** this README describes release `v1.1.0` (`git checkout v1.1.0`). Retraining and release steps: [`RETRAIN.md`](RETRAIN.md).

---

## Use of AI tools

_State here, in line with the module's policy, which tools were used and for what
(e.g. code assistance, debugging, drafting documentation)._

---

## References

Katser, I.D. and Kozitsin, V.O. (2020) *Skoltech Anomaly Benchmark (SKAB)*. Kaggle. doi:10.34740/KAGGLE/DSV/1693952.

Liu, F.T., Ting, K.M. and Zhou, Z.-H. (2008) 'Isolation Forest', *2008 Eighth IEEE International Conference on Data Mining*. Pisa, 15–19 December. IEEE, pp. 413–422.

MacGregor, J.F. and Kourti, T. (1995) 'Statistical process control of multivariate processes', *Control Engineering Practice*, 3(3), pp. 403–414.

Mitchell, M. *et al.* (2019) 'Model cards for model reporting', *Proceedings of the Conference on Fairness, Accountability, and Transparency (FAT\* '19)*. ACM, pp. 220–229.
