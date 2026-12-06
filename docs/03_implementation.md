# Week 5 · Solution Implementation

How the Week 3 design was built. Sections follow the four Week 5 activities.

## 1. Repository layout

```
iiot-anomaly-detection/
├── config.yaml              all paths, sensors, split, business assumptions, detector parameters
├── run_pipeline.py          one command for all stages, no install needed
├── pyproject.toml           optional: pip install -e . (pip >= 21.3)
├── requirements.txt         pinned versions (requirements-ci.txt: minimal set for CI)
├── .env.example             template for secrets (real .env is git-ignored)
├── .github/workflows/ci.yml tests on every push (Python 3.9 and 3.11)
├── data/
│   ├── raw/                 SKAB CSVs, read-only, downloaded (git-ignored)
│   ├── interim/             validation_report.csv (regenerated)
│   └── processed/           skab_runs.csv.gz, one validated long table (regenerated)
├── src/iiot_ad/             production code (importable modules)
│   ├── config.py            loads config.yaml
│   ├── data.py              ingestion: reading runs
│   ├── validate.py          validation + processed table
│   ├── stream.py            SensorReplay (feed) + StreamingMonitor (serving)
│   ├── models.py            detectors (modelling)
│   ├── metrics.py           point-wise and event-level metrics
│   ├── evaluate.py          per-run evaluation, aggregation, ROC
│   ├── drift.py             PSI drift checks
│   ├── tracking.py          MLflow logging with git / data-version tags
│   └── pipeline.py          one command for all stages
├── scripts/                 command-line stages (download, EDA, tuning, evaluation)
├── notebooks/               exploration only (01_vk_explore_skab.ipynb)
├── models/                  released_model.json (release record); fitted objects are not stored
├── app/dashboard.py         Streamlit operator dashboard
├── tests/                   unit tests mirroring src/ (synthetic data)
├── reports/                 generated figures and result tables
└── docs/                    weekly project documents, model card, data dictionary, runbooks, report
```

**Week 3 component → module**

| Component | Module / entry point |
|---|---|
| Ingestion | `scripts/download_data.py`, `src/iiot_ad/data.py` |
| Storage | `data/raw` → `data/interim` → `data/processed` (`validate.py`) |
| Processing | `src/iiot_ad/validate.py`, calibration window in `data.py` / `stream.py` |
| Modelling | `src/iiot_ad/models.py`, tuning in `scripts/tune_operating_points.py` |
| Serving / output | `src/iiot_ad/stream.py` + `app/dashboard.py`; evaluation outputs in `reports/` and MLflow |

**Notebook → module promotion:** the cell that computed each run's first anomaly row in
early exploration became `validate_all()` (column `first_anomaly_row`,
`fault_in_calibration`), which now finds the contaminated run `other/2` automatically.

**Nothing hard-coded:** sensors, folders, split, calibration length, false alarm limit,
detector parameters, validation ranges, business assumptions and the MLflow experiment name
are all read from `config.yaml` (`IIOT_AD_CONFIG` can point to another file).

## 2. Data pipeline & leakage check

| Step | Code | Writes | Stops the pipeline if… |
|---|---|---|---|
| Fetch | `scripts/download_data.py` | `data/raw/<group>/<n>.csv` | download fails |
| Validate | `validate.validate_all()` | `data/interim/validation_report.csv` | a column is missing, a type is not numeric, values are missing, labels ∉ {0,1}, a sensor is outside its physical range, timestamps are unordered/duplicated, sampling is not ~1 Hz, a run is too short |
| Clean & store | `validate.build_processed_table()` | `data/processed/skab_runs.csv.gz` (run, group, split, t, phase, contaminated + raw columns) | – |
| Log | `tracking.py` | MLflow run tags: `data_version` (hash of raw files), `git_commit` | – |

**Missing-value rule** (encoded in `StreamingMonitor._clean`, not done by hand): SKAB has no
gaps, but a live feed will. A missing sensor value is *not recorded*, not zero: it is
replaced with that sensor's last valid value and the reading is flagged `imputed`; a
reading with a missing **column** (schema change) raises `DataValidationError` and no
prediction is made.

**Leakage-safe features:** each detector uses only (a) the current reading and (b)
statistics fitted on the run's own first 400 s. Rolling windows are causal (end at *t*).
The unit test `test_streaming_monitor_matches_batch_evaluation` proves the live monitor fed
one reading at a time raises exactly the same alerts as the batch evaluation, so the
evaluation cannot be using future data.

**Time-aware split:** inside every run, train = seconds 0–399, test = seconds 400+
(chronological, never shuffled). Across runs: DEV (`valve1`) for every decision, TEST
(`valve2` + `other`) used once.

## 3. Validation & iteration plan

*Why not walk-forward over seasons?* Each SKAB run is a separate experiment with its own
fault, so the natural walk-forward unit is the run: the detector is re-fitted on the past
(first 400 s) and scored on the future (rest of the run), 35 times. Over runs, a split by
**fault type** is stricter than a split by date: TEST mostly contains faults that never
appear in DEV, which measures generalisation to new failure modes.

**Held-back test period:** the 17 TEST runs were not used until the final evaluation.

**Iterations** (one change at a time, same DEV runs and metric; every run logged)

| # | Change | DEV result | Kept? |
|---|---|---|---|
| 0 | Always alarm (reference) | F1 0.70 at 100% false alarms | reference |
| 1 | 3-sigma rule on raw sensors (baseline) | F1 0.74, false alarms 46% ❌ | baseline |
| 2 | Isolation Forest on standardised sensors | F1 0.66 at 18% after tuning | yes |
| 3 | Drift-robust features (short minus long rolling mean) | OK on DEV, 25% false alarms on TEST in a later check | **no** – did not generalise |
| 4 | PCA T²+Q (85% variance) | F1 0.59 at 17% | yes – recommended |
| 5 | Alert smoothing 5-of-10 s | suppresses one-second spikes for all detectors | yes |
| 6 | Operating point (threshold scale) per detector | grid on DEV, best F1 with ≤ 20% false alarms | yes |

**Hyperparameter tuning:** one parameter per detector (the threshold scale), grid search on
DEV only (`scripts/tune_operating_points.py` → `tuning_dev_operating_points.csv`).
Chosen: 6σ for the sigma rule, 0.95 × calibration limit for Isolation Forest, 3 × the
99.5% calibration limit for PCA T²+Q. Budget: a single grid of ≤ 9 values each.

## 4. Reproducibility checklist

| Item | How |
|---|---|
| `.gitignore` | data folders, `mlruns/`, `models/*` (except `released_model.json`), venvs, `.env` |
| Secrets | none needed for the replay; `.env.example` lists the variables a live MQTT feed or remote MLflow would need |
| Data versioning | raw data is immutable and re-downloadable from a fixed URL; every MLflow run is tagged with `data_version` (SHA-256 over all raw files, currently `a5e25031864b`) |
| Experiment tracking | `src/iiot_ad/tracking.py`: per run – params (detector, hyperparameters, split), metrics (DEV & TEST precision, recall, F1, false alarm rate, AUC, delay), artefacts (tables, figures), tags (git commit, data version, author, stage). `mlflow ui` → experiment `skab-anomaly-detection` |
| Pinned environment | `requirements.txt` with exact versions, tested on Python 3.9 and 3.10 |
| Seed | `project.random_state: 42` in `config.yaml` (Isolation Forest) – all other steps are deterministic |
| Tests | 22 pytest tests (`tests/`): metrics, detectors, smoothing, streaming = batch, validation rules, robustness, drift, episodes |
| CI | `.github/workflows/ci.yml`: tests on Python 3.9 and 3.11, then download + validation smoke test |
| Fresh-clone check | re-running the refactored pipeline reproduced every results file byte for byte (`results_by_split.csv`, `results_per_file.csv`, `results_by_group.csv`, `tuning_dev_operating_points.csv`) |
