# Week 3 · Solution Design

Turns the Week 1 problem statement into an architecture, a data plan, a model plan and a
tool stack, before any production code. Sections follow the four Week 3 activities.

## 1. Architecture sketch

| Design question | Decision |
|---|---|
| **Target variable** | `anomaly` (0/1) per second: is the system in a fault state at second *t*? Used **only for evaluation**; the detector never sees it. |
| **Granularity & timing** | One prediction per sensor reading (1 Hz), made as soon as the reading arrives, using only readings up to *t* (causal). |
| **Evaluation data** | DEV = `valve1` (16 runs) for every tuning decision; TEST = `valve2` + `other` (17 runs, mostly unseen fault types), touched once at the end. Within a run, the first 400 s are calibration (train), the rest is evaluation (test). |
| **Baselines** | Naive: *always alarm*; rule-based: *3-sigma rule* (what a plant engineer would set by hand). Existing external benchmark: the SKAB leaderboard (same 400 s protocol). |
| **Constraints → requirements** | No labelled faults for training → unsupervised; real time → < 1 s per reading; operator trust → false alarm rate ≤ 20% and explanations; reproducibility → one command, fixed seed. |

**Data flow diagram** (left to right; arrows labelled with what moves and how often)

```mermaid
flowchart LR
    SRC[(SKAB GitHub repo<br/>external source)] -- "35 CSV files, once" --> ING[Ingest<br/>download_data.py]
    ING -- "raw CSV, unchanged" --> RAW[(data/raw)]
    RAW -- "all files, each run" --> VAL[Validate & process<br/>validate.py]
    VAL -- "report" --> INT[(data/interim)]
    VAL -- "one long table" --> PROC[(data/processed)]
    RAW -- "one reading / s" --> REP[SensorReplay]
    REP -- "reading, labels removed" --> MON[StreamingMonitor<br/>calibrate 400 s · score · smooth]
    MON -- "score + alert / s" --> DASH[Dashboard<br/>operator]
    MON -- "per-sensor contribution" --> DASH
    RAW -- "labels, evaluation only" --> EVAL[Evaluate<br/>metrics, business case]
    EVAL -- "params, metrics, artefacts / run" --> MLF[(MLflow mlruns/)]
    EVAL -- "tables, figures" --> REP2[(reports/)]
```

**Five components**

| Component | Design | Tool | Build / buy / OSS |
|---|---|---|---|
| Ingestion | Download SKAB once (git clone, zip fallback); in a plant: MQTT subscriber | `urllib`, `git` | Build (thin) |
| Storage | Raw CSV read-only; processed table regenerated; small, so files are enough | CSV / CSV.gz | Open-source formats |
| Processing / features | Schema & range validation, per-run calibration window, standardisation | pandas, scikit-learn | Build + OSS |
| Modelling | Per-run fitted detectors with one `fit/score/predict/explain` contract | scikit-learn, NumPy | OSS |
| Serving / output | Streaming monitor + Streamlit dashboard; reports and MLflow for evaluation | Streamlit, Altair, MLflow | OSS |

## 2. Data source audit

**Source inventory**

| Source | Type | Fields provided | Update frequency | Access method | Licence / ToS |
|---|---|---|---|---|---|
| SKAB v0.9 – <https://github.com/waico/SKAB> | Open dataset | `datetime`, 8 sensors, `anomaly`, `changepoint` | Static (released 2020) | `git clone` / zip download | GPL-3.0; cite Katser & Kozitsin (2020) |
| SKAB documentation & leaderboard (same repo) | Open documentation | Fault descriptions, benchmark scores | Static | Web | GPL-3.0 |

Not used: live plant data (no access), maintenance logs / work orders (would be needed to
learn real call-out costs; see Week 7 assumptions).

**Quality check (four dimensions)**

| Dimension | Rating | Finding (from `scripts/run_eda.py`, `validate.py`) |
|---|---|---|
| Completeness | 🟢 | No missing values in any file; all 8 sensors in every run; 35/35 files pass validation. |
| Consistency | 🟠 | Same schema everywhere, but the **"normal" level of sensors shifts between runs** (motor temperature ≈ 67–94 °C) and drifts within long runs. → design response: calibrate each run on its own first 400 s. The anomaly-free file has 556 two-second gaps (logging jitter); tolerated by the 1 Hz check. |
| Timeliness | 🟢 | Every sensor value is available at the second it is measured; no feature depends on the future. |
| Accuracy | 🟠 | Labels mark the whole fault period, including seconds where the system has visibly recovered; one run (`other/2`) has its fault start inside the calibration window. → excluded from headline numbers, reported separately. |

**Legal & ethical check:** ToS / licence → GPL-3.0, attribution in README and report;
robots.txt → not applicable (no scraping); GDPR → no personal data (machine sensors only);
database rights → dataset published openly by its authors for benchmarking.

**Feature timing (leakage check)**

| Candidate input | Available before the prediction? | Used? |
|---|---|---|
| Current sensor readings | ✅ measured at *t* | Yes |
| Rolling statistics of past readings | ✅ if causal (window ends at *t*) | Tried in Week 5, dropped (did not generalise) |
| Calibration mean / std / PCA of first 400 s | ✅ fitted before monitoring starts | Yes |
| `anomaly`, `changepoint` labels | ❌ known only afterwards | Evaluation only |
| Whole-run normalisation (mean of full file) | ❌ uses future readings | **No** – a common leakage pattern in time-series notebooks |
| Fault type of the run | ❌ not known in operation | No (only for error analysis) |

## 3. Model plan

| Item | Decision |
|---|---|
| **Problem type** | Unsupervised anomaly detection on a multivariate time series (binary per-second output), not supervised classification: faults in a real plant are rare and of unknown type. |
| **Naive baseline** | *Always alarm*: shows how much F1 is inflated by the ~55% anomaly share. |
| **Simple statistical baseline** | *3-sigma rule*: alert if any sensor is > 3 σ from its calibration mean. Same rule with a DEV-tuned threshold (*6-sigma*). |
| **Challengers** | *Isolation Forest* (Liu, Ting & Zhou, 2008) and *PCA T²+Q* (MacGregor & Kourti, 1995): classical multivariate statistical process control, which also gives per-sensor contributions. |
| **Gain that justifies a challenger** | Higher TEST F1 than the tuned sigma rule **within** the 20% false alarm limit, or equal F1 with an extra capability the operator needs (explanations, correlation-breaking faults). |
| **Most important trade-off** | Recall vs false alarms (alarm fatigue), then interpretability: operators must see *why* the system alarms. |

Deep sequence models (LSTM / Conv autoencoders) are *Won't have*: 400 s of calibration per
run is too little data to fit them per run, and a short project gains more from careful
evaluation (Zinkevich: simple model and correct pipeline first).

## 4. Tool stack & repository

| Layer | Tool | Reason | B/B/OS |
|---|---|---|---|
| Language & libraries | Python 3.9+, pandas, NumPy, scikit-learn, matplotlib | Known, standard, enough for PCA / Isolation Forest | OSS |
| Storage | CSV in `data/raw`, CSV.gz in `data/processed` | ≈ 30 MB; no joins or concurrency that would need a database | OSS |
| Configuration | `config.yaml` + PyYAML | Paths and parameters out of the code | OSS |
| Experiment tracking | MLflow (local `mlruns/`) | Parameters, metrics, artefacts and git/data tags per run | OSS |
| Testing / CI | pytest, GitHub Actions | Tests on every push, synthetic data so CI needs no download | OSS |
| Deployment / UI | Streamlit dashboard; replay feed (MQTT in production) | Fastest way to a usable operator screen | OSS |

Repository layout (Cookiecutter-style, see `03_implementation.md`): `data/{raw,interim,processed}`,
`src/iiot_ad/`, `scripts/`, `notebooks/`, `models/`, `tests/`, `reports/`, `docs/`, `app/`.
`.gitignore`: raw/interim/processed data, `mlruns/`, `models/*` (except the release record),
virtual environments, `.env`.
