# Changelog

One entry per change to data, features, model or pipeline: what, why, effect on the metric.
Versions are tagged in Git (`git tag v1.1.0`) so every reported number maps to one commit.

## [1.1.1] – 2026-12-06
**Dashboard fixes and current screenshots; model unchanged.**

| What | Why | Effect on TEST metric |
|---|---|---|
| Each page has its own placeholder | Switching pages during a replay left the previous page's charts faded underneath | none |
| Chart font stack with sans-serif fallbacks | Axis labels fell back to a serif font when the web font could not load | none |
| Plant view highlights sensors only during an alert | Shares of a small, normal score coloured nodes as "main driver" | none |
| Detector comparison scatter uses one axis range for all layers; labels separated | Points were squeezed into a corner and labels overlapped | none |
| Evaluation tiles, sidebar width | Nested boxes; speed buttons and sensor names were cut off | none |
| New screenshots in `reports/figures/` (5 pages) and README | Showed the old dashboard design | none |

## [1.1.0] – 2026-12-05
**Pipeline and documentation release; model unchanged.**

| What | Why | Effect on TEST metric |
|---|---|---|
| All paths and parameters moved to `config.yaml` | Week 5: nothing hard-coded | none – all results files reproduced byte for byte |
| Data validation stage (`validate.py`) + processed table | Week 5: fail loudly on bad data | none; finds `other/2` contamination automatically |
| MLflow tracking (`tracking.py`), `models/released_model.json` | Week 5/9: trace results to code + data version | none |
| One-command pipeline (`python run_pipeline.py`, no install needed), `pyproject.toml`, pinned requirements, CI | Reproducibility | none |
| Streaming monitor handles missing values, schema changes and out-of-range readings | Week 7 robustness | none on SKAB (no gaps); 99.2% alert agreement with 5% gaps |
| Python 3.9 compatibility (`from __future__ import annotations`) | `int \| None` crashed on Python 3.9 | none |
| Week 7 evaluation: gap, bootstrap CIs, error analysis, business case, latency, drift, long healthy run | Critical evaluation | **found:** PCA T²+Q and 6-sigma tied (overlapping CIs); 93% alarm share on 2.5 h healthy run |
| Dashboard redesign: dark dashboard with sidebar navigation and four pages (Live monitor, Plant view, Detector comparison, Recordings), KPI cards, σ-deviation trend, state donut, episode table (`app/assets/glass.css`, `.streamlit/config.toml`) | Operator usability; screenshots for the report and video | none |
| Dashboard fix: charts went blank during live replay (Streamlit dropped layered-chart datasets between frames) → data now embedded in each chart spec; `altair_chart(width=)` incompatible with Streamlit 1.50 | Bug | none |
| Weekly project documents, model card, data dictionary, runbooks, report draft | Week 1–9 deliverables | – |

## [1.0.0] – before 2026-12-05
Initial implementation: SKAB download, EDA, four detectors (3/6-sigma rule, Isolation Forest,
PCA T²+Q) plus always-alarm reference, operating-point tuning on DEV, evaluation on TEST,
Streamlit dashboard, 8 unit tests. TEST: PCA T²+Q F1 0.656 at 19.7% false alarms.
