# Week 9 · Project Documentation

## 1. Documentation audit ("if I left tomorrow")

| Gap a successor would hit | Tag | Fixed in |
|---|---|---|
| Which command reproduces the reported numbers? | Reproducibility | `README.md` → How to run; `python run_pipeline.py` |
| Which data version and code version produced them? | Audit | MLflow tags `git_commit`, `data_version`; `models/released_model.json` |
| What does each field mean, what is missing? | Knowledge | `docs/DATA_DICTIONARY.md`, `data/ASSUMPTIONS.md` |
| What is the model for, and where does it fail? | Audit / handover | `MODEL_CARD.md` |
| How do I retrain and release a new version? | Handover | `RETRAIN.md` |
| Who owns what, what to do when it breaks? | Handover | `docs/HANDOVER.md` |
| Why was a decision taken (e.g. per-run calibration, PCA vs 6-sigma)? | Knowledge | `docs/01`–`04`, `CHANGELOG.md` |

**Most expensive gap before this week:** the release record. Without it a successor could not
tell which detector settings and data version the reported F1 came from.

## 2. Document map

| Document | Audience | Content |
|---|---|---|
| `README.md` | anyone cloning the repo | overview, setup, run, results, structure – links to the rest |
| `docs/01_project_initiation.md` | sponsor, team | problem statement, feasibility, stakeholders, MoSCoW, MVP, risks |
| `docs/02_solution_design.md` | team, IT | architecture, data audit, model plan, stack |
| `docs/03_implementation.md` | developers | layout, pipeline, leakage, validation, iterations, reproducibility |
| `docs/04_evaluation.md` | team lead, sponsor | verdict, results, errors, business case, robustness, monitoring |
| `docs/EXECUTIVE_SUMMARY.md` | manager (5 minutes) | one page: what, how well, recommendation |
| `MODEL_CARD.md` | users, auditors | intended use, data, metrics, limitations, ethics |
| `docs/DATA_DICTIONARY.md`, `data/ASSUMPTIONS.md` | analysts | fields, lineage, assumptions |
| `RETRAIN.md`, `docs/HANDOVER.md`, `CHANGELOG.md` | next owner | runbooks, owners, history |
| `docs/report/REPORT_DRAFT.md` | module assessment | final report draft (< 3,000 words) |
| `docs/VIDEO_SCRIPT.md`, `docs/PROGRESS_PRESENTATIONS.md` | assessment | 3–5 min demo script; talking points for in-class updates |

## 3. Versioning together

| Item | How it is versioned |
|---|---|
| Code | Git; tag `v1.1.0` on the commit behind the report |
| Data | Fixed public source + `data_version` hash logged with every run |
| Model | `models/released_model.json` → MLflow run ID; parameters in `config.yaml` |
| Docs | in the repo, updated in the same commit as the code; `CHANGELOG.md` |

## 4. Change log (last three entries) & handover check
See `CHANGELOG.md`. Reported result → one commit (tag `v1.1.0`), one data version
(`a5e25031864b`), one MLflow run (`models/released_model.json → mlflow_run_id`).
Most likely failure and first fix: constant alerting after warm-up → recalibrate
(`docs/HANDOVER.md`). Document found out of date this week: the README results section
did not mention the long-run false-alarm problem → updated.
