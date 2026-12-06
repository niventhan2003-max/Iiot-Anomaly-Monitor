# Video demo script (target 4:30, max 5:00)

Record the screen at 1080p. Start the dashboard first (`streamlit run app/dashboard.py`)
and have a terminal, VS Code and `mlflow ui` open in tabs.

| Time | Screen | Say (key points) |
|---|---|---|
| 0:00–0:30 | README top / dashboard screenshot | Problem: pump faults noticed late. Goal: real-time alerts without labelled faults, explaining which sensors. Dataset: SKAB, 8 sensors at 1 Hz. Success metric: best F1 with ≤ 20% false alarms. |
| 0:30–1:15 | Architecture diagram in README, then `src/iiot_ad/` tree | Five components: replay feed → streaming monitor → detectors → alert logic → dashboard; labels only for evaluation; per-run calibration (show `drift_between_runs.png` briefly). |
| 1:15–2:00 | Terminal: `python run_pipeline.py --stages validate tune evaluate` | One command; validation stops on bad data; tuning on DEV only; evaluation on unseen fault types; point to `config.yaml`. |
| 2:00–2:20 | `mlflow ui` | Every detector run with parameters, metrics, git commit and data version tags. |
| 2:20–3:30 | Dashboard: pick `valve2/0`, PCA T²+Q, play at 50× | Calibrating → normal → ALERT; "why?" panel names the sensors; alert log; end-of-run evaluation. Switch to `other/9` (rotor imbalance) to show a fast detection. |
| 3:30–4:15 | `results_summary.png`, table in `docs/04_evaluation.md` | 3-sigma wins F1 only with 44% false alarms; PCA T²+Q 0.66 at 19.7%, tied with 6-sigma; errors: late valve detection, post-fault alarms. |
| 4:15–4:45 | `long_run_healthy.csv` / business case | Honest limit: alarms 93% of the time on 2.5 h healthy run → recommendation: shadow-mode pilot after longer calibration. |
| 4:45–5:00 | `pytest -q` (22 passed) | Tests and CI; thanks. |

Checklist: upload (YouTube unlisted or OneDrive), test the link in a private window,
paste it into the README, the report's first page and `docs/report/REPORT_DRAFT.md`.
