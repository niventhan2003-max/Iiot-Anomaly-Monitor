# RETRAIN.md – runbook for rebuilding and releasing the model

Numbered commands that work from a clean checkout (macOS / Linux; on Windows use
`.venv\Scripts\activate`). Tested 2026-12-05 on Python 3.10.

```bash
# 1. Environment
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt          # pinned versions

# 2. Data (fixed public source, ~30 MB)
python scripts/download_data.py

# 3. Validate - stops with DataValidationError if any file is broken
python run_pipeline.py --stages validate

# 4. Re-tune operating points on DEV only, read the "Chosen on DEV" lines
python run_pipeline.py --stages tune
#    If a chosen value changed, copy it to config.yaml -> detectors.<name>.alert_scale
#    and add a CHANGELOG.md entry.

# 5. Evaluate on TEST + Week 7 checks; writes reports/, mlruns/, models/released_model.json
python run_pipeline.py --stages evaluate solution

# 6. Compare against the released run
mlflow ui                                 # http://127.0.0.1:5000 -> experiment skab-anomaly-detection
pytest -q                                 # 22 tests must pass
```

**Release checks** – promote a new version only if all hold:
1. TEST false alarm rate ≤ 0.20 (`config.yaml → business.max_false_alarm_rate`).
2. TEST F1 not lower than the released run (`models/released_model.json → test_metrics`)
   beyond its bootstrap interval (`reports/results/uncertainty_test.csv`).
3. No more alarms than the released version on the anomaly-free run (`long_run_healthy.csv`).
4. All tests pass in CI.

Then: update `MODEL_CARD.md` metrics, add a `CHANGELOG.md` entry, commit everything in one
commit, and tag it (`git tag v1.x.0 && git push --tags`).

**Live deployment recalibration** (no retraining of code needed): after maintenance, a
restart or a recalibration alert (see `docs/HANDOVER.md`), the monitor re-fits on the next
400 s of confirmed-normal operation – restart `StreamingMonitor` for that pump.
