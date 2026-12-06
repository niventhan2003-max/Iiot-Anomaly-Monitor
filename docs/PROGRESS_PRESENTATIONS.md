# In-class progress presentations (≈ 3 minutes each)

The module requires at least three; each one walks through the four activity results of the
previous session, says what changed and why, and takes one question.

## Week 3 – presenting the Week 1 plan (`docs/01_project_initiation.md`)
1. **Pre-mortem:** most likely failure is metric shopping on F1 → false-alarm limit fixed up front.
2. **Problem statement:** context / problem / objective / success metric; feasibility green except business value (amber).
3. **Stakeholders & MoSCoW:** maintenance lead, plant manager, operator; Won't: real hardware, fault classification, deep models.
4. **MVP & risks:** per-run calibration + smoothed alerts vs 3-sigma and always-alarm; top risk: tuning leaks test data → split by fault type.
*Changed since Week 1:* calibration per run added after EDA showed baselines shift between runs.

## Week 5 – presenting the Week 3 design (`docs/02_solution_design.md`)
1. **Architecture:** data flow diagram; target, granularity (1 Hz), evaluation data, baselines.
2. **Data audit:** SKAB green on completeness/timeliness, amber on consistency (baseline shift) and accuracy (`other/2`).
3. **Model plan:** unsupervised; always alarm + 3-sigma baselines; Isolation Forest and PCA T²+Q challengers; required gain.
4. **Stack & repo:** pandas/scikit-learn/Streamlit/MLflow, all open source; layout and `.gitignore`.
*Changed since Week 3:* drift-robust rolling features dropped – did not generalise.

## Week 7 – presenting the Week 5 pipeline (`docs/03_implementation.md`)
1. **Layout:** components → modules, `config.yaml`.
2. **Pipeline & leakage:** validation stops; streaming = batch test.
3. **Validation & iteration:** per-run chronological split, DEV/TEST by fault type; iteration table.
4. **Reproducibility:** pinned env, seed, 22 tests, CI. **Show one MLflow run** (PCA T²+Q, `test_f1` 0.656).

## Week 9 – presenting the Week 7 evaluation (`docs/04_evaluation.md`)
1. **Metrics & baseline:** F1 at ≤ 20% false alarms; always-alarm 0.71 shows why F1 alone misleads.
2. **Business case:** break-even 0.21 false call-outs per pump-day vs 67 measured.
3. **Solution check:** robustness tests pass; long healthy run fails (93% alarm share); drift signal & threshold.
4. **Verdict** (read aloud): "Pilot in shadow mode; do not dispatch technicians from it yet." Chart: `results_summary.png`.
