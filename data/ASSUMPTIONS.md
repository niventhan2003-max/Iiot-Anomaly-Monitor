# Data assumptions and known gaps

Dated so they can be re-checked (recorded 2026-12-05; re-check at every recalibration or data update). Field definitions: `docs/DATA_DICTIONARY.md`.

| Date | Assumption / gap | Affects | Check |
|---|---|---|---|
| 2026-12-05 | The first 400 s of every run are normal operation. | Calibration of every detector | `validate_all()` → `fault_in_calibration`; false for all runs except `other/2` |
| 2026-12-05 | `other/2` breaks this assumption (fault from second 104). | Excluded from headline metrics | `config.yaml → split.contaminated_files` |
| 2026-12-05 | `anomaly` = 1 marks the whole fault period, including seconds where sensors have already recovered. | Point-wise recall and false alarms after the fault | Error analysis, Week 7 |
| 2026-12-05 | Sensor "normal" levels differ between runs (e.g. motor temperature 67–94 °C). | Why calibration is per run | `drift_between_runs.csv` |
| 2026-12-05 | Fluid temperature rises for hours during healthy operation. 400 s is not representative of long-run normal. | Continuous use | `long_run_healthy.csv` |
| 2026-12-05 | Sampling is 1 Hz; the anomaly-free file has 556 two-second steps (logging jitter). | Timing of delays | Validation checks median interval |
| 2026-12-05 | Physical ranges in `config.yaml → validation.ranges` are wide plausibility limits, not engineering limits. | Out-of-range flags | Replace with sensor data sheets in a real plant |
| 2026-12-05 | Costs in `config.yaml → business` are illustrative, not company data. | Business case | Replace with maintenance records in the pilot |
| 2026-12-05 | **Missing from the data:** maintenance logs, pump IDs, operating set-points, ambient temperature, any data longer than ≈ 2.6 h. | Generalisation | – |
