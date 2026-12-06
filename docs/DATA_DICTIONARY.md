# Data dictionary and lineage

Source: SKAB v0.9, <https://github.com/waico/SKAB> (GPL-3.0). Sensor descriptions from the
SKAB documentation. Assumptions and gaps: `data/ASSUMPTIONS.md`.

## Raw files – `data/raw/<group>/<n>.csv` (`;`-separated)

| Field | Type | Unit | Allowed values (validation) | Meaning |
|---|---|---|---|---|
| `datetime` | datetime | s (1 Hz) | increasing, unique, median step ≈ 1 s | Time of the reading |
| `Accelerometer1RMS` | float | g (RMS) | 0 – 5 | Vibration of the pump, sensor 1 |
| `Accelerometer2RMS` | float | g (RMS) | 0 – 5 | Vibration of the pump, sensor 2 |
| `Current` | float | A | 0 – 10 | Electric motor current |
| `Pressure` | float | bar | −5 – 10 | Pressure in the loop after the pump |
| `Temperature` | float | °C | 0 – 150 | Temperature of the motor body |
| `Thermocouple` | float | °C | 0 – 150 | Temperature of the fluid in the circuit |
| `Voltage` | float | V | 0 – 400 | Motor voltage |
| `Volume Flow RateRMS` | float | L/min | 0 – 200 | Fluid flow rate in the loop |
| `anomaly` | float | – | {0, 1} | 1 = system in a fault state (label; evaluation only) |
| `changepoint` | float | – | {0, 1} | 1 = start/end of a fault (not used) |

Groups: `anomaly-free` (1 file, 9,405 rows, no labels), `valve1` (16, DEV), `valve2` (4, TEST),
`other` (14, TEST). Total 46,806 rows, no missing values.

## Processed table – `data/processed/skab_runs.csv.gz` (regenerated)

All raw columns above plus:

| Field | Type | Meaning |
|---|---|---|
| `run` | str | Run key, e.g. `valve1/3` |
| `group` | str | `valve1`, `valve2` or `other` |
| `split` | str | `dev` (tuning) or `test` (final evaluation) |
| `t` | int | Seconds since the start of the run |
| `phase` | str | `calibration` (t < 400) or `monitoring` |
| `contaminated` | bool | Fault starts inside the calibration window (`other/2`) |

## Monitor output – `StreamingMonitor.history_frame()`

| Field | Meaning |
|---|---|
| `t`, `timestamp` | Second in run, time of reading |
| `phase` | `calibrating` / `monitoring` |
| `score` | Anomaly score (PCA: max of T²/limit, Q/limit) |
| `threshold` | Alert threshold for this run |
| `raw_flag` | Score above threshold this second |
| `alert` | After 5-of-10 s smoothing |
| `data_issue` | `imputed: <sensors>` and/or `out_of_range: <sensors>` |

## Lineage

```
github.com/waico/SKAB ──download_data.py──▶ data/raw/*.csv (read-only)
data/raw ──validate.validate_all()──▶ data/interim/validation_report.csv
data/raw ──validate.build_processed_table()──▶ data/processed/skab_runs.csv.gz
data/raw ──run_eda.py──▶ reports/{figures,results}/eda_*
data/raw (DEV only) ──tune_operating_points.py──▶ reports/results/tuning_dev_operating_points.csv ──▶ config.yaml (detectors.*)
data/raw + config.yaml ──run_experiments.py──▶ reports/results/results_*.csv, figures, mlruns/, models/released_model.json
data/raw + config.yaml ──evaluate_solution.py──▶ generalisation_gap, uncertainty, errors, business_case, robustness, latency, drift, long_run
```
