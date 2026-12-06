# Handover notes

## Owners & contacts
| Area | Owner | Contact |
|---|---|---|
| Code, model, documentation | _Your name_ (project author) | _your email_ |
| Data feed (SKAB replay; MQTT in production) | IT / OT engineering | _to be assigned_ |
| Business decision: pilot / rollout | Maintenance team lead | _to be assigned_ |

## Monitoring & alerts
| What | Where | Threshold → action |
|---|---|---|
| Alarm share per pump, last hour | dashboard / monitor history | > 20% with no confirmed fault → recalibrate |
| Per-sensor PSI, recent normal vs calibration | `iiot_ad.drift.needs_recalibration` | > 0.25 → recalibrate |
| Data-quality flags (`imputed`, `out_of_range`) | dashboard banner, `data_issue` column | sustained flags → check sensor / feed |
| Model performance on new evidence | MLflow experiment `skab-anomaly-detection` | see `RETRAIN.md` release checks |

## Runbook for known failures
| Failure | Symptom | Fix |
|---|---|---|
| Data feed missing a column | `DataValidationError: reading ... lacks sensors` | Check provider column names vs `config.yaml → data.sensors`; update mapping; restart monitor |
| Sensor drops out | `imputed: <sensor>` on every reading | Value is frozen at last valid reading – fix the sensor; alerts for that sensor are unreliable meanwhile |
| Constant alerting during normal operation | alarm share near 100% | Expected after warm-up / maintenance (Week 7 finding) – recalibrate on 400 s of confirmed-normal data |
| Validation fails after re-download | pipeline stops at `validate` | Read `data/interim/validation_report.csv`; source may have changed – pin a commit of SKAB |
| `ModuleNotFoundError: iiot_ad` | when running `python -m iiot_ad.pipeline` | use `python run_pipeline.py`, or `pip install -e .` with pip ≥ 21.3 |
| `ModuleNotFoundError: yaml` / editable-install error on `pip install` | old pip (21.x) | `python -m pip install --upgrade pip`, then `pip install -r requirements.txt` |
| `TypeError: unsupported operand type(s) for \|` | Python 3.9 with old code | use v1.1.0 or later |

## Keeping documentation living
Review README, MODEL_CARD.md, DATA_DICTIONARY.md and RETRAIN.md at every release; update
them in the same commit as the code. Mark outdated sections instead of leaving them wrong.
