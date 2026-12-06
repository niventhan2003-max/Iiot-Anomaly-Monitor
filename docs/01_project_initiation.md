# Week 1 · Project Initiation & Problem Definition

One-page project plan, built from the four Week 1 in-class activities
(pre-mortem, problem statement, stakeholders & priorities, MVP / milestones / risk).
Status notes in *italics* record what changed in later weeks.

## 1. Pre-mortem: why could this project fail?

| | |
|---|---|
| **Most likely pitfall** | *Unclear success metrics.* Anomaly-detection papers report F1 only, and on SKAB a detector that alarms all the time already scores F1 ≈ 0.70, so a "good" F1 could hide a useless system. |
| **How it would happen** | We tune for F1, report a high number, and the maintenance team switches the system off after a week of false alarms. |
| **Prevention (this week)** | Agree a hard limit on the false alarm rate **before** any modelling, and always report an "always alarm" reference next to every model. |
| Second risk | *Underestimating data:* the data must be checked before scoping. → SKAB downloaded and profiled in Week 1 (35 files, 8 sensors, no missing values). |

## 2. Problem statement

| Part | Statement |
|---|---|
| **Context** | A pump-driven water circulation loop (SKAB testbed, Skoltech) runs continuously and is monitored by 8 sensors at 1 Hz: two vibration accelerometers, motor current and voltage, pressure, motor temperature, fluid temperature and flow rate. |
| **Problem** | Faults such as valve closures, leaks, rotor imbalance and cavitation are noticed late, by people, so maintenance cannot step in before damage or downtime. There is rarely enough labelled fault data to train a classifier for every fault type. |
| **Objective** | Flag abnormal behaviour **in real time** from the sensor stream, without needing labelled faults for training, and show **which sensors** are behaving abnormally. |
| **Success metric** | Best F1 on held-out runs **with a false alarm rate ≤ 20%**, beating a hand-set 3-sigma rule and an "always alarm" reference. |

**Business objective vs data science objective** (CRISP-DM Business Understanding)

| Business objective | Data science objective |
|---|---|
| Reduce unplanned pump downtime by catching developing faults early enough for a planned intervention, without flooding the maintenance team with false call-outs. | Build an unsupervised, streaming anomaly detector that is fitted on normal operation only and maximises F1 on unseen fault runs subject to a false alarm rate ≤ 20%. |

A good detector only creates value if it changes a decision: **dispatching a technician
before the fault causes a stop.**

### Feasibility check

| Question | Rating | Evidence |
|---|---|---|
| Data availability | 🟢 Green | SKAB v0.9 is public on GitHub and Kaggle: 35 CSV files, 46,806 labelled 1 Hz readings, no missing values. |
| Legal / ethical | 🟢 Green | GPL-3.0 licence allows academic use with attribution. Machine data only: no personal data, so GDPR does not apply. No scraping. |
| Technical feasibility | 🟢 Green | Tabular, small (≈ 30 MB), standard Python stack; replaying the recordings simulates a live feed, so no hardware is needed. |
| Business value | 🟠 Amber | Only proven if the detector beats simple rules **and** keeps false alarms low. Testbed data, so the transfer to a real plant is untested. *Week 7 confirmed this risk: see `04_evaluation.md`.* |

**Verdict:** go, with the false-alarm constraint as a hard requirement and the business case
re-checked in Week 7.

## 3. Stakeholders & priorities

| Stakeholder | Interest | Success criterion |
|---|---|---|
| Maintenance team lead (**customer**) | Fewer surprise breakdowns, no alarm fatigue | Faults flagged before they cause a stop; ≤ 1 in 5 normal seconds raise an alarm |
| Plant / operations manager (**sponsor**) | Uptime and cost | Avoided downtime is worth more than call-outs plus running cost |
| Control-room operator (**end user**) | A screen they can trust during a shift | Clear status, which sensor is unusual, alert log |
| IT / OT engineering | Maintainable, fits existing SCADA/IoT stack | Runs on a small server, < 1 s per reading, replaceable data feed (e.g. MQTT) |
| Data / ML owner | Reproducible, retrainable | One command reproduces every number; every run tracked |

**KPIs agreed before modelling**

| Type | KPI |
|---|---|
| Technical (primary) | F1 on TEST runs at a false alarm rate ≤ 20% |
| Technical (secondary) | Faults detected (event level), median detection delay, ROC AUC (threshold-free) |
| Business | False call-outs per pump per day vs the break-even rate; value of detected faults per month |

**MoSCoW**

| Priority | Feature |
|---|---|
| **Must** | Streaming detector fitted on normal data only · per-reading alert with smoothing · evaluation against the false-alarm limit and simple baselines · reproducible pipeline |
| **Should** | Per-sensor explanation of each alert · live dashboard with alert log · comparison of several detector families |
| **Could** | Drift monitoring and recalibration rule · business-case calculator · MLflow tracking UI |
| **Won't (this time)** | Real hardware / MQTT connection · fault-type classification (needs labelled faults) · deep sequence models (Conv-AE, LSTM) · automatic work-order creation |

## 4. MVP, milestones & risks

**MVP (one sentence):** a detector that learns normal behaviour from the first minutes of a
run, then raises smoothed alerts on the rest of the run, evaluated on held-out fault types
against a 3-sigma rule and an "always alarm" reference, within a 20% false alarm limit.

| Week | Milestone | Status |
|---|---|---|
| 1 | Problem statement, feasibility, stakeholders, data profiled | ✅ this document |
| 3 | Solution design: architecture, data audit, model plan, stack | ✅ `02_solution_design.md` |
| 5 | Running pipeline: validation, baseline, detectors, MLflow, tests | ✅ `03_implementation.md` |
| 7 | Evaluation vs baselines, error analysis, business case, drift | ✅ `04_evaluation.md` |
| 9 | Documentation: README, model card, data dictionary, report draft | ✅ `05_documentation.md` |
| 11 | Hand-in: report PDF, Git repository, 3–5 min video | ☐ |

**Risk register**

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| F1 inflated by the high anomaly share; metric shopping | High | High | False-alarm limit fixed now; always-alarm reference; ROC AUC |
| Tuning leaks test information | Medium | High | DEV/TEST split by fault type; all settings chosen on DEV (valve1) only |
| Sensor baselines differ between runs (data risk) | Medium | High | Profile in EDA; calibrate per run *(confirmed in Week 3 EDA)* |
| Complex model does not beat simple rules (model risk) | High | Medium | Build the 3-sigma baseline first and report against it even if the model loses |
| Scope creep (live MQTT, fault classification, deep models) | Medium | Medium | Check every new idea against the Must row; listed under Won't |
| Testbed results do not transfer to continuous operation | Medium | High | Test on the long anomaly-free run in Week 7 *(this risk materialised, see `04_evaluation.md`)* |
