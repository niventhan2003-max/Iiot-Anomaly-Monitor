# Executive summary – early fault warning for circulation pumps

**Recommendation: run a three-month shadow-mode pilot on two to three pumps. Do not send
technicians on its alerts yet.**

**What we built.** A monitoring tool that learns how a pump normally behaves from its first
few minutes of sensor data, then watches eight sensors every second and raises an alert,
naming the sensors that look wrong, when the pump starts to behave abnormally. It needs no
history of past breakdowns to learn from.

**How well it works.** On 17 recorded test runs with fault types it had never seen, it
flagged 15 faults while staying within the agreed limit of at most one false alarm in five
normal seconds. Today's simple rule would need more than twice as many false alarms
(44%). It catches rotor imbalance and overheating well, but valve faults about a minute
late, and it missed one leak and one cavitation run. Its accuracy is about the same as a
well-tuned simple rule (F1 0.66 vs 0.65, both with a wide range of roughly ±0.15 across
runs); we prefer it because it explains its alerts.

**What it cannot do yet.** On two and a half hours of healthy operation it raises alerts
most of the time, because the water slowly warms up and the tool learned "normal" from only
a few minutes. With our illustrative cost assumptions, the fleet can afford about one false
call-out per pump every five days; the tool currently produces far more, so alerts would
cost more than the breakdowns they prevent.

**Decision and next steps.**

| Step | Owner | Timeline | Cost |
|---|---|---|---|
| Lengthen calibration to cover warm-up; re-test on healthy data | Data team | 4 weeks | ≈ 40 h |
| Shadow-mode pilot: alerts logged, technicians label them | Maintenance lead | 3 months | ≈ €400 / month |
| Go / no-go: ≤ 0.2 false alerts per pump-day and ≥ 80% of faults flagged before a stop | Plant manager | after pilot | – |
