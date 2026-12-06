"""Choose each detector's alert threshold (operating point) on the DEV runs.

Rule, fixed before tuning: maximise F1 subject to a false alarm rate of at
most 20% (MAX_FALSE_ALARM_RATE). Only DEV runs (valve1) are used here; the
chosen values are then hard-coded as defaults in src/iiot_ad/models.py and
evaluated on the TEST runs by run_experiments.py.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without `pip install -e .`

import pandas as pd  # noqa: E402

from iiot_ad import tracking  # noqa: E402
from iiot_ad.config import (CALIBRATION_ROWS, CONTAMINATED_FILES, DEV_GROUPS,  # noqa: E402
                            LABEL, MAX_FALSE_ALARM_RATE, RESULTS_DIR)
from iiot_ad.data import load_experiments  # noqa: E402
from iiot_ad.metrics import confusion, scores_from_counts  # noqa: E402
from iiot_ad.models import (IsolationForestDetector, PCAT2QDetector,  # noqa: E402
                            SigmaRule, smooth_alerts)

# Threshold multipliers tried for each detector (relative to its calibration limit).
GRIDS = {
    "sigma rule (x3 sigma)": (lambda: SigmaRule(3.0), [1, 1.5, 2, 2.5, 3, 4, 5, 6]),
    "Isolation Forest": (lambda: IsolationForestDetector(alert_scale=1.0), [0.9, 0.95, 1.0, 1.05, 1.1]),
    "PCA T²+Q": (lambda: PCAT2QDetector(alert_scale=1.0), [1, 1.5, 2, 3, 4, 6, 8, 12, 16]),
}


def main():
    dev = [e for e in load_experiments(DEV_GROUPS) if e.key not in CONTAMINATED_FILES]
    fitted = {name: [(e, make().fit(e.calibration)) for e in dev] for name, (make, _) in GRIDS.items()}
    rows = []
    for name, (_, grid) in GRIDS.items():
        for scale in grid:
            total = dict(tp=0, fp=0, fn=0, tn=0)
            for e, det in fitted[name]:
                flags = smooth_alerts(det.score(e.df) > det.threshold_ * scale, det.k, det.n)
                c = confusion(e.df[LABEL].to_numpy()[CALIBRATION_ROWS:], flags[CALIBRATION_ROWS:])
                total = {k: total[k] + c[k] for k in total}
            rows.append({"detector": name, "scale": scale, **scores_from_counts(total)})
    df = pd.DataFrame(rows)
    df["meets_far_limit"] = df["false_alarm_rate"] <= MAX_FALSE_ALARM_RATE
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / "tuning_dev_operating_points.csv", index=False)
    pd.set_option("display.width", 140)
    print(df.round(3).to_string(index=False))
    best = df[df["meets_far_limit"]].sort_values("f1", ascending=False).groupby("detector").head(1)
    print("\nChosen on DEV (best F1 with false alarm rate <= "
          f"{MAX_FALSE_ALARM_RATE:.0%}):\n", best.round(3).to_string(index=False))
    with tracking.run("operating-point tuning (DEV)", tags={"stage": "tuning"}):
        tracking.log(params={"grid": {k: v[1] for k, v in GRIDS.items()},
                             "max_false_alarm_rate": MAX_FALSE_ALARM_RATE},
                     metrics={f"best_f1_{r.detector.split()[0]}": r.f1 for r in best.itertuples()},
                     artifacts=[RESULTS_DIR / "tuning_dev_operating_points.csv"])


if __name__ == "__main__":
    main()
