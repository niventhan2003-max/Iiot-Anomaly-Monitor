"""Central configuration.

All paths, column names, split settings, business assumptions and detector
parameters live in `config.yaml` at the project root. This module loads that
file once and exposes the values as constants, so the rest of the code never
hard-codes them. Set the environment variable IIOT_AD_CONFIG to use a
different YAML file (e.g. for an experiment).
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = Path(os.environ.get("IIOT_AD_CONFIG", PROJECT_ROOT / "config.yaml"))


def load_config(path: Path | str = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


CFG = load_config()


def _path(rel: str) -> Path:
    return PROJECT_ROOT / rel


# ---------------------------------------------------------------- paths
RAW_DIR = _path(CFG["data"]["raw_dir"])
INTERIM_DIR = _path(CFG["data"]["interim_dir"])
PROCESSED_DIR = _path(CFG["data"]["processed_dir"])
FIGURES_DIR = _path(CFG["outputs"]["figures_dir"])
RESULTS_DIR = _path(CFG["outputs"]["results_dir"])
MODELS_DIR = _path(CFG["outputs"]["models_dir"])
DATA_URL = CFG["data"]["source_url"]
ZIP_URL = CFG["data"]["zip_url"]

# ---------------------------------------------------------------- columns
SENSORS: list[str] = CFG["data"]["sensors"]
LABEL: str = CFG["data"]["label"]
CHANGEPOINT: str = CFG["data"]["changepoint"]
FAULT_GROUPS: list[str] = CFG["data"]["fault_groups"]

# ---------------------------------------------------------------- split
# Settings (window sizes, thresholds, smoothing) were chosen on the DEV runs
# only. TEST runs were never looked at while tuning, and they include fault
# types that do not appear in DEV at all.
DEV_GROUPS: list[str] = CFG["split"]["dev_groups"]
TEST_GROUPS: list[str] = CFG["split"]["test_groups"]

# Each run starts with normal operation. The first CALIBRATION_ROWS rows
# (~6.7 minutes at 1 Hz) are used to learn "normal" for that run; labels are
# never used for fitting. Evaluation is on the rest: a chronological split.
CALIBRATION_ROWS: int = CFG["split"]["calibration_rows"]

# Files whose anomaly starts inside the calibration window. Fitting on them
# would teach the model that the fault is normal, so they are reported
# separately instead of in the headline numbers.
CONTAMINATED_FILES: set[str] = set(CFG["split"]["contaminated_files"])

# ---------------------------------------------------------------- business
# Business constraint agreed before tuning: a maintenance team will ignore a
# system that raises alerts on more than 1 in 5 normal seconds.
MAX_FALSE_ALARM_RATE: float = CFG["business"]["max_false_alarm_rate"]
BUSINESS: dict = CFG["business"]

# ---------------------------------------------------------------- models etc.
DETECTOR_PARAMS: dict = CFG["detectors"]
VALIDATION: dict = CFG["validation"]
MONITORING: dict = CFG["monitoring"]
TRACKING: dict = CFG["tracking"]
RANDOM_STATE: int = CFG["project"]["random_state"]

# What each run simulates (from the SKAB documentation). Shown in the dashboard.
FAULT_DESCRIPTIONS = {
    "valve1": "Valve closed at the pump inlet",
    "valve2": "Valve closed at the pump outlet",
    "other/1": "Fluid leak / fluid addition", "other/2": "Fluid leak / fluid addition",
    "other/3": "Fluid leak / fluid addition", "other/4": "Fluid leak / fluid addition",
    "other/5": "Rotor imbalance (sharp)", "other/6": "Rotor imbalance (linear)",
    "other/7": "Rotor imbalance (step)", "other/8": "Rotor imbalance (spike)",
    "other/9": "Rotor imbalance (exponential)",
    "other/10": "Slow increase of water in the circuit",
    "other/11": "Sudden increase of water in the circuit",
    "other/12": "Tank drained until cavitation",
    "other/13": "Two-phase flow into the pump (cavitation)",
    "other/14": "Hot water supplied to the loop",
}


def describe_run(key: str) -> str:
    return FAULT_DESCRIPTIONS.get(key) or FAULT_DESCRIPTIONS.get(key.split("/")[0], "")
