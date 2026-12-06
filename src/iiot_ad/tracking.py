"""Experiment tracking with MLflow (Week 5: "log every run").

Each detector evaluation is logged as one MLflow run with
  parameters - detector name and hyperparameters, split protocol
  metrics   - precision, recall, F1, false alarm rate, AUC, median delay
              for DEV and TEST
  artefacts - results tables and figures
  tags      - git commit, data version (hash of the raw files), author

MLflow is optional at run time: if it is not installed, `log_run` prints a
note and does nothing, so the pipeline still runs (e.g. in CI).
"""
from __future__ import annotations

import getpass
import hashlib
import subprocess
from contextlib import contextmanager
from pathlib import Path

from .config import PROJECT_ROOT, RAW_DIR, TRACKING

try:
    import mlflow
except ImportError:  # pragma: no cover
    mlflow = None


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or "no-git"
    except Exception:  # noqa: BLE001
        return "no-git"


def data_version() -> str:
    """Short hash over the names and contents of every raw CSV: changes if any
    file is added, removed or edited, so a result can be tied to its data."""
    h = hashlib.sha256()
    for p in sorted(RAW_DIR.rglob("*.csv")):
        h.update(str(p.relative_to(RAW_DIR)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def _setup():
    uri = TRACKING["tracking_uri"]
    if "://" not in uri:
        uri = (PROJECT_ROOT / uri).resolve().as_uri()
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(TRACKING["experiment_name"])


@contextmanager
def run(name: str, tags: dict | None = None):
    """Context manager yielding an active MLflow run, or None without MLflow."""
    if mlflow is None:
        print(f"[tracking] mlflow not installed, run '{name}' not logged")
        yield None
        return
    _setup()
    base_tags = {"git_commit": git_commit(), "data_version": data_version(),
                 "author": getpass.getuser()}
    with mlflow.start_run(run_name=name, tags={**base_tags, **(tags or {})}) as active:
        yield active


def log(params: dict | None = None, metrics: dict | None = None,
        artifacts: list[Path] | None = None):
    if mlflow is None or mlflow.active_run() is None:
        return
    if params:
        mlflow.log_params({k: str(v) for k, v in params.items()})
    if metrics:
        mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v is not None})
    for a in artifacts or []:
        if Path(a).exists():
            mlflow.log_artifact(str(a))
