"""Paths and constants. Heavy artifacts live outside the repo; override with env vars on another machine."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

SLUG = "intent"
SEED = 42

DATASET_ID = "PolyAI/banking77"
# Pinned dataset commit so the splits are reproducible.
DATASET_REVISION = "1846984189f2bc0ac51c6fc3a600fa9e1714e0c6"
DATASET_URL = "https://huggingface.co/datasets/PolyAI/banking77"
DATASET_LICENSE = "CC-BY-4.0"
VAL_FRACTION = 0.10

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = Path(os.environ.get("INTENT_REPORTS_DIR", REPO_ROOT / "reports"))
FIGURES_DIR = REPORTS_DIR / "figures"

DATA_DIR = Path(
    os.environ.get("INTENT_DATA_DIR", Path(os.environ.get("ML_DATA_ROOT", "D:/ml-portfolio/data")) / SLUG)
)
MODELS_DIR = Path(
    os.environ.get(
        "INTENT_MODELS_DIR", Path(os.environ.get("ML_MODELS_ROOT", "D:/ml-portfolio/models")) / SLUG
    )
)
RUNS_DIR = MODELS_DIR / "runs"  # checkpoints + logits per run
ONNX_DIR = MODELS_DIR / "onnx"
SERVING_DIR = MODELS_DIR / "serving_bundle"  # what the API / Docker image loads

MLFLOW_DB = MODELS_DIR / "mlflow.db"
MLFLOW_ARTIFACTS = MODELS_DIR / "mlartifacts"
MLFLOW_EXPERIMENT = "banking77-intent-routing"
REGISTERED_MODEL_NAME = "banking77-intent-router"

# Business rule: auto-route only when calibrated confidence keeps precision at or above this on val.
TARGET_PRECISION = 0.98


def write_json(path: Path, obj: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, sort_keys=False, default=_json_default) + "\n", encoding="utf-8"
    )
    return path


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _json_default(o: Any) -> Any:
    try:
        import numpy as np

        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:  # pragma: no cover
        pass
    if isinstance(o, Path):
        return o.as_posix()
    raise TypeError(f"not JSON serialisable: {type(o)}")
