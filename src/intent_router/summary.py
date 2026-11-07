"""Export a compact table of every MLflow run to reports/ so results are reviewable without MLflow."""

from __future__ import annotations

from typing import Any

from intent_router import config, tracking

KEEP_METRICS = [
    "val_accuracy",
    "val_macro_f1",
    "test_accuracy",
    "test_macro_f1",
    "test_ece",
    "test_ece_after_temperature",
    "temperature",
    "train_wall_seconds",
    "peak_vram_allocated_gb",
    "trainable_share_pct",
    "test_auto_routed_share",
    "test_auto_routed_precision",
    "threshold",
]
KEEP_PARAMS = [
    "model_id",
    "method",
    "lr",
    "max_epochs",
    "train_fraction",
    "n_train",
    "features",
    "C",
    "scoring",
    "trainable_params",
]


def run() -> dict[str, Any]:
    import mlflow

    exp_id = tracking.setup()
    df = mlflow.search_runs([exp_id], order_by=["attributes.start_time ASC"])
    cols = {
        "tags.mlflow.runName": "run_name",
        "tags.family": "family",
        "tags.stage": "stage",
        "start_time": "start_time",
        "run_id": "run_id",
    }
    cols |= {f"metrics.{m}": m for m in KEEP_METRICS}
    cols |= {f"params.{p}": p for p in KEEP_PARAMS}
    present = {k: v for k, v in cols.items() if k in df.columns}
    out = df[list(present)].rename(columns=present)
    out.to_csv(config.REPORTS_DIR / "mlflow_runs.csv", index=False, float_format="%.5f")
    summary = {
        "tracking_uri": "sqlite:///<ML_MODELS_ROOT>/intent/mlflow.db (local, no server)",
        "experiment": config.MLFLOW_EXPERIMENT,
        "n_runs": len(out),
        "runs_by_stage": out["stage"].value_counts().to_dict() if "stage" in out else {},
    }
    config.write_json(config.REPORTS_DIR / "mlflow_summary.json", summary)
    print(f"[summary] {len(out)} MLflow runs exported")
    return summary
