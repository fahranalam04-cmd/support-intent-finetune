"""MLflow helpers: local sqlite backend + artifact root on the models drive (no server, no account)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from intent_router import config


def setup() -> str:
    """Point MLflow at the local sqlite store and make sure the experiment exists. Returns experiment id."""
    import mlflow

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{config.MLFLOW_DB.as_posix()}")
    exp = mlflow.get_experiment_by_name(config.MLFLOW_EXPERIMENT)
    if exp is None:
        exp_id = mlflow.create_experiment(
            config.MLFLOW_EXPERIMENT, artifact_location=config.MLFLOW_ARTIFACTS.resolve().as_uri()
        )
    else:
        exp_id = exp.experiment_id
    mlflow.set_experiment(experiment_id=exp_id)
    return exp_id


@contextmanager
def run(
    run_name: str, params: dict[str, Any] | None = None, tags: dict[str, str] | None = None
) -> Iterator[Any]:
    import mlflow

    setup()
    with mlflow.start_run(run_name=run_name, tags=tags) as r:
        if params:
            mlflow.log_params({k: _short(v) for k, v in params.items()})
        yield r


def log_eval(split: str, metrics: dict[str, Any]) -> None:
    """Log the scalar part of an `evaluate_probs` bundle as `<split>_<metric>`."""
    import mlflow

    mlflow.log_metrics({f"{split}_{k}": float(v) for k, v in metrics.items() if isinstance(v, int | float)})


def log_artifact(path: Path, artifact_path: str | None = None) -> None:
    import mlflow

    mlflow.log_artifact(str(path), artifact_path=artifact_path)


def _short(v: Any) -> Any:
    s = str(v)
    return s if len(s) <= 500 else s[:497] + "..."
