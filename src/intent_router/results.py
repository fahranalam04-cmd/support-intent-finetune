"""One place that turns a model's val/test scores into the standard report, so every rung of the ladder
is evaluated identically (accuracy, macro-F1, per-class F1, ECE before/after temperature scaling)."""

from __future__ import annotations

from typing import Any

import numpy as np

from intent_router import config
from intent_router.calibration import fit_temperature
from intent_router.data import Splits
from intent_router.metrics import evaluate_probs, softmax


def build_report(
    run_name: str,
    val_scores: np.ndarray,
    test_scores: np.ndarray | None,
    splits: Splits,
    extra: dict[str, Any] | None = None,
    test_labels: np.ndarray | None = None,
) -> dict[str, Any]:
    """`*_scores` are unnormalised class scores (logits / log-probs / LLM log-likelihoods)."""
    out_dir = config.RUNS_DIR / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "val_logits.npy", val_scores.astype(np.float32))
    temperature = fit_temperature(val_scores, splits.val_label)
    val = evaluate_probs(softmax(val_scores), splits.val_label, splits.label_names)
    val.pop("per_class_f1")
    val["ece_after_temperature"] = evaluate_probs(
        softmax(val_scores, temperature), splits.val_label, splits.label_names
    )["ece"]
    report: dict[str, Any] = {"run_name": run_name, "temperature": temperature, "val": val}
    if test_scores is not None:
        y_test = splits.test_label if test_labels is None else test_labels
        np.save(out_dir / "test_logits.npy", test_scores.astype(np.float32))
        test = evaluate_probs(softmax(test_scores), y_test, splits.label_names)
        test_cal = evaluate_probs(softmax(test_scores, temperature), y_test, splits.label_names)
        test["ece_after_temperature"] = test_cal["ece"]
        test["nll_after_temperature"] = test_cal["nll"]
        report["test"] = test
    report.update(extra or {})
    config.write_json(config.REPORTS_DIR / "models" / f"{run_name}.json", report)
    return report


def log_report_to_mlflow(report: dict[str, Any]) -> None:
    import mlflow

    from intent_router import tracking

    tracking.log_eval("val", report["val"])
    if "test" in report:
        tracking.log_eval("test", report["test"])
    mlflow.log_metric("temperature", report["temperature"])
    mlflow.log_artifact(str(config.REPORTS_DIR / "models" / f"{report['run_name']}.json"))
