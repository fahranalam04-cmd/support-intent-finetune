"""Rung (e): low-data learning curve of the validation-selected method vs the TF-IDF baseline.

Two stages so the GPU lock is never held during CPU work:
  learning-curve           GPU: retrain the selected encoder on 10/25/50% of train
  learning-curve-baseline  CPU: refit TF-IDF on the same subsets, then merge both into one report
"""

from __future__ import annotations

from typing import Any

from intent_router import baseline, config
from intent_router.data import load_splits

FRACTIONS = (0.10, 0.25, 0.50, 1.00)
_ENCODER_ROWS = config.MODELS_DIR / "learning_curve_encoder_rows.json"


def _row(r: dict[str, Any], method: str, frac: float) -> dict[str, Any]:
    return {
        "method": method,
        "fraction": frac,
        "n_train": r["params"]["n_train"],
        "val_macro_f1": r["val"]["macro_f1"],
        "test_accuracy": r["test"]["accuracy"],
        "test_macro_f1": r["test"]["macro_f1"],
        "epochs_run": r["epochs_run"],
        "max_epochs": r["params"]["max_epochs"],
        "train_wall_seconds": r["train_wall_seconds"],
    }


def run_encoder() -> list[dict[str, Any]]:
    from intent_router.train_encoder import PRESETS, fraction_config, train

    s = load_splits()
    preset = config.read_json(config.REPORTS_DIR / "selection.json")["best_preset"]
    if preset is None:
        raise SystemExit("best model is not a fine-tuned encoder; learning curve is defined for encoders")
    cfg = PRESETS[preset]
    rows = []
    for frac in FRACTIONS:
        if frac == 1.0:  # reuse the main run instead of retraining it
            r = config.read_json(config.REPORTS_DIR / "models" / f"{cfg.name}.json")
        else:
            r = train(fraction_config(cfg, frac), s)
        rows.append(_row(r, cfg.name, frac))
    config.write_json(_ENCODER_ROWS, rows)
    return rows


def run_baseline_and_merge() -> dict[str, Any]:
    s = load_splits()
    rows = config.read_json(_ENCODER_ROWS) + baseline.learning_curve(FRACTIONS, s)
    out = {
        "fractions": list(FRACTIONS),
        "note": "stratified train subsets (seed 42); val and the full 3,080-row test set are fixed; "
        "encoder max_epochs scaled by 1/sqrt(fraction) with early stopping on val macro-F1; "
        "TF-IDF keeps its val-tuned config; single seed per point",
        "rows": rows,
    }
    config.write_json(config.REPORTS_DIR / "learning_curve.json", out)
    return out
