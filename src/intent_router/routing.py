"""Calibration + business threshold for the selected model.

1. Temperature T is fitted on validation logits (done in `results.build_report`).
2. On validation, pick the lowest calibrated-confidence threshold whose auto-routed messages reach the
   target precision (config.TARGET_PRECISION, fixed before looking at test).
3. Apply T and the threshold to the test set once: share auto-routed vs sent to a human, realised precision.
"""

from __future__ import annotations

import csv
import itertools
from typing import Any

import numpy as np

from intent_router import config, tracking
from intent_router.calibration import routing_report, select_threshold
from intent_router.data import load_splits
from intent_router.metrics import expected_calibration_error, per_class_f1, softmax, top_confused_pairs

TARGETS = (0.90, 0.95, 0.97, 0.98, 0.99)


def reliability_bins(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> list[dict[str, Any]]:
    conf, ok = probs.max(1), probs.argmax(1) == y
    edges = np.linspace(0, 1, n_bins + 1)
    out = []
    for lo, hi in itertools.pairwise(edges):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            out.append(
                {
                    "bin": [float(lo), float(hi)],
                    "n": int(m.sum()),
                    "mean_confidence": float(conf[m].mean()),
                    "accuracy": float(ok[m].mean()),
                }
            )
    return out


def run() -> dict[str, Any]:
    s = load_splits()
    best = config.read_json(config.REPORTS_DIR / "selection.json")["best_run"]
    rep = config.read_json(config.REPORTS_DIR / "models" / f"{best}.json")
    T = rep["temperature"]
    val_logits = np.load(config.RUNS_DIR / best / "val_logits.npy")
    test_logits = np.load(config.RUNS_DIR / best / "test_logits.npy")
    pv, pt = softmax(val_logits, T), softmax(test_logits, T)
    pt_raw = softmax(test_logits)
    ok_v, ok_t = pv.argmax(1) == s.val_label, pt.argmax(1) == s.test_label

    sweep = []
    for tgt in TARGETS:
        thr = select_threshold(pv.max(1), ok_v, tgt)
        sweep.append(
            {
                "target_precision": tgt,
                "threshold": thr,
                "val": routing_report(pv.max(1), ok_v, thr),
                "test": routing_report(pt.max(1), ok_t, thr),
            }
        )
    primary = next(r for r in sweep if r["target_precision"] == config.TARGET_PRECISION)

    y_pred = pt.argmax(1)
    f1 = per_class_f1(s.test_label, y_pred, len(s.label_names))
    order = np.argsort(f1)
    out = {
        "model": best,
        "temperature": T,
        "test_ece": {
            "before": expected_calibration_error(pt_raw, s.test_label),
            "after": expected_calibration_error(pt, s.test_label),
        },
        "target_precision": config.TARGET_PRECISION,
        "primary": primary,
        "sweep": sweep,
        "top_confused_pairs_test": top_confused_pairs(s.test_label, y_pred, s.label_names, k=10),
        "weakest_intents_test_f1": [{"intent": s.label_names[i], "f1": float(f1[i])} for i in order[:8]],
        "reliability_test": {
            "before": reliability_bins(pt_raw, s.test_label),
            "after": reliability_bins(pt, s.test_label),
        },
        "scope": "threshold and T chosen on the 1,000-row val split; "
        "numbers under 'test' are the 3,080-row test",
    }
    config.write_json(config.REPORTS_DIR / "calibration_routing.json", out)
    with open(config.REPORTS_DIR / "per_class_f1_test.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["intent", "f1", "support"])
        for i in order:
            w.writerow([s.label_names[i], f"{f1[i]:.4f}", int((s.test_label == i).sum())])

    import mlflow

    with tracking.run(
        "calibration_routing",
        params={"model": best, "target_precision": config.TARGET_PRECISION},
        tags={"stage": "calibration"},
    ):
        mlflow.log_metrics(
            {
                "temperature": T,
                "test_ece_before": out["test_ece"]["before"],
                "test_ece_after": out["test_ece"]["after"],
                "threshold": primary["threshold"],
                "test_auto_routed_share": primary["test"]["auto_routed_share"],
                "test_auto_routed_precision": primary["test"]["auto_routed_precision"] or 0.0,
            }
        )
        mlflow.log_artifact(str(config.REPORTS_DIR / "calibration_routing.json"))
    p = primary["test"]
    print(
        f"[routing] T={T:.3f} thr={primary['threshold']:.4f} -> test auto-routed "
        f"{p['auto_routed_share']:.1%} at precision {p['auto_routed_precision']:.4f}"
    )
    return out
