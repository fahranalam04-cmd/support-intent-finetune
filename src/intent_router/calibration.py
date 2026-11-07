"""Temperature scaling and the confidence threshold that decides auto-route vs human hand-off."""

from __future__ import annotations

import numpy as np

from intent_router.metrics import nll, softmax


def fit_temperature(logits: np.ndarray, y_true: np.ndarray, lo: float = 0.02, hi: float = 50.0) -> float:
    """Minimise validation NLL over a single temperature T (Guo et al., 2017).

    NLL(softmax(beta * z)) is convex in beta = 1/T, so a golden-section search on beta is exact enough.
    """
    z = np.asarray(logits, dtype=np.float64)

    def f(beta: float) -> float:
        return nll(softmax(z * beta), y_true)

    a, b = 1.0 / hi, 1.0 / lo
    g = (np.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(80):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
    return float(1.0 / ((a + b) / 2))


def select_threshold(confidence: np.ndarray, correct: np.ndarray, target_precision: float) -> float:
    """Lowest confidence threshold whose auto-routed set (conf >= t) reaches the target precision.

    Lowest threshold == maximum auto-routed coverage. Returns +inf if no threshold reaches the target
    (everything goes to a human).
    """
    conf = np.asarray(confidence, dtype=np.float64)
    ok = np.asarray(correct, dtype=np.float64)
    order = np.argsort(-conf, kind="stable")
    conf_sorted, ok_sorted = conf[order], ok[order]
    precision_at_k = np.cumsum(ok_sorted) / np.arange(1, len(ok_sorted) + 1)
    # Only cut between distinct confidence values so ties are routed together.
    last_of_tie = np.r_[conf_sorted[1:] != conf_sorted[:-1], True]
    valid = np.flatnonzero(last_of_tie & (precision_at_k >= target_precision))
    if len(valid) == 0:
        return float("inf")
    return float(conf_sorted[valid.max()])


def routing_report(confidence: np.ndarray, correct: np.ndarray, threshold: float) -> dict:
    conf = np.asarray(confidence, dtype=np.float64)
    ok = np.asarray(correct, dtype=bool)
    auto = conf >= threshold
    n_auto = int(auto.sum())
    return {
        "threshold": threshold,
        "n": len(conf),
        "n_auto_routed": n_auto,
        "n_to_human": len(conf) - n_auto,
        "auto_routed_share": n_auto / len(conf),
        "auto_routed_precision": float(ok[auto].mean()) if n_auto else None,
        "auto_routed_errors": int((~ok[auto]).sum()),
        "human_queue_model_accuracy": float(ok[~auto].mean()) if n_auto < len(conf) else None,
    }
