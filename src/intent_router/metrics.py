"""Evaluation metrics shared by every model (numpy only, so they are cheap to unit-test)."""

from __future__ import annotations

import itertools
from collections.abc import Sequence

import numpy as np


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm


def per_class_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    cm = confusion_matrix(y_true, y_pred, n_classes)
    tp = np.diag(cm).astype(np.float64)
    pred_pos = cm.sum(axis=0)
    true_pos = cm.sum(axis=1)
    precision = np.divide(tp, pred_pos, out=np.zeros_like(tp), where=pred_pos > 0)
    recall = np.divide(tp, true_pos, out=np.zeros_like(tp), where=true_pos > 0)
    denom = precision + recall
    return np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    """Unweighted mean of per-class F1 over classes present in y_true (sklearn's default behaviour
    when every class appears in y_true, which holds for all Banking77 splits)."""
    present = np.unique(np.concatenate([np.asarray(y_true), np.asarray(y_pred)]))
    return float(per_class_f1(y_true, y_pred, n_classes)[present].mean())


def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    """Top-label ECE with equal-width confidence bins (Guo et al., 2017)."""
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == np.asarray(y_true)).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in itertools.pairwise(edges):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def nll(probs: np.ndarray, y_true: np.ndarray) -> float:
    p = probs[np.arange(len(y_true)), np.asarray(y_true)]
    return float(-np.log(np.clip(p, 1e-12, None)).mean())


def evaluate_probs(probs: np.ndarray, y_true: np.ndarray, label_names: Sequence[str]) -> dict:
    """The one metric bundle every model in the ladder is scored with."""
    n = len(label_names)
    y_pred = probs.argmax(axis=1)
    f1 = per_class_f1(y_true, y_pred, n)
    return {
        "n": len(y_true),
        "accuracy": float((y_pred == y_true).mean()),
        "macro_f1": macro_f1(y_true, y_pred, n),
        "ece": expected_calibration_error(probs, y_true),
        "nll": nll(probs, y_true),
        "per_class_f1": {label_names[i]: float(f1[i]) for i in range(n)},
    }


def top_confused_pairs(
    y_true: np.ndarray, y_pred: np.ndarray, label_names: Sequence[str], k: int = 10
) -> list[dict]:
    """Most frequent (true -> predicted) off-diagonal confusions."""
    cm = confusion_matrix(y_true, y_pred, len(label_names))
    np.fill_diagonal(cm, 0)
    flat = np.argsort(cm, axis=None)[::-1][:k]
    out = []
    for f in flat:
        i, j = np.unravel_index(f, cm.shape)
        if cm[i, j] == 0:
            break
        out.append({"true": label_names[i], "predicted": label_names[j], "count": int(cm[i, j])})
    return out
