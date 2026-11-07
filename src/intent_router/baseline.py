"""Rung (a): TF-IDF + multinomial logistic regression, tuned on validation (CPU only)."""

from __future__ import annotations

import itertools
import time
from typing import Any

import numpy as np

from intent_router import config, tracking
from intent_router.data import Splits, load_splits, stratified_subsample
from intent_router.metrics import evaluate_probs
from intent_router.results import build_report, log_report_to_mlflow

GRID = {"features": ["word12", "word12+char25"], "C": [3.0, 10.0, 30.0, 100.0]}


def make_pipeline(features: str, C: float, seed: int = config.SEED):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion, make_pipeline

    word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, lowercase=True)
    if features == "word12":
        vec = word
    elif features == "word12+char25":
        char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)
        vec = FeatureUnion([("word", word), ("char", char)])
    else:
        raise ValueError(features)
    clf = LogisticRegression(C=C, max_iter=3000, random_state=seed)
    return make_pipeline(vec, clf)


def fit_and_score(s: Splits, features: str, C: float, train_idx: np.ndarray | None = None):
    texts, labels = s.train_text, s.train_label
    if train_idx is not None:
        texts, labels = [texts[i] for i in train_idx], labels[train_idx]
    pipe = make_pipeline(features, C)
    t0 = time.perf_counter()
    pipe.fit(texts, labels)
    fit_s = time.perf_counter() - t0

    def logp(x: list[str]) -> np.ndarray:
        # LogisticRegression only knows the classes it saw; scatter into the full 77-way space.
        out = np.full((len(x), len(s.label_names)), -1e4)
        out[:, pipe.classes_] = pipe.predict_log_proba(x)
        return out

    return pipe, logp, fit_s


def run(splits: Splits | None = None) -> dict[str, Any]:
    s = splits or load_splits()
    search = []
    for features, C in itertools.product(GRID["features"], GRID["C"]):
        _, logp, fit_s = fit_and_score(s, features, C)
        val = evaluate_probs(np.exp(logp(s.val_text)), s.val_label, s.label_names)
        row = {"features": features, "C": C, "val_accuracy": val["accuracy"], "val_macro_f1": val["macro_f1"]}
        search.append(row)
        with tracking.run(
            f"tfidf_search_{features}_C{C:g}",
            params={"features": features, "C": C},
            tags={"family": "tfidf_logreg", "stage": "hparam_search"},
        ):
            tracking.log_eval("val", val)
        print(
            f"[tfidf] {features:14s} C={C:<6g} val acc={val['accuracy']:.4f} "
            f"macroF1={val['macro_f1']:.4f} ({fit_s:.0f}s)",
            flush=True,
        )
    best = max(search, key=lambda r: r["val_macro_f1"])
    _, logp, fit_s = fit_and_score(s, best["features"], best["C"])
    params = {"features": best["features"], "C": best["C"], "max_iter": 3000, "selection": "val macro-F1"}
    with tracking.run("tfidf_logreg", params=params, tags={"family": "tfidf_logreg", "stage": "final"}):
        report = build_report(
            "tfidf_logreg",
            logp(s.val_text),
            logp(s.test_text),
            s,
            extra={
                "family": "tfidf_logreg",
                "params": params,
                "grid": search,
                "fit_seconds": fit_s,
                "hardware": "CPU (i7-11800H), sklearn lbfgs",
            },
        )
        log_report_to_mlflow(report)
    print(
        f"[tfidf] best {best} -> test acc={report['test']['accuracy']:.4f} "
        f"macroF1={report['test']['macro_f1']:.4f}"
    )
    return report


def learning_curve(fractions: tuple[float, ...], splits: Splits | None = None) -> list[dict[str, Any]]:
    """Same tuned config, refit on stratified train subsets; val/test fixed."""
    s = splits or load_splits()
    chosen = config.read_json(config.REPORTS_DIR / "models" / "tfidf_logreg.json")["params"]
    rows = []
    for frac in fractions:
        idx = stratified_subsample(s.train_label, frac, config.SEED)
        _, logp, _ = fit_and_score(s, chosen["features"], chosen["C"], idx)
        test = evaluate_probs(np.exp(logp(s.test_text)), s.test_label, s.label_names)
        val = evaluate_probs(np.exp(logp(s.val_text)), s.val_label, s.label_names)
        rows.append(
            {
                "method": "tfidf_logreg",
                "fraction": frac,
                "n_train": len(idx),
                "val_macro_f1": val["macro_f1"],
                "test_accuracy": test["accuracy"],
                "test_macro_f1": test["macro_f1"],
            }
        )
        print(f"[tfidf-lc] frac={frac} n={len(idx)} test acc={test['accuracy']:.4f}", flush=True)
    return rows
