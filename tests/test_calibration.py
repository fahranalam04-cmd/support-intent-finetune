import math

import numpy as np
import pytest

from intent_router.calibration import fit_temperature, routing_report, select_threshold
from intent_router.metrics import nll, softmax


@pytest.mark.parametrize("t_true", [0.5, 1.0, 2.5])
def test_fit_temperature_recovers_generating_temperature(t_true):
    rng = np.random.default_rng(0)
    z = rng.normal(0, 3, size=(6000, 10))
    p = softmax(z, t_true)
    y = np.array([rng.choice(10, p=row) for row in p])
    t_hat = fit_temperature(z, y)
    assert t_hat == pytest.approx(t_true, rel=0.1)


def test_fitted_temperature_does_not_increase_nll():
    rng = np.random.default_rng(1)
    z = rng.normal(0, 4, size=(500, 5))
    y = rng.integers(0, 5, 500)  # labels unrelated to logits: model is overconfident -> T > 1
    t = fit_temperature(z, y)
    assert t > 1
    assert nll(softmax(z, t), y) <= nll(softmax(z), y)


def test_select_threshold_max_coverage_at_target():
    conf = np.array([0.99, 0.95, 0.90, 0.80, 0.70, 0.60])
    correct = np.array([1, 1, 1, 0, 1, 0], dtype=bool)
    # top-3 are 100% precise; adding the 0.80 error drops precision to 0.75
    assert select_threshold(conf, correct, 1.0) == pytest.approx(0.90)
    # 4 of top-5 correct = 0.8 precision -> threshold 0.70 is the lowest reaching 0.8
    assert select_threshold(conf, correct, 0.8) == pytest.approx(0.70)


def test_select_threshold_unreachable_returns_inf():
    assert math.isinf(select_threshold(np.array([0.9, 0.8]), np.array([False, False]), 0.5))


def test_select_threshold_keeps_ties_together():
    conf = np.array([0.9, 0.9, 0.5])
    correct = np.array([True, False, True])
    # cutting between the two 0.9s is impossible, so precision 1.0 is unreachable
    assert math.isinf(select_threshold(conf, correct, 1.0))
    assert select_threshold(conf, correct, 0.5) == pytest.approx(0.5)


def test_routing_report_counts():
    r = routing_report(np.array([0.99, 0.5, 0.97, 0.2]), np.array([True, True, False, False]), 0.95)
    assert r["n_auto_routed"] == 2 and r["n_to_human"] == 2
    assert r["auto_routed_share"] == 0.5
    assert r["auto_routed_precision"] == 0.5 and r["auto_routed_errors"] == 1
    assert r["human_queue_model_accuracy"] == 0.5
