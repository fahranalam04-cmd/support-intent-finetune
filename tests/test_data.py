import numpy as np
import pytest

from intent_router.data import (
    Splits,
    assert_no_leakage,
    find_overlap,
    humanize_label,
    normalize_text,
    stratified_split,
    stratified_subsample,
)


def _labels(seed=0):
    rng = np.random.default_rng(seed)
    return np.repeat(np.arange(12), rng.integers(5, 60, 12))


def test_stratified_split_is_a_partition_and_stratified():
    y = _labels()
    tr, va = stratified_split(y, 0.1, seed=42)
    assert len(np.intersect1d(tr, va)) == 0
    assert np.array_equal(np.sort(np.concatenate([tr, va])), np.arange(len(y)))
    for c in np.unique(y):
        n_c = (y == c).sum()
        assert 1 <= (y[va] == c).sum() <= round(0.1 * n_c) + 1  # every class present in val, ~10%


def test_stratified_split_is_deterministic_per_seed():
    y = _labels()
    a, b, c = stratified_split(y, 0.2, 7), stratified_split(y, 0.2, 7), stratified_split(y, 0.2, 8)
    assert np.array_equal(a[1], b[1])
    assert not np.array_equal(a[1], c[1])


def test_stratified_split_rejects_bad_fraction():
    with pytest.raises(ValueError):
        stratified_split([0, 1], 1.0, 0)


def test_stratified_subsample_keeps_every_class():
    y = _labels()
    idx = stratified_subsample(y, 0.1, seed=42)
    assert set(np.unique(y[idx])) == set(np.unique(y))
    assert len(idx) < 0.2 * len(y)
    assert np.array_equal(stratified_subsample(y, 1.0, 0), np.arange(len(y)))


def test_normalize_and_overlap():
    assert normalize_text("  My  CARD\thas not arrived ") == "my card has not arrived"
    assert find_overlap(["Card lost", "pin"], ["card  LOST", "other"]) == {"card lost"}


def test_leakage_guard_raises_on_shared_text():
    y = np.array([0, 1])
    clean = Splits(["a b", "c"], y, ["d", "e"], y, ["f", "g"], y, ["x", "y"])
    assert_no_leakage(clean)
    leaked = Splits(["a b", "c"], y, ["d", "e"], y, ["A  b", "g"], y, ["x", "y"])
    with pytest.raises(AssertionError, match="train and test"):
        assert_no_leakage(leaked)


def test_humanize_label():
    assert humanize_label("reverted_card_payment?") == "reverted card payment"
    assert humanize_label("Refund_not_showing_up") == "refund not showing up"
