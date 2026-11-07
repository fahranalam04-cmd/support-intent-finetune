"""Download Banking77, de-duplicate, carve a stratified validation split, and guard against leakage.

Split policy
------------
* The official 3,080-row test set is kept untouched (it is only scored once per model).
* Exact duplicates (after lower-casing / whitespace normalisation) inside train are dropped, and any train
  row whose normalised text also appears in test is dropped, so no test message is seen in training.
* Validation = a seeded, per-class stratified 10% of the cleaned train set. It is used for early stopping,
  hyper-parameter / model selection, temperature scaling and the routing threshold.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from intent_router import config

_WS = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Normalisation used only for duplicate / leakage detection (models see the raw text)."""
    return _WS.sub(" ", text.strip().lower())


def stratified_split(labels: Sequence[int], val_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-class shuffled split. Every class with >= 2 rows gets at least one validation row.

    Returns sorted (train_idx, val_idx) positional indices that partition range(len(labels)).
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be in (0, 1)")
    y = np.asarray(labels)
    rng = np.random.default_rng(seed)
    train_idx: list[np.ndarray] = []
    val_idx: list[np.ndarray] = []
    for cls in np.unique(y):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        n_val = round(len(idx) * val_fraction)
        n_val = min(max(n_val, 1 if len(idx) >= 2 else 0), len(idx) - 1)
        val_idx.append(idx[:n_val])
        train_idx.append(idx[n_val:])
    return np.sort(np.concatenate(train_idx)), np.sort(np.concatenate(val_idx))


def stratified_subsample(labels: Sequence[int], fraction: float, seed: int) -> np.ndarray:
    """Seeded per-class subsample (>= 1 row per class) for the low-data learning curve."""
    if fraction >= 1.0:
        return np.arange(len(labels))
    y = np.asarray(labels)
    rng = np.random.default_rng(seed)
    keep: list[np.ndarray] = []
    for cls in np.unique(y):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        keep.append(idx[: max(1, round(len(idx) * fraction))])
    return np.sort(np.concatenate(keep))


def find_overlap(a: Sequence[str], b: Sequence[str]) -> set[str]:
    """Normalised texts present in both collections."""
    return {normalize_text(t) for t in a} & {normalize_text(t) for t in b}


@dataclass
class Splits:
    train_text: list[str]
    train_label: np.ndarray
    val_text: list[str]
    val_label: np.ndarray
    test_text: list[str]
    test_label: np.ndarray
    label_names: list[str]

    def split(self, name: str) -> tuple[list[str], np.ndarray]:
        return getattr(self, f"{name}_text"), getattr(self, f"{name}_label")


def assert_no_leakage(s: Splits) -> None:
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        ov = find_overlap(s.split(a)[0], s.split(b)[0])
        if ov:
            raise AssertionError(f"{len(ov)} normalised texts shared between {a} and {b}")


def _download_raw(raw_dir: Path) -> dict[str, Path]:
    from huggingface_hub import hf_hub_download

    out = {}
    for split in ("train", "test"):
        out[split] = Path(
            hf_hub_download(
                config.DATASET_ID,
                f"data/{split}-00000-of-00001.parquet",
                repo_type="dataset",
                revision=config.DATASET_REVISION,
                local_dir=raw_dir,
            )
        )
    return out


def prepare(data_dir: Path = config.DATA_DIR, seed: int = config.SEED) -> dict:
    """Download, clean, split and write parquet files + a JSON summary. Idempotent."""
    import pandas as pd
    import pyarrow.parquet as pq

    paths = _download_raw(data_dir / "raw")
    meta = json.loads(pq.read_schema(paths["train"]).metadata[b"huggingface"])
    label_names: list[str] = meta["info"]["features"]["label"]["names"]
    train = pd.read_parquet(paths["train"])
    test = pd.read_parquet(paths["test"])
    raw_counts = {"train": len(train), "test": len(test)}

    train["norm"] = train.text.map(normalize_text)
    test_norm = set(test.text.map(normalize_text))
    dup_within_train = int(train.norm.duplicated().sum())
    train = train[~train.norm.duplicated()]
    overlap_rows = int(train.norm.isin(test_norm).sum())
    train = train[~train.norm.isin(test_norm)].reset_index(drop=True)

    tr_idx, va_idx = stratified_split(train.label.to_numpy(), config.VAL_FRACTION, seed)
    out = {"train": train.iloc[tr_idx], "val": train.iloc[va_idx], "test": test}
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, df in out.items():
        df[["text", "label"]].reset_index(drop=True).to_parquet(data_dir / f"{name}.parquet", index=False)
    config.write_json(data_dir / "labels.json", label_names)

    s = load_splits(data_dir)
    assert_no_leakage(s)
    test_dups_within = int(test.text.map(normalize_text).duplicated().sum())
    per_class_train = np.bincount(s.train_label, minlength=len(label_names))
    summary = {
        "source": config.DATASET_URL,
        "revision": config.DATASET_REVISION,
        "license": config.DATASET_LICENSE,
        "n_labels": len(label_names),
        "raw_rows": raw_counts,
        "removed_train_exact_duplicates": dup_within_train,
        "removed_train_rows_overlapping_test": overlap_rows,
        "test_exact_duplicates_kept": test_dups_within,
        "rows": {"train": len(s.train_text), "val": len(s.val_text), "test": len(s.test_text)},
        "train_rows_per_class": {"min": int(per_class_train.min()), "max": int(per_class_train.max())},
        "test_rows_per_class": int(np.bincount(s.test_label).min()),
        "val_fraction": config.VAL_FRACTION,
        "seed": seed,
        "leakage_check": "no normalised text shared between train/val/test",
    }
    config.write_json(config.REPORTS_DIR / "data_summary.json", summary)
    return summary


def load_splits(data_dir: Path = config.DATA_DIR) -> Splits:
    import pyarrow.parquet as pq

    def _read(name: str) -> tuple[list[str], np.ndarray]:
        t = pq.read_table(data_dir / f"{name}.parquet")
        return t.column("text").to_pylist(), np.asarray(t.column("label").to_pylist(), dtype=np.int64)

    tr, va, te = _read("train"), _read("val"), _read("test")
    labels = json.loads((data_dir / "labels.json").read_text(encoding="utf-8"))
    return Splits(*tr, *va, *te, label_names=labels)


def humanize_label(name: str) -> str:
    """'card_payment_fee_charged' -> 'card payment fee charged' (used in LLM prompts)."""
    return name.replace("_", " ").replace("?", "").strip().lower()
