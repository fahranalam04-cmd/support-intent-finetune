"""Pick the best model on validation macro-F1 and assemble the model-ladder table."""

from __future__ import annotations

from typing import Any

from intent_router import config

# run name -> (pipeline preset, display label). Order = order of the ladder.
LADDER = {
    "tfidf_logreg": (None, "TF-IDF + LogReg"),
    "qwen2.5-1.5b-instruct_zeroshot": (None, "Qwen2.5-1.5B zero-shot"),
    "full_ft_distilroberta-base": ("full-distilroberta", "DistilRoBERTa full FT"),
    "lora_distilroberta-base": ("lora-distilroberta", "DistilRoBERTa LoRA"),
    "lora_roberta-large": ("lora-roberta-large", "RoBERTa-large LoRA"),
}


def load_ladder() -> list[dict[str, Any]]:
    rows = []
    for run, (preset, label) in LADDER.items():
        path = config.REPORTS_DIR / "models" / f"{run}.json"
        if not path.exists():
            continue
        r = config.read_json(path)
        p = r.get("params", {})
        rows.append(
            {
                "run_name": run,
                "label": label,
                "preset": preset,
                "family": r.get("family"),
                "val_accuracy": r["val"]["accuracy"],
                "val_macro_f1": r["val"]["macro_f1"],
                "test_n": r["test"]["n"],
                "test_accuracy": r["test"]["accuracy"],
                "test_macro_f1": r["test"]["macro_f1"],
                "test_ece": r["test"]["ece"],
                "test_ece_after_temperature": r["test"]["ece_after_temperature"],
                "temperature": r["temperature"],
                "trainable_params": p.get("trainable_params"),
                "base_params": p.get("base_params"),
                "trainable_share_pct": p.get("trainable_share_pct"),
                "train_wall_seconds": r.get("train_wall_seconds"),
                "peak_vram_allocated_gb": r.get("peak_vram_allocated_gb", r.get("peak_vram_gb")),
                "test_scope": r.get("test_scope", "full test set"),
            }
        )
    return rows


def select_best() -> dict[str, Any]:
    rows = load_ladder()
    best = max(rows, key=lambda r: r["val_macro_f1"])
    base = next(r for r in rows if r["run_name"] == "tfidf_logreg")
    out = {
        "criterion": "highest validation macro-F1 (test never used for selection)",
        "best_run": best["run_name"],
        "best_preset": best["preset"],
        "val_macro_f1": {r["run_name"]: r["val_macro_f1"] for r in rows},
    }
    config.write_json(config.REPORTS_DIR / "selection.json", out)
    ladder = {
        "baseline": "tfidf_logreg",
        "rows": rows,
        "best_vs_baseline_test": {
            "accuracy_gain_pts": 100 * (best["test_accuracy"] - base["test_accuracy"]),
            "macro_f1_gain_pts": 100 * (best["test_macro_f1"] - base["test_macro_f1"]),
            "error_rate_reduction_pct": 100 * (1 - (1 - best["test_accuracy"]) / (1 - base["test_accuracy"])),
        },
    }
    config.write_json(config.REPORTS_DIR / "model_ladder.json", ladder)
    print(f"[select] best on val: {best['run_name']} (val macro-F1 {best['val_macro_f1']:.4f})")
    return out
