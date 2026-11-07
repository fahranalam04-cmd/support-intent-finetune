"""ONNX Runtime predictor used by the API, the benchmark and the MLflow pyfunc (no torch needed).

A serving bundle is a directory with:
    model.onnx        inputs input_ids / attention_mask (int64, [batch, seq]) -> logits [batch, n_intents]
    tokenizer.json    Hugging Face `tokenizers` file
    labels.json       list of intent names, index-aligned with the logits
    calibration.json  {"temperature": T, "threshold": t, ...}
    bundle.json       optional metadata (source run, max_len, ...)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Prediction:
    intent: str
    confidence: float
    auto_route: bool
    top: list[tuple[str, float]]


def _softmax(z: np.ndarray, temperature: float) -> np.ndarray:
    z = z.astype(np.float64) / temperature
    z -= z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class OnnxIntentPredictor:
    def __init__(self, bundle_dir: str | Path, model_file: str = "model.onnx", threads: int = 4) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        d = Path(bundle_dir)
        self.labels: list[str] = json.loads((d / "labels.json").read_text(encoding="utf-8"))
        cal = json.loads((d / "calibration.json").read_text(encoding="utf-8"))
        self.temperature = float(cal["temperature"])
        # A threshold of +inf (no cut-off reached the target precision on val) means "never auto-route";
        # store it as a finite value > 1 so it stays JSON-serialisable.
        self.threshold = min(float(cal["threshold"]), 1.01)
        meta_path = d / "bundle.json"
        self.meta: dict = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        self.max_len = int(self.meta.get("max_len", 128))
        self.version = str(self.meta.get("version", "unversioned"))

        self.tokenizer = Tokenizer.from_file(str(d / "tokenizer.json"))
        self.tokenizer.enable_truncation(self.max_len)
        pad_id = self.tokenizer.token_to_id(self.meta.get("pad_token", "<pad>"))
        self.pad_id = int(pad_id) if pad_id is not None else 0
        self.tokenizer.no_padding()

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(d / model_file), so, providers=["CPUExecutionProvider"])

    def encode(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        encs = self.tokenizer.encode_batch(texts)
        L = max(len(e.ids) for e in encs)
        ids = np.full((len(encs), L), self.pad_id, dtype=np.int64)
        att = np.zeros((len(encs), L), dtype=np.int64)
        for i, e in enumerate(encs):
            ids[i, : len(e.ids)] = e.ids
            att[i, : len(e.ids)] = 1
        return ids, att

    def logits(self, texts: list[str]) -> np.ndarray:
        ids, att = self.encode(texts)
        return self.session.run(["logits"], {"input_ids": ids, "attention_mask": att})[0]

    def probabilities(self, texts: list[str]) -> np.ndarray:
        return _softmax(self.logits(texts), self.temperature)

    def predict(self, texts: list[str], top_k: int = 3) -> list[Prediction]:
        probs = self.probabilities(texts)
        k = min(top_k, probs.shape[1])
        out = []
        for p in probs:
            top_idx = np.argsort(-p)[:k]
            conf = float(p[top_idx[0]])
            out.append(
                Prediction(
                    intent=self.labels[top_idx[0]],
                    confidence=conf,
                    auto_route=conf >= self.threshold,
                    top=[(self.labels[i], float(p[i])) for i in top_idx],
                )
            )
        return out
