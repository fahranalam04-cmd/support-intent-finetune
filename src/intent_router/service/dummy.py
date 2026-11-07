"""Build a tiny, deterministic serving bundle (3 intents, hand-written ONNX graph + word-level tokenizer).

Used by the API tests and the Docker smoke test in CI, so neither needs torch or a model download.

    python -m intent_router.service.dummy ./dummy_bundle
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

LABELS = ["lost_or_stolen_card", "pending_transfer", "change_pin"]
VOCAB_BY_LABEL = {
    0: ["lost", "stolen", "card", "missing"],
    1: ["transfer", "pending", "arrived", "sent"],
    2: ["pin", "change", "reset", "code"],
}
STRENGTH = 4.0  # per keyword logit; unknown words add nothing


def build_tokenizer(path: Path) -> dict[str, int]:
    from tokenizers import Tokenizer, normalizers, pre_tokenizers
    from tokenizers.models import WordLevel

    vocab = {"<pad>": 0, "<unk>": 1}
    for words in VOCAB_BY_LABEL.values():
        for w in words:
            vocab[w] = len(vocab)
    tok = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tok.normalizer = normalizers.Lowercase()
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(path))
    return vocab


def build_onnx(path: Path, vocab: dict[str, int]) -> None:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    n_cls = len(LABELS)
    emb = np.zeros((len(vocab), n_cls), dtype=np.float32)
    for cls, words in VOCAB_BY_LABEL.items():
        for w in words:
            emb[vocab[w], cls] = STRENGTH
    inits = [
        numpy_helper.from_array(emb, "E"),
        numpy_helper.from_array(np.eye(n_cls, dtype=np.float32), "W"),
        numpy_helper.from_array(np.zeros(n_cls, dtype=np.float32), "b"),
        numpy_helper.from_array(np.array([-1], dtype=np.int64), "ax_last"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "ax_seq"),
    ]
    nodes = [
        helper.make_node("Gather", ["E", "input_ids"], ["emb"]),
        helper.make_node("Cast", ["attention_mask"], ["m"], to=TensorProto.FLOAT),
        helper.make_node("Unsqueeze", ["m", "ax_last"], ["m3"]),
        helper.make_node("Mul", ["emb", "m3"], ["masked"]),
        helper.make_node("ReduceSum", ["masked", "ax_seq"], ["summed"], keepdims=0),  # bag-of-words sum
        helper.make_node("MatMul", ["summed", "W"], ["proj"]),
        helper.make_node("Add", ["proj", "b"], ["logits"]),
    ]
    graph = helper.make_graph(
        nodes,
        "dummy_intent",
        [
            helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch", "seq"]),
            helper.make_tensor_value_info("attention_mask", TensorProto.INT64, ["batch", "seq"]),
        ],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", n_cls])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def build_bundle(out_dir: str | Path, threshold: float = 0.9, temperature: float = 1.0) -> Path:
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    vocab = build_tokenizer(d / "tokenizer.json")
    build_onnx(d / "model.onnx", vocab)
    (d / "labels.json").write_text(json.dumps(LABELS), encoding="utf-8")
    (d / "calibration.json").write_text(
        json.dumps({"temperature": temperature, "threshold": threshold}), encoding="utf-8"
    )
    (d / "bundle.json").write_text(
        json.dumps({"version": "dummy-test-bundle", "max_len": 32, "pad_token": "<pad>"}), encoding="utf-8"
    )
    return d


if __name__ == "__main__":
    print(build_bundle(sys.argv[1] if len(sys.argv) > 1 else "dummy_bundle"))
