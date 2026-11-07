"""The streaming INT8 quantiser must preserve predictions and actually emit INT8 kernels."""

import numpy as np
import onnx
import pytest

from intent_router.quantize import quantize_streaming, symmetric_int8
from intent_router.service.dummy import build_bundle
from intent_router.service.predictor import OnnxIntentPredictor


def test_symmetric_int8_roundtrip_error_is_bounded():
    rng = np.random.default_rng(0)
    w = rng.normal(0, 0.05, size=(64, 32)).astype(np.float32)
    for per_column in (False, True):
        q, scale = symmetric_int8(w, per_column)
        assert q.dtype == np.int8 and q.min() >= -127 and q.max() <= 127
        assert np.abs(q * scale - w).max() <= scale.max() / 2 + 1e-7  # at most half a quantisation step
    assert symmetric_int8(w, True)[1].shape == (32,)


@pytest.mark.parametrize("per_channel", [False, True])
def test_quantized_dummy_model_keeps_predictions(tmp_path, per_channel):
    bundle = build_bundle(tmp_path)
    stats = quantize_streaming(bundle / "model.onnx", bundle / "q.onnx", per_channel, min_gather_elems=1)
    assert stats["matmul_quantized"] == 1 and stats["gather_quantized"] == 1
    ops = {n.op_type for n in onnx.load(str(bundle / "q.onnx")).graph.node}
    assert {"DynamicQuantizeMatMul", "DequantizeLinear"} <= ops and "MatMul" not in ops

    texts = ["lost card", "transfer still pending", "change my pin code", "hello"]
    ref = OnnxIntentPredictor(bundle, threads=1).logits(texts)
    q = OnnxIntentPredictor(bundle, model_file="q.onnx", threads=1).logits(texts)
    np.testing.assert_allclose(q, ref, atol=0.15)
    assert (q.argmax(1)[:3] == ref.argmax(1)[:3]).all()
