"""Streaming INT8 dynamic quantisation for ONNX graphs whose weights live in an external-data file.

Why not just `onnxruntime.quantization.quantize_dynamic`? On this 16 GB laptop (shared by four jobs, ~3.5 GB
budget each) ORT's quantizer peaked at ~4x the fp32 model size in RAM (it loads the whole model, runs shape
inference on a copy and serialises another). For RoBERTa-large (1.4 GB fp32) that is ~6 GB.

This module rewrites the graph one weight at a time instead, reading each fp32 tensor straight from the
external-data file, so peak RAM is roughly the size of the INT8 output. It emits the same kernels ORT's
dynamic quantiser ends up with after graph fusion:

* MatMul with a constant 2-D weight -> com.microsoft.DynamicQuantizeMatMul
  (weights: symmetric int8, per-tensor or per-output-column scale; activations: uint8, scale computed
  at run time per call);
* Gather on a large constant table (embeddings) -> Gather on int8 table + DequantizeLinear;
* everything else (Gemm classifier head, LayerNorm, biases) stays fp32.

`optimize.py` checks it against ORT's own quantiser on the compact model, where both fit in memory.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

COM_MS = "com.microsoft"


def symmetric_int8(w: np.ndarray, per_column: bool) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric int8 in [-127, 127]; per_column -> one scale per output column of a [K, N] weight."""
    absmax = np.abs(w).max(axis=0) if per_column else np.abs(w).max()
    scale = np.maximum(np.asarray(absmax, dtype=np.float32) / 127.0, np.float32(1e-12))
    q = np.clip(np.rint(w / scale), -127, 127).astype(np.int8)
    return q, scale.astype(np.float32)


def _load_array(t, base_dir: Path) -> np.ndarray:
    from onnx import TensorProto, helper, numpy_helper

    if t.data_location != TensorProto.EXTERNAL:
        return numpy_helper.to_array(t)
    info = {e.key: e.value for e in t.external_data}
    dtype = np.dtype(helper.tensor_dtype_to_np_dtype(t.data_type))
    count = int(info["length"]) // dtype.itemsize
    arr = np.fromfile(
        base_dir / info["location"], dtype=dtype, count=count, offset=int(info.get("offset", 0))
    )
    return arr.reshape(tuple(t.dims))


def quantize_streaming(
    src: str | Path, dst: str | Path, per_channel: bool = False, min_gather_elems: int = 65536
) -> dict[str, Any]:
    import onnx
    from onnx import helper, numpy_helper

    src, dst = Path(src), Path(dst)
    model = onnx.load(str(src), load_external_data=False)
    g = model.graph
    inits = {t.name: t for t in g.initializer}
    consumers = Counter(i for n in g.node for i in n.input)
    new_nodes, new_inits, used_fp32 = [], [], set()
    stats = {"matmul_quantized": 0, "gather_quantized": 0, "fp32_params": 0, "int8_params": 0}

    def add_q(name: str, w: np.ndarray, per_col: bool) -> tuple[str, str, str]:
        q, scale = symmetric_int8(w, per_col)
        zp = np.zeros(scale.shape, dtype=np.int8)
        names = (f"{name}_int8", f"{name}_scale", f"{name}_zp")
        for arr, nm in zip((q, scale, zp), names, strict=True):
            new_inits.append(numpy_helper.from_array(arr, nm))
        stats["int8_params"] += q.size
        return names

    for n in g.node:
        w_name = n.input[1] if n.op_type == "MatMul" and len(n.input) == 2 else None
        if w_name in inits and len(inits[w_name].dims) == 2 and consumers[w_name] == 1:
            qn, sn, zn = add_q(w_name, _load_array(inits[w_name], src.parent), per_channel)
            new_nodes.append(
                helper.make_node(
                    "DynamicQuantizeMatMul",
                    [n.input[0], qn, sn, zn],
                    list(n.output),
                    name=n.name,
                    domain=COM_MS,
                )
            )
            stats["matmul_quantized"] += 1
            continue
        t_name = n.input[0] if n.op_type == "Gather" else None
        if (
            t_name in inits
            and len(inits[t_name].dims) == 2
            and int(np.prod(inits[t_name].dims)) >= min_gather_elems
            and consumers[t_name] == 1
        ):
            qn, sn, zn = add_q(t_name, _load_array(inits[t_name], src.parent), per_col=False)
            tmp = f"{n.output[0]}_int8"
            new_nodes.append(helper.make_node("Gather", [qn, n.input[1]], [tmp], name=n.name, axis=0))
            new_nodes.append(helper.make_node("DequantizeLinear", [tmp, sn, zn], list(n.output)))
            stats["gather_quantized"] += 1
            continue
        new_nodes.append(n)
        used_fp32.update(i for i in n.input if i in inits)

    for name in sorted(used_fp32):
        arr = _load_array(inits[name], src.parent)
        new_inits.append(numpy_helper.from_array(arr, name))
        stats["fp32_params"] += arr.size

    graph = helper.make_graph(
        new_nodes, g.name, list(g.input), list(g.output), initializer=new_inits, value_info=list(g.value_info)
    )
    opsets = [o for o in model.opset_import if o.domain != COM_MS] + [helper.make_opsetid(COM_MS, 1)]
    out = helper.make_model(graph, opset_imports=opsets, producer_name="intent_router.quantize")
    out.ir_version = model.ir_version
    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(out, str(dst))
    stats["per_channel"] = per_channel
    return stats
