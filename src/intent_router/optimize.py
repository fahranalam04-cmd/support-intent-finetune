"""Optimisation: export to ONNX, INT8 dynamic quantisation, CPU benchmark, serving bundle.

Export uses the torch.export-based ONNX exporter with weights in an external-data file (peak RAM ~ the
PyTorch model itself). INT8 uses `quantize.quantize_streaming` (see that module for why); for models small
enough, onnxruntime's own `quantize_dynamic` is run on a TorchScript export as a reference implementation
and both are reported side by side.

Benchmark protocol (CPU only, CUDA hidden):
* end-to-end latency per message = tokenisation + inference, batch 1, after 20 warm-up calls,
  measured on a fixed random sample (seed 42) of `N_LATENCY` test messages; p50 / p95 / mean, plus
  batch-1 throughput (1 / mean);
* accuracy / macro-F1 on the full 3,080-row test set at batch 1 (exactly how the API serves);
* reference = the same checkpoint in PyTorch fp32 eager on the same CPU / thread count.
"""

from __future__ import annotations

import gc
import os
import platform
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np

from intent_router import config, tracking
from intent_router.calibration import fit_temperature, routing_report, select_threshold
from intent_router.data import Splits, load_splits
from intent_router.metrics import evaluate_probs, softmax
from intent_router.quantize import quantize_streaming

THREADS = 4
N_LATENCY = 500
N_WARMUP = 20


def cpu_name() -> str:
    if platform.system() == "Windows":
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as k:
            return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def peak_rss_gb() -> float:
    import psutil

    mi = psutil.Process().memory_info()
    return getattr(mi, "peak_wset", mi.rss) / 1e9


def load_torch_model(run_name: str):
    """fp32 CPU model for a run; LoRA adapters are merged into the base weights."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from intent_router.train_encoder import REVISIONS

    rep = config.read_json(config.REPORTS_DIR / "models" / f"{run_name}.json")
    p = rep["params"]
    ckpt = Path(rep["checkpoint"])
    tok = AutoTokenizer.from_pretrained(ckpt)
    if p["method"] == "lora":
        from peft import PeftModel

        labels = load_splits().label_names
        base = AutoModelForSequenceClassification.from_pretrained(
            p["model_id"],
            revision=REVISIONS[p["model_id"]],
            num_labels=len(labels),
            id2label=dict(enumerate(labels)),
            label2id={n: i for i, n in enumerate(labels)},
            dtype=torch.float32,
            attn_implementation="eager",
        )
        model = PeftModel.from_pretrained(base, ckpt).merge_and_unload()
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            ckpt, dtype=torch.float32, attn_implementation="eager"
        )
    return model.eval(), tok, int(p["max_len"])


def _wrapper(model):
    import torch

    class Wrapper(torch.nn.Module):
        def __init__(self, m) -> None:
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask):
            return self.m(input_ids=input_ids, attention_mask=attention_mask).logits

    return Wrapper(model).eval()


def _example(tok):
    return tok(
        ["how do i activate my new card", "my transfer has not arrived yet, what should i do?"],
        padding=True,
        return_tensors="pt",
    )


def export_onnx(model, tok, out_path: Path) -> None:
    """torch.export-based exporter; weights streamed to `<out_path>.data`."""
    import torch

    enc = _example(tok)
    batch, seq = torch.export.Dim("batch", min=1, max=1024), torch.export.Dim("seq", min=2, max=512)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            _wrapper(model),
            (enc["input_ids"], enc["attention_mask"]),
            str(out_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_shapes={"input_ids": {0: batch, 1: seq}, "attention_mask": {0: batch, 1: seq}},
            dynamo=True,
            external_data=True,
            optimize=True,
        )


def export_onnx_legacy(model, tok, out_path: Path) -> None:
    """TorchScript exporter: only used to feed onnxruntime's reference quantiser."""
    import torch

    enc = _example(tok)
    with torch.no_grad():
        torch.onnx.export(
            _wrapper(model),
            (enc["input_ids"], enc["attention_mask"]),
            str(out_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
                "logits": {0: "batch"},
            },
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )


def ort_quantize(in_path: Path, out_path: Path, per_channel: bool) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(in_path), str(out_path), weight_type=QuantType.QInt8, per_channel=per_channel)


def file_mb(path: Path) -> float:
    extra = Path(str(path) + ".data")
    return (path.stat().st_size + (extra.stat().st_size if extra.exists() else 0)) / 1e6


def latency(fn, texts: list[str]) -> dict[str, float]:
    sample = [texts[i] for i in np.random.default_rng(config.SEED).permutation(len(texts))[:N_LATENCY]]
    for t in sample[:N_WARMUP]:
        fn([t])
    ms = []
    for t in sample:
        t0 = time.perf_counter()
        fn([t])
        ms.append((time.perf_counter() - t0) * 1e3)
    a = np.array(ms)
    return {
        "latency_ms_p50": float(np.percentile(a, 50)),
        "latency_ms_p95": float(np.percentile(a, 95)),
        "latency_ms_mean": float(a.mean()),
        "throughput_msgs_per_s_batch1": float(1e3 / a.mean()),
        "n_latency_msgs": len(a),
    }


def logits_batch1(fn, texts: list[str]) -> np.ndarray:
    return np.concatenate([fn([t]) for t in texts])


def _torch_fn(model, tok, max_len: int):
    import torch

    def fn(texts: list[str]) -> np.ndarray:
        enc = tok(texts, truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        with torch.no_grad():
            return model(**enc).logits.numpy()

    return fn


def _metrics(logits: np.ndarray, y: np.ndarray, s: Splits, ref_pred: np.ndarray | None) -> dict[str, Any]:
    m = evaluate_probs(softmax(logits), y, s.label_names)
    out = {"test_accuracy": m["accuracy"], "test_macro_f1": m["macro_f1"]}
    if ref_pred is not None:
        out["prediction_agreement_with_pytorch"] = float((logits.argmax(1) == ref_pred).mean())
    return out


def write_bundle(dst: Path, src_dir: Path, model_file: str, calibration: dict, meta: dict) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_dir / model_file, dst / "model.onnx")
    for f in ("tokenizer.json", "labels.json"):
        shutil.copy2(src_dir / f, dst / f)
    config.write_json(dst / "calibration.json", calibration)
    config.write_json(dst / "bundle.json", meta)


def optimize_run(run_name: str, s: Splits, calibrate_for_serving: bool) -> dict[str, Any]:
    import torch

    from intent_router.service.predictor import OnnxIntentPredictor

    torch.set_num_threads(THREADS)
    out_dir = config.ONNX_DIR / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    model, tok, max_len = load_torch_model(run_name)
    n_params = sum(p.numel() for p in model.parameters())
    tok.backend_tokenizer.save(str(out_dir / "tokenizer.json"))
    config.write_json(out_dir / "labels.json", s.label_names)
    rep = config.read_json(config.REPORTS_DIR / "models" / f"{run_name}.json")
    config.write_json(out_dir / "calibration.json", {"temperature": rep["temperature"], "threshold": 1.0})
    config.write_json(
        out_dir / "bundle.json",
        {"source_run": run_name, "max_len": max_len, "pad_token": tok.pad_token, "version": run_name},
    )

    mem = {"after_load": peak_rss_gb()}
    # --- PyTorch fp32 reference on CPU
    tfn = _torch_fn(model, tok, max_len)
    rows: dict[str, dict[str, Any]] = {}
    t_lat = latency(tfn, s.test_text)
    t_logits = np.concatenate([tfn(s.test_text[i : i + 64]) for i in range(0, len(s.test_text), 64)])
    ref_pred = t_logits.argmax(1)
    rows["pytorch_fp32"] = {
        **t_lat,
        **_metrics(t_logits, s.test_label, s, None),
        "size_mb": 4 * n_params / 1e6,
        "note": "eager PyTorch (LoRA merged); size = fp32 weights; accuracy at batch 64",
    }
    print(f"[optimize] {run_name} pytorch fp32: {rows['pytorch_fp32']}", flush=True)

    # --- export (torch.export -> ONNX, external weights)
    fp32 = out_dir / "model_fp32.onnx"
    export_onnx(model, tok, fp32)
    mem["after_export"] = peak_rss_gb()
    # --- reference: onnxruntime's own quantiser on a TorchScript export (only where it fits in RAM)
    ref_int8 = out_dir / "reference_int8_ort.onnx"
    if n_params < 150e6:
        legacy = out_dir / "reference_fp32_torchscript.onnx"
        export_onnx_legacy(model, tok, legacy)
        ort_quantize(legacy, ref_int8, per_channel=False)
        legacy.unlink()
    del model, tfn
    gc.collect()

    # --- INT8 (streaming quantiser): per-tensor vs per-column weight scales, chosen on val macro-F1
    val_choice, qstats = {}, {}
    for pc in (False, True):
        q = out_dir / f"model_int8{'_pc' if pc else ''}.onnx"
        qstats[f"per_channel={pc}"] = quantize_streaming(fp32, q, per_channel=pc)
        pred = OnnxIntentPredictor(out_dir, model_file=q.name, threads=THREADS)
        vl = logits_batch1(pred.logits, s.val_text)
        val_choice[f"per_channel={pc}"] = evaluate_probs(softmax(vl), s.val_label, s.label_names)["macro_f1"]
        del pred
        gc.collect()
    mem["after_quantize"] = peak_rss_gb()
    per_channel = val_choice["per_channel=True"] > val_choice["per_channel=False"]
    int8 = out_dir / "model_int8.onnx"
    if per_channel:
        shutil.move(out_dir / "model_int8_pc.onnx", int8)
    else:
        (out_dir / "model_int8_pc.onnx").unlink()
    print(f"[optimize] int8 val macro-F1 {val_choice} -> per_channel={per_channel}", flush=True)

    serving_cal = None
    variants = [("onnx_fp32", "model_fp32.onnx"), ("onnx_int8", "model_int8.onnx")]
    if ref_int8.exists():
        variants.append(("reference_onnxruntime_int8", ref_int8.name))
    int8_pred = None
    for variant, fname in variants:
        pred = OnnxIntentPredictor(out_dir, model_file=fname, threads=THREADS)
        lat = latency(pred.logits, s.test_text)
        logits = logits_batch1(pred.logits, s.test_text)
        rows[variant] = {
            **lat,
            **_metrics(logits, s.test_label, s, ref_pred),
            "size_mb": file_mb(out_dir / fname),
        }
        if variant == "onnx_fp32":
            rows[variant]["max_abs_logit_diff_vs_pytorch"] = float(np.abs(logits - t_logits).max())
        if variant == "onnx_int8":
            int8_pred = logits.argmax(1)
        if variant == "reference_onnxruntime_int8":
            agree = float((logits.argmax(1) == int8_pred).mean())
            rows[variant]["prediction_agreement_with_streaming_int8"] = agree
            rows[variant]["note"] = "onnxruntime quantize_dynamic on a TorchScript export (reference only)"
        if variant == "onnx_int8" and calibrate_for_serving:
            # the served model is INT8, so its temperature / threshold are re-fitted on its own val logits
            vl = logits_batch1(pred.logits, s.val_text)
            T = fit_temperature(vl, s.val_label)
            pv, pt = softmax(vl, T), softmax(logits, T)
            thr = select_threshold(pv.max(1), pv.argmax(1) == s.val_label, config.TARGET_PRECISION)
            serving_cal = {
                "temperature": T,
                "threshold": thr,
                "target_precision": config.TARGET_PRECISION,
                "fitted_on": "val (1,000 rows), INT8 ONNX logits",
                "test_routing": routing_report(pt.max(1), pt.argmax(1) == s.test_label, thr),
                "test_ece_after_temperature": evaluate_probs(pt, s.test_label, s.label_names)["ece"],
            }
        print(f"[optimize] {run_name} {variant}: {rows[variant]}", flush=True)
        del pred
        gc.collect()

    fp, i8, pt_ = rows["onnx_fp32"], rows["onnx_int8"], rows["pytorch_fp32"]
    summary = {
        "run_name": run_name,
        "params": n_params,
        "int8_per_channel": per_channel,
        "int8_val_macro_f1_choice": val_choice,
        "int8_quantizer": "intent_router.quantize.quantize_streaming",
        "int8_quantizer_stats": qstats[f"per_channel={per_channel}"],
        "variants": rows,
        "int8_vs_pytorch_fp32": {
            "size_reduction_x": pt_["size_mb"] / i8["size_mb"],
            "p50_speedup_x": pt_["latency_ms_p50"] / i8["latency_ms_p50"],
            "accuracy_delta_pts": 100 * (i8["test_accuracy"] - pt_["test_accuracy"]),
            "macro_f1_delta_pts": 100 * (i8["test_macro_f1"] - pt_["test_macro_f1"]),
        },
        "int8_vs_onnx_fp32": {
            "size_reduction_x": fp["size_mb"] / i8["size_mb"],
            "p50_speedup_x": fp["latency_ms_p50"] / i8["latency_ms_p50"],
            "accuracy_delta_pts": 100 * (i8["test_accuracy"] - fp["test_accuracy"]),
            "macro_f1_delta_pts": 100 * (i8["test_macro_f1"] - fp["test_macro_f1"]),
        },
        "serving_calibration": serving_cal,
        "peak_rss_gb": {**mem, "end": peak_rss_gb()},
    }
    if serving_cal is not None:
        write_bundle(
            config.SERVING_DIR,
            out_dir,
            "model_int8.onnx",
            serving_cal,
            {
                "source_run": run_name,
                "max_len": max_len,
                "pad_token": tok.pad_token,
                "version": f"{run_name}-int8",
                "quantization": "onnxruntime dynamic INT8",
                "per_channel": per_channel,
            },
        )
    return summary


def run() -> dict[str, Any]:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU benchmark only
    import onnxruntime as ort
    import torch

    s = load_splits()
    best = config.read_json(config.REPORTS_DIR / "selection.json")["best_run"]
    runs = [best] + [r for r in ("full_ft_distilroberta-base",) if r != best]
    results = [optimize_run(r, s, calibrate_for_serving=(r == best)) for r in runs]
    out = {
        "hardware": {
            "cpu": cpu_name(),
            "intra_op_threads": THREADS,
            "torch_threads": THREADS,
            "os": platform.platform(),
            "onnxruntime": ort.__version__,
            "torch": torch.__version__,
        },
        "protocol": __doc__.split("Benchmark protocol (CPU only, CUDA hidden):")[1].strip(),
        "served_model": best,
        "models": results,
    }
    config.write_json(config.REPORTS_DIR / "onnx_benchmark.json", out)
    import mlflow

    with tracking.run(
        "onnx_int8_optimization",
        params={"models": ",".join(runs), "threads": THREADS},
        tags={"stage": "optimization"},
    ):
        for r in results:
            for v, row in r["variants"].items():
                mlflow.log_metrics(
                    {
                        f"{r['run_name']}.{v}.{k}": float(x)
                        for k, x in row.items()
                        if isinstance(x, int | float)
                    }
                )
        mlflow.log_artifact(str(config.REPORTS_DIR / "onnx_benchmark.json"))
    return out
