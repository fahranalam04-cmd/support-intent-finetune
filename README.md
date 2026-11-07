# support-intent-finetune

Route customer-support messages to one of 77 banking intents: a controlled comparison of a tuned
TF-IDF baseline, a zero-shot LLM, full fine-tuning and LoRA, then calibration, an auto-route/human
threshold, ONNX INT8 optimisation and a FastAPI service.

## The problem

A support desk receives free-text messages ("I still haven't got my new card", "why was I charged a fee
for my transfer?") and must send each to the right queue. Banking77 has 77 fine-grained, often
overlapping intents (e.g. `card_arrival` vs `card_delivery_estimate`), so the questions are:

1. How much does fine-tuning buy over a well-tuned classical model and over a zero-shot LLM?
2. Does LoRA match full fine-tuning while training ~1% of the weights?
3. What share of traffic can be routed automatically at >= 98% precision, with the rest sent to a human?
4. What does INT8 cost in accuracy, and what does it buy in CPU latency and size?

## Results

All rows use the same evaluation code (`src/intent_router/results.py`) on the official Banking77 test
split (**3,080 messages, 40 per intent**). Model choices and hyper-parameters were selected on a
1,000-row stratified validation split; test was scored once per model. One seed (42) per row.

| Model | Trainable params | Val macro-F1 | Test accuracy | Test macro-F1 | Test ECE raw → temp-scaled | Peak VRAM | Train time |
|---|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF (word 1-2 + char 2-5) + LogReg (baseline) | n/a | 90.52 | 91.33 | 91.35 | 4.69 → 1.81 | CPU | 26 s (CPU) |
| Qwen2.5-1.5B-Instruct, zero-shot, label-constrained | 0 | 44.66 | 49.22 | 46.29 | 35.52 → 5.38 | 4.00 GB | none |
| DistilRoBERTa, full fine-tune | 82.2 M (100%) | 91.48 | 91.88 | 91.89 | 1.32 → 1.15 | 2.11 GB | 2.2 min |
| **DistilRoBERTa, LoRA r=16 (selected on val)** | **0.94 M (1.15%)** | **92.86** | **93.73** | **93.72** | 3.60 → 1.15 | **0.99 GB** | 2.9 min |
| RoBERTa-large, LoRA r=16 | 2.70 M (0.76%) | 92.66 | 93.93 | 93.92 | 1.90 → 1.39 | 4.63 GB | 16.6 min |

Sources: `reports/model_ladder.json` (rows), `reports/models/<run>.json` (full detail, per-class F1,
per-epoch history). GPU = RTX 3060 Laptop (6 GB), fp16 AMP, batch 32; VRAM = `torch.cuda.max_memory_allocated`.

What the table says:

- **Fine-tuning vs baseline:** the selected model cuts test errors by 27.7% relative to TF-IDF
  (91.33% → 93.73% accuracy, +2.4 pts; `model_ladder.json: best_vs_baseline_test`). The baseline is
  deliberately strong: character n-grams added ~3 pts of val macro-F1 over word n-grams alone.
- **Zero-shot LLM:** a 1.5B instruct model that only sees the 77 label names gets 49.2%: fine-grained
  intents need labelled data.
- **LoRA vs full fine-tuning (same backbone, same loop, same seed):** LoRA trained 1.15% of the weights,
  used 47% of the VRAM and scored +1.85 pts accuracy. Full FT peaked at epoch 3 and then drifted down on
  val (overfitting ~9K examples); its learning rate was not swept, so this holds for these settings.
- **Bigger backbone:** RoBERTa-large LoRA is +0.2 pts on test but -0.2 pts on val, at 4.7x the VRAM and
  5.7x the training time. Selection is on val, so the DistilRoBERTa LoRA model is the one served; the
  difference is inside single-seed noise either way.

### Figures

![Model ladder](reports/figures/model_ladder.png)

![Learning curve](reports/figures/learning_curve.png)

![Latency vs accuracy](reports/figures/latency_vs_accuracy.png)

### Low-data learning curve (`reports/learning_curve.json`)

Stratified subsets of train; val and the full test set fixed. Test macro-F1 (accuracy in the JSON):

| Labelled training messages | 899 (10%) | 2,246 (25%) | 4,495 (50%) | 8,992 (100%) |
|---|---:|---:|---:|---:|
| DistilRoBERTa LoRA | 81.32 | 88.13 | 90.87 | 93.72 |
| TF-IDF + LogReg | 73.86 | 84.54 | 89.39 | 91.35 |
| Gap (pts) | +7.5 | +3.6 | +1.5 | +2.4 |

The fine-tuned model's advantage is largest when labels are scarce: with 10% of the data it is 7.5 pts
of macro-F1 (7.1 pts of accuracy) ahead of the baseline trained on the same 899 messages.

### Calibration and the auto-route threshold (`reports/calibration_routing.json`)

Temperature scaling on val (T = 1.85; the raw model was over-confident) lowers test ECE from 3.60% to
1.15% without changing any prediction. The precision target (98%) was fixed in `config.py` before
looking at test; the lowest val confidence threshold that reaches it is 0.902. Applied once to test:

| Target precision (val) | Threshold | Test auto-routed share | Test precision of auto-routed | Sent to a human |
|---:|---:|---:|---:|---:|
| 95% | 0.505 | 96.4% | 95.6% | 112 |
| 97% | 0.776 | 89.5% | 97.5% | 322 |
| **98% (chosen)** | **0.902** | **82.9%** (2,553 / 3,080) | **98.5%** (38 errors) | 527 |
| 99% | 0.955 | 74.4% | 99.0% | 789 |

Most-confused intent pairs on test (true → predicted, count): `declined_transfer → declined_card_payment` (5),
`pending_transfer → transfer_not_received_by_recipient` (4), `card_arrival → card_delivery_estimate` (4),
`balance_not_updated_after_bank_transfer ↔ transfer_not_received_by_recipient` (3 each),
`pin_blocked → change_pin` (3). These are genuinely overlapping intents, which is what the human queue is for.

### Optimisation: ONNX + INT8 on CPU (`reports/onnx_benchmark.json`)

> **Idle-machine re-check** (`reports/latency_recheck_idle.json`): the table below was measured while three other jobs shared the CPU. Re-measured on an idle machine with the same protocol, batch-1 p50 is 24.9 ms (PyTorch fp32), 9.5 ms (ONNX fp32) and 4.4 ms (ONNX INT8): a 5.7x speedup vs PyTorch and 2.2x vs ONNX fp32. Accuracy figures are unaffected.

Served model = DistilRoBERTa LoRA (merged). CPU only: 11th Gen Intel Core i7-11800H, **4 threads**
(onnxruntime 1.31 / torch 2.11, Windows 10). Latency = end-to-end per message (tokenise + infer),
**batch 1**, over a fixed random sample of 500 test messages after 20 warm-ups. Accuracy = **full
3,080-row test set at batch 1**.

| Format | Size | p50 / p95 latency | Throughput (batch 1) | Test accuracy | Test macro-F1 | Same prediction as PyTorch fp32 |
|---|---:|---:|---:|---:|---:|---:|
| PyTorch fp32 (eager) | 328.7 MB | 43.5 / 66.4 ms | 21.7 msg/s | 93.67 | 93.65 | n/a |
| ONNX fp32 | 329.4 MB | 17.4 / 29.7 ms | 53.6 msg/s | 93.67 | 93.65 | 100% |
| **ONNX INT8 (served)** | **85.1 MB** | **7.0 / 11.3 ms** | **134.5 msg/s** | **93.38** | **93.35** | 98.5% |
| *alt:* onnxruntime `quantize_dynamic`, per-tensor | 82.6 MB | 8.3 / 12.7 ms | 118.1 msg/s | 93.51 | 93.49 | 98.4% |
| *alt:* streaming quantiser, per-tensor | 84.9 MB | 9.4 / 14.1 ms | 102.2 msg/s | 93.60 | 93.59 | 98.2% |

- **INT8 vs PyTorch fp32 on the same CPU:** 3.9x smaller, 6.2x lower p50 latency, -0.29 pts accuracy
  (-0.30 macro-F1). Versus ONNX fp32 alone: 2.5x lower p50 (`int8_vs_pytorch_fp32`, `int8_vs_onnx_fp32`).
- **Which INT8 ships was decided on validation macro-F1** (per-column streaming 92.87 vs per-tensor
  92.29 vs onnxruntime 92.21). On test the per-tensor variants happen to score 0.1-0.2 pts higher; I
  report that rather than re-pick. Latency differences between the INT8 variants (1-2 ms) are within the
  noise of a laptop shared with other jobs.
- **Why a custom quantiser** (`src/intent_router/quantize.py`): onnxruntime's quantiser could not process
  the torch.export graph (shape-inference conflict) and holds several copies of the model in RAM; the
  streaming version rewrites one weight at a time into the same `DynamicQuantizeMatMul` kernels.
  Peak process RSS for the whole export + benchmark stage stayed at 3.4 GB (`peak_rss_gb`).
- The fp32 PyTorch CPU number (93.67%) differs from the GPU fp16 evaluation in the ladder (93.73%) by two
  messages; all comparisons in this table are within the same CPU run.
- **The served INT8 model has its own calibration**, re-fitted on its val logits: T = 1.81, threshold
  0.888; on test it auto-routes **83.7%** of messages (2,577) at **98.3%** precision (43 errors), with
  ECE 3.68% → 0.72% (`serving_calibration`).

The full fine-tune model goes through the same pipeline (second block of `onnx_benchmark.json`;
INT8 p50 5.0 ms vs 55.6 ms PyTorch, -0.19 pts accuracy).

## Architecture

```
 Banking77 (HF, pinned commit) ──► data.py: dedupe, drop train∩test, stratified 10% val, leakage asserts
                                         │
        ┌────────────────┬──────────────┼───────────────────┬─────────────────────────┐
        ▼                ▼              ▼                   ▼                         ▼
  TF-IDF + LogReg   Qwen2.5-1.5B     DistilRoBERTa        DistilRoBERTa LoRA      RoBERTa-large LoRA
  (sklearn, CPU)    zero-shot:       full FT              (PEFT)                  (PEFT)
                    label log-lik,   └──── one hand-written PyTorch loop: fp16 AMP + GradScaler,
                    cached prefix +        warmup/decay, clipping, early stop on val macro-F1 ────┘
                    tree-attention
        └────────────────┴──────► results.py: identical metrics (acc, macro-F1, per-class F1, ECE)
                                         │      every run logged to MLflow (sqlite, local)
                                         ▼
                        selection.py: best val macro-F1 ─► learning_curve.py (10/25/50/100%)
                                         │
                                         ▼
                 routing.py: temperature scaling + 98%-precision threshold (val) ─► test report
                                         │
                                         ▼
     optimize.py: torch.export → ONNX (external weights) → INT8 (streaming quantiser / onnxruntime,
                  picked on val) → CPU benchmark → serving bundle ─► MLflow Model Registry (pyfunc)
                                         │
                                         ▼
          FastAPI /predict (onnxruntime + tokenizers only) ─► Docker image (bundle mounted at /models)
```

## Reproduce

```bash
uv sync --extra train                      # Python 3.12, CUDA 12.8 PyTorch wheels
uv run intent-router all                   # every stage in order (≈ 1 GPU-hour on an RTX 3060 Laptop)
uv run pytest                              # 41 CPU-only tests, < 60 s, no downloads
```

Data, checkpoints, ONNX files and the MLflow store go to `$ML_DATA_ROOT/intent` and `$ML_MODELS_ROOT/intent`
(default `D:/ml-portfolio/...`; override with `INTENT_DATA_DIR` / `INTENT_MODELS_DIR`). On a GPU shared
with other jobs, set `GPU_LOCK_CMD` to a lock wrapper; it is prefixed to the GPU stages only. Single stages:
`uv run intent-router <data|baseline|llm|train-lora-distilroberta|select|calibrate|export|...>`.

## Serving

```bash
MODEL_DIR=$ML_MODELS_ROOT/intent/serving_bundle uv run uvicorn intent_router.service.app:app --port 8000
curl -s localhost:8000/predict -H 'content-type: application/json' \
     -d '{"text": "I still have not received my new card", "top_k": 3}'
```

Response: top-k intents with temperature-calibrated confidence, `auto_route` (confidence ≥ threshold)
and the model version. `GET /health` reports the loaded bundle. The bundle (INT8 `model.onnx`,
`tokenizer.json`, `labels.json`, `calibration.json`) is mounted, not baked into the image:

```bash
docker build -t intent-router . && docker run -p 8000:8000 -v $PWD/bundle:/models:ro intent-router
```

**The Docker image is verified in CI**, not on the development laptop (Docker is not installed there).
The CI workflow (`.github/workflows/ci.yml`) runs ruff + pytest, then builds the image and smoke-tests
`/health` and `/predict` against a tiny hand-built ONNX bundle. Both jobs passed on the first run
([run 42404136384](https://github.com/fahranalam04-cmd/support-intent-finetune/actions/runs/42404136384), 2026-11-07). The image has
not been deployed anywhere.

## Experiment tracking

MLflow with a local sqlite backend and file artifact store (no server). Every run logs parameters,
per-epoch curves (`epoch_*` metrics), final val/test metrics and its report JSON. The served INT8 bundle
is registered as a pyfunc model `banking77-intent-router` with alias `champion`, then loaded back from
the registry and scored as a smoke test (`reports/mlflow_registry.json`). A flat export of all runs is
in `reports/mlflow_runs.csv`.

## Data and model licences

| Asset | Source | Licence |
|---|---|---|
| Banking77 | https://huggingface.co/datasets/PolyAI/banking77 (commit `1846984`; Casanueva et al., 2020) | CC-BY-4.0 |
| DistilRoBERTa-base | https://huggingface.co/distilbert/distilroberta-base | Apache-2.0 |
| RoBERTa-large | https://huggingface.co/FacebookAI/roberta-large | MIT |
| Qwen2.5-1.5B-Instruct | https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct | Apache-2.0 |

Code: MIT (see `LICENSE`).

## Limitations

- **Single seed.** Gaps under ~1 pt between fine-tuned models (e.g. DistilRoBERTa LoRA vs RoBERTa-large
  LoRA) are not statistically meaningful; full fine-tuning got no learning-rate sweep.
- **One validation split does a lot of work**: early stopping, model selection, temperature and the
  threshold all use the same 1,000 rows, so val numbers are optimistic and the 98% threshold is a noisy
  estimate (test precision landed at 98.5%).
- **Balanced test set.** Real support traffic is skewed; auto-route share and precision would move with
  the class mix.
- **Zero-shot rung is one 1.5B model and one prompt**; a larger LLM or few-shot prompting would do better.
- **Latency was measured on a shared laptop** (4 threads, other jobs running); ratios are more reliable
  than absolute milliseconds.
- **Docker and CI are unverified** (see Serving).

## Repository layout

```
src/intent_router/   data, metrics, calibration, baseline, llm_zeroshot, train_encoder, selection,
                     learning_curve, routing, optimize, quantize, registry, summary, figures, pipeline
src/intent_router/service/   FastAPI app, pydantic schemas, ONNX predictor, dummy-bundle builder
tests/               metrics, calibration/threshold, splits + leakage, schedule, quantiser, API contract
reports/             every number in this README (JSON / CSV) and the figures
```
