# Resume bullets

**Customer-Support Intent Routing | Python · PyTorch · Hugging Face · PEFT/LoRA · MLflow · ONNX · FastAPI**

- Fine-tuned DistilRoBERTa with LoRA (PEFT) in a hand-written PyTorch AMP training loop, lifting 77-intent test accuracy to 93.7% vs 91.3% for a tuned TF-IDF baseline and 49.2% for zero-shot Qwen2.5-1.5B [1]
- Beat full fine-tuning on the same backbone (93.7% vs 91.9% accuracy) while training only 1.15% of weights at 47% of the VRAM, tracking 19 runs and registering the served model in MLflow [2]
- Calibrated confidences with temperature scaling (ECE 3.6% to 1.2%) and set a validation threshold that auto-routes 82.9% of 3,080 test messages at 98.5% precision, sending the rest to agents [3]
- Exported the model to ONNX and wrote a streaming INT8 quantizer, cutting size 3.9x (329 to 85 MB) and CPU p50 latency 6.2x (43.5 to 7.0 ms) at a 0.29-point accuracy cost, served via FastAPI [4]

## Alternates

- Scored all 77 intent names by log-likelihood with Qwen2.5-1.5B using a KV-cached prefix and packed tree-attention masks, so 77 candidates cost one forward pass (max 0.06-nat gap vs naive) [5]
- Ran a low-data learning curve showing LoRA 7.1 accuracy points ahead of TF-IDF with only 899 labelled messages (10% of train), narrowing to 2.4 points with all 8,992 [6]
- Removed 11 duplicate or test-overlapping rows and enforced leakage asserts across train/val/test, selecting every model on validation and scoring the 3,080-message test set once [7]

## Footnotes (every number traces to `reports/`; `model_ladder.json` rows are keyed by `run_name`)

1. `reports/model_ladder.json` rows: `lora_distilroberta-base.test_accuracy` = 0.9373,
   `tfidf_logreg.test_accuracy` = 0.9133, `qwen2.5-1.5b-instruct_zeroshot.test_accuracy` = 0.4922
   (all n = 3,080 test messages, 77 intents). Training loop: `src/intent_router/train_encoder.py`.
2. `reports/model_ladder.json`: `lora_distilroberta-base.test_accuracy` = 0.9373 vs
   `full_ft_distilroberta-base.test_accuracy` = 0.9188; `lora_distilroberta-base.trainable_share_pct` = 1.15
   (944,717 of 82,177,613); `peak_vram_allocated_gb` 0.987 vs 2.106 (ratio 0.47). Run count:
   `reports/mlflow_summary.json: n_runs` = 19; registry: `reports/mlflow_registry.json`
   (`banking77-intent-router` v1, alias `champion`). Single seed; full FT learning rate not swept.
3. `reports/calibration_routing.json`: `test_ece.before` = 0.0360, `test_ece.after` = 0.0115;
   `primary.test.auto_routed_share` = 0.8289 (2,553 / 3,080), `primary.test.auto_routed_precision` = 0.9851;
   threshold chosen on val for `target_precision` = 0.98. (PyTorch model; the served INT8 model's own
   re-fit gives 83.7% at 98.3%: `onnx_benchmark.json: models[0].serving_calibration.test_routing`.)
4. `reports/onnx_benchmark.json`, `models[0]` (lora_distilroberta-base): `int8_vs_pytorch_fp32.size_reduction_x`
   = 3.86 (328.7 to 85.1 MB), `p50_speedup_x` = 6.22 (`pytorch_fp32.latency_ms_p50` 43.5 to
   `onnx_int8.latency_ms_p50` 7.0), `accuracy_delta_pts` = -0.29. CPU i7-11800H, 4 threads, batch 1,
   latency over 500 test messages, accuracy over all 3,080. Quantizer: `src/intent_router/quantize.py`.
5. `reports/models/qwen2.5-1.5b-instruct_zeroshot.json`: `packed_vs_naive_max_abs_logprob_diff` = 0.059
   (fp16). Code: `src/intent_router/llm_zeroshot.py`.
6. `reports/learning_curve.json` rows at `fraction` 0.1 (n_train 899): LoRA `test_accuracy` 0.8149 vs
   TF-IDF 0.7438 (+7.1 pts); at 1.0 (n_train 8,992): 0.9373 vs 0.9133 (+2.4 pts).
7. `reports/data_summary.json`: `removed_train_exact_duplicates` = 4, `removed_train_rows_overlapping_test` = 7;
   `rows.test` = 3,080; leakage asserts in `src/intent_router/data.py` and `tests/test_data.py`.
