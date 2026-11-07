# Interview notes: support-intent-finetune

All numbers below come from `reports/*.json`; test = official Banking77 test split (3,080 rows,
40 per intent), val = 1,000-row stratified slice of train. Single seed (42) everywhere.

## Design choices and why

**Data hygiene first.** Banking77 train has 4 exact duplicates (after lower-casing / whitespace) and
7 rows whose text also appears in test. I drop both from train (never touch test), then carve a
seeded per-class 10% validation split. `assert_no_leakage` re-checks that no normalised text is shared
between any two splits (`reports/data_summary.json`).

**One evaluation function for every rung.** `results.build_report` scores every model from raw class
scores with the same code: accuracy, macro-F1, per-class F1, ECE (15 bins), NLL, plus a temperature
fitted on val. That removes "different eval script" as an explanation for any gap.

**Strong baseline, not a straw man.** TF-IDF word 1-2 grams + char_wb 2-5 grams, multinomial logistic
regression, C and feature set tuned on val (8 configs). 91.3% test accuracy. A weaker baseline
(word n-grams only, ~87.9% val) would have made the fine-tunes look better; I kept the honest one.

**Zero-shot LLM is label-constrained.** Qwen2.5-1.5B-Instruct sees all 77 intent names in the prompt
and every name is scored by log-likelihood as the reply, so output is always a valid label. To avoid 77
forward passes per message, the shared 467-token prefix is cached once and the query + all 77
candidates are packed into one sequence with a custom 4D "tree" attention mask (each candidate sees
prefix + query + its own tokens). A built-in check compares packed vs naive scores. Scoring rule
(sum / mean log-prob, with or without subtracting a content-free "N/A" prior) was chosen on val:
sum-minus-null. Result: 49.2% test accuracy, about 5.6 msg/s on the laptop GPU.

**Hand-written training loop.** fp16 autocast + GradScaler, AdamW with no decay on bias/LayerNorm,
linear warmup (6%) + linear decay, grad clipping at 1.0, per-epoch val, early stopping on val
macro-F1, fully seeded. Full FT and LoRA share the loop so the comparison is controlled.

**LoRA vs full FT on the same backbone first, then scale up.** DistilRoBERTa full FT vs DistilRoBERTa
LoRA (r=16, alpha=32, query/value + trainable classifier head) isolates the method; RoBERTa-large LoRA
then asks whether a 4x bigger backbone helps. Full FT of RoBERTa-large was not attempted: by my estimate
(fp32 weights + grads + two Adam moments, about 16 bytes x 355M params, roughly 5.7 GB before activations)
it does not fit the ~4.5 GB of free VRAM; that is an estimate, not a measurement.

**Selection on val only.** Val macro-F1: LoRA-DistilRoBERTa 0.9286 > LoRA-RoBERTa-large 0.9266 >
full-FT DistilRoBERTa 0.9148. So the served model is LoRA-DistilRoBERTa, even though RoBERTa-large
is 0.2 pts higher on test. I report that rather than switch after seeing test; the gap is far inside
noise (one test error is 0.03 pts; the val standard error at 93% accuracy on 1,000 rows is about 0.8 pts).

**Calibration + business threshold.** Temperature scaling on val (T = 1.85, so the raw model was
over-confident) cut test ECE from 3.6% to 1.2%. The 98% precision target was fixed in `config.py`
before looking at test; the lowest val threshold reaching it is 0.902. On test that auto-routes
82.9% of messages at 98.5% precision (38 errors out of 2,553 auto-routed); the rest go to a human.
The served INT8 model gets its own temperature and threshold, re-fitted on its own val logits.

**Optimisation.** torch.export-based ONNX export with weights in an external-data file (peak RAM is
about the PyTorch model itself). INT8 comes from my streaming quantiser (`quantize.py`): it rewrites each
MatMul with a constant weight into onnxruntime's `DynamicQuantizeMatMul` (int8 symmetric weights,
uint8 dynamic activations) and quantises the embedding tables (Gather + DequantizeLinear), one tensor at
a time straight from the external-data file. For models small enough, onnxruntime's own
`quantize_dynamic` (on a TorchScript export) is a second candidate; the INT8 file that ships is the
candidate with the best *validation* macro-F1, and every candidate's test numbers are reported in
`reports/onnx_benchmark.json`.

**Serving.** FastAPI `/predict` returns top-k intents with calibrated confidence and `auto_route =
confidence >= threshold`. The serving path needs only onnxruntime + tokenizers (no torch), so the
Docker image stays small. Tests use a hand-built 3-intent ONNX graph and a word-level tokenizer, so CI
downloads nothing.

**Tracking.** Local MLflow (sqlite backend, artifacts on the models drive): every run logs params,
per-epoch curves, final metrics and its report JSON; the INT8 bundle is registered as a pyfunc
(`banking77-intent-router@champion`) and loaded back from the registry as a smoke test.

## What I tried that did not work (or changed)

- **bf16 for LLM scoring.** Prefix-cached scores drifted up to ~1.2 nats from a single joint forward
  pass in bfloat16; in float16 the packed-vs-naive gap is <= 0.06 nats. Switched to fp16.
- **onnxruntime's quantiser on the torch.export graph** failed shape inference (a stale value_info
  shape on the classifier head). On the TorchScript graph it works, but in a one-off profiling run (not
  part of the pipeline, so not in `reports/`) it peaked at ~4x the fp32 model size in RAM, and the ORT
  transformer graph optimiser at ~7x; the TorchScript exporter itself added ~3x. With a ~3.5 GB RAM budget
  that rules them out for RoBERTa-large (1.4 GB fp32), hence torch.export + the streaming quantiser
  (peak ~0.5 GB for the 330 MB model in the same profiling run).
- **Full fine-tuning lost to LoRA on DistilRoBERTa** (91.9% vs 93.7% test accuracy). Full FT peaked at
  epoch 3 and then drifted down on val while train loss kept falling: it overfits ~9K examples at
  lr 8e-5. I did not sweep its learning rate (GPU budget), so "LoRA beats full FT" holds for these
  settings only.
- A mean-pooled dummy test model diluted keyword evidence; the test fixture uses sum pooling.

## Known weaknesses

- One seed per configuration; differences under ~1 pt between fine-tuned models are not significant.
- The same 1,000 val rows drive early stopping, model selection, temperature and threshold, so val
  numbers are optimistic; test is untouched but the threshold estimate is noisy at the 98% level
  (2% of ~830 auto-routed val rows is ~17 errors).
- Test is perfectly balanced (40 per intent); real support traffic is skewed, so auto-route share and
  precision would shift with the class mix.
- Only one LLM size (1.5B) and one prompt; no few-shot or fine-tuned LLM rung.
- CPU latency was measured on a laptop shared with other jobs (4 threads); treat absolute ms as
  indicative, ratios as more reliable.
- The Docker image is only verified in CI (build + `/health` and `/predict` smoke test against a tiny dummy
  bundle). Docker is not installed locally, and the image has never been deployed or load-tested.

## Likely interview questions

1. **Why macro-F1 and not just accuracy?** It weights all 77 intents equally, so a model cannot hide
   poor recall on rare intents. On the balanced test set they track closely; on val / skewed traffic
   they diverge.
2. **How do you know there is no leakage?** Exact-duplicate removal after normalisation, test-overlap
   rows dropped from train, and an assertion over every split pair; test is scored once per model.
3. **Why did LoRA beat full fine-tuning?** With ~9K examples and 82M trainable weights, full FT overfits
   quickly (best epoch 3, then val falls); LoRA's low-rank update is a strong regulariser. I'd sweep
   full-FT LR and add more seeds before generalising.
4. **What exactly does LoRA train here?** Rank-16 adapters on attention query/value plus the classifier
   head: 944,717 of 82.2M parameters (1.15%) for DistilRoBERTa, 0.76% for RoBERTa-large.
5. **Why serve DistilRoBERTa when RoBERTa-large scored higher on test?** Selection is on val, where
   DistilRoBERTa-LoRA was higher; the test gap (0.2 pts) is noise, and the small model is ~4x cheaper.
6. **What does temperature scaling change?** Only confidence, never the argmax. It fixes
   over-confidence (T = 1.85) so a threshold on confidence means what it says.
7. **How was the routing threshold chosen?** Lowest calibrated confidence on val where precision of
   the auto-routed set is >= 98% (maximum coverage at the target); then applied once to test.
8. **How does the zero-shot LLM avoid invalid outputs?** It never generates: every label name is
   scored by log-likelihood and the best wins. The packed tree-attention mask makes 77 candidates cost
   one forward pass.
9. **What does dynamic INT8 quantisation do?** Weights are stored as int8 with a scale; activations are
   quantised per call at run time, matmuls run in int8 with int32 accumulation, outputs return to fp32.
   No calibration data needed; accuracy cost is measured on the full test set.
10. **What would you do next?** More seeds and an LR sweep for full FT; distil RoBERTa-large into the
    small model; evaluate on a skewed-traffic resample; add drift monitoring on confidence and
    auto-route share in production.
