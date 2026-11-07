"""Rung (b): zero-shot, label-constrained classification with a small open instruct LLM.

The prompt lists all 77 intent names; the model never generates free text. Instead every intent name is
scored by its log-likelihood as the assistant's reply, and the arg-max is the prediction, so the output is
always a valid label.

Efficiency trick (77 continuations per message would otherwise be 77 forward passes): the shared prompt
prefix (instructions + label list, ~450 tokens) is encoded once into a KV cache. For each message the
query and all 77 candidate replies are packed into one sequence with a custom 4D attention mask, so each
candidate attends to the prefix + the query + its own earlier tokens only (tree attention). A built-in check
compares packed scores against naive one-candidate-per-forward scores.

Precision note: in bfloat16 the cached-prefix scores drifted up to ~1.2 nats from a single joint forward
pass (bf16 has a 7-bit mantissa); in float16 the packed-vs-naive gap fell to <= 0.06 nats, so fp16 is used.
"""

from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np

from intent_router import config, tracking
from intent_router.data import Splits, humanize_label, load_splits, stratified_subsample
from intent_router.metrics import evaluate_probs, softmax
from intent_router.results import build_report, log_report_to_mlflow

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
RUN_NAME = "qwen2.5-1.5b-instruct_zeroshot"
SYSTEM = "You route online-banking customer messages to the correct customer-support intent."
INSTRUCTION = (
    "Choose the one intent from the list below that best matches the customer message. "
    "Reply with the intent name only, exactly as written in the list.\n\nIntents:\n"
)
MARKER = "<<<MESSAGE>>>"
NULL_MESSAGE = "N/A"  # content-free input for contextual calibration (Zhao et al., 2021)


class LabelScorer:
    def __init__(self, label_names: list[str], device: str = "cuda") -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            revision=MODEL_REVISION,
            dtype=torch.float16,
            device_map=device,
            attn_implementation="sdpa",
        ).eval()
        self.labels_h = [humanize_label(n) for n in label_names]
        user = INSTRUCTION + "\n".join(f"- {lab}" for lab in self.labels_h) + "\n\nCustomer message:" + MARKER
        chat = self.tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
            tokenize=False,
            add_generation_prompt=True,
        )
        self.prefix_str, self.suffix_str = chat.split(MARKER)
        self.prefix_ids = self._ids(self.prefix_str)
        self.label_ids = [self._ids(lab + "<|im_end|>") for lab in self.labels_h]
        self.label_lens = np.array([len(x) for x in self.label_ids])
        self.label_flat = torch.tensor([t for x in self.label_ids for t in x], device=device)
        offsets = np.r_[0, np.cumsum(self.label_lens)[:-1]]
        self.label_offsets = offsets
        self.seg = torch.tensor(np.repeat(np.arange(len(self.label_ids)), self.label_lens), device=device)
        # within-label causal block-diagonal mask, shared by every message
        S = int(self.label_lens.sum())
        same = self.seg[:, None] == self.seg[None, :]
        tri = torch.ones(S, S, dtype=torch.bool, device=device).tril()
        self.label_block = same & tri
        self.k_in_label = torch.tensor(np.concatenate([np.arange(n) for n in self.label_lens]), device=device)
        with torch.no_grad():
            out = self.model.model(input_ids=torch.tensor([self.prefix_ids], device=device), use_cache=True)
        self.prefix_cache = out.past_key_values
        self.P = len(self.prefix_ids)

    def _ids(self, s: str) -> list[int]:
        return self.tok(s, add_special_tokens=False)["input_ids"]

    def query_ids(self, message: str) -> list[int]:
        return self._ids(" " + message.strip() + self.suffix_str)

    def score(self, message: str) -> tuple[np.ndarray, np.ndarray]:
        """Return (sum log-prob, mean log-prob) of every label as the reply to `message`."""
        torch = self.torch
        q = self.query_ids(message)
        Q, S, P = len(q), int(self.label_lens.sum()), self.P
        T = Q + S
        ids = torch.cat([torch.tensor(q, device=self.device), self.label_flat])[None]
        allowed = torch.zeros(T, P + T, dtype=torch.bool, device=self.device)
        allowed[:, :P] = True
        allowed[:Q, P : P + Q] = torch.ones(Q, Q, dtype=torch.bool, device=self.device).tril()
        allowed[Q:, P : P + Q] = True
        allowed[Q:, P + Q :] = self.label_block
        dtype = self.model.dtype
        mask = torch.zeros(allowed.shape, dtype=dtype, device=self.device)
        mask.masked_fill_(~allowed, torch.finfo(dtype).min)
        pos = torch.cat([torch.arange(P, P + Q, device=self.device), P + Q + self.k_in_label])[None]
        cache = copy.deepcopy(self.prefix_cache)
        with torch.no_grad():
            h = self.model.model(
                input_ids=ids,
                attention_mask=mask[None, None],
                position_ids=pos,
                past_key_values=cache,
                use_cache=True,
            ).last_hidden_state[0]
            # token k of a label is predicted by the previous token (the query's last token for k == 0)
            label_pos = Q + torch.arange(S, device=self.device)
            pred_pos = torch.where(self.k_in_label == 0, torch.full_like(label_pos, Q - 1), label_pos - 1)
            logp = self.model.lm_head(h[pred_pos]).float().log_softmax(-1)
            tok_lp = logp.gather(1, self.label_flat[:, None])[:, 0]
            sums = torch.zeros(len(self.label_ids), device=self.device).index_add_(0, self.seg, tok_lp)
        sums_np = sums.cpu().numpy().astype(np.float64)
        return sums_np, sums_np / self.label_lens

    def naive_score(self, message: str, label_idx: list[int]) -> np.ndarray:
        """Reference implementation: one full forward pass per candidate label."""
        torch = self.torch
        out = []
        base = self.prefix_ids + self.query_ids(message)
        for j in label_idx:
            ids = torch.tensor([base + self.label_ids[j]], device=self.device)
            with torch.no_grad():
                lp = self.model(input_ids=ids).logits[0].float().log_softmax(-1)
            n = len(self.label_ids[j])
            tgt = ids[0, -n:]
            out.append(float(lp[len(base) - 1 : len(base) - 1 + n].gather(1, tgt[:, None]).sum()))
        return np.array(out)


def _score_all(scorer: LabelScorer, texts: list[str], tag: str) -> tuple[np.ndarray, np.ndarray, float]:
    sums, means = [], []
    t0 = time.perf_counter()
    for i, t in enumerate(texts):
        s, m = scorer.score(t)
        sums.append(s)
        means.append(m)
        if (i + 1) % 250 == 0:
            el = time.perf_counter() - t0
            print(f"[llm] {tag} {i + 1}/{len(texts)} ({(i + 1) / el:.1f} msg/s)", flush=True)
    return np.stack(sums), np.stack(means), time.perf_counter() - t0


def run(max_test: int | None = None, splits: Splits | None = None) -> dict[str, Any]:
    import torch

    s = splits or load_splits()
    torch.manual_seed(config.SEED)
    torch.cuda.reset_peak_memory_stats()
    scorer = LabelScorer(s.label_names)

    # 1) correctness checks of the packed-attention trick and of segment-wise tokenisation
    check_idx = [0, 11, 40, 76]
    diffs = []
    for t in s.val_text[:3]:
        packed = scorer.score(t)[0][check_idx]
        diffs.append(np.abs(packed - scorer.naive_score(t, check_idx)).max())
    tok_mismatch = np.mean(
        [
            scorer.prefix_ids + scorer.query_ids(t) + scorer.label_ids[0]
            != scorer._ids(
                scorer.prefix_str + " " + t.strip() + scorer.suffix_str + scorer.labels_h[0] + "<|im_end|>"
            )
            for t in s.val_text[:200]
        ]
    )
    print(
        f"[llm] packed-vs-naive max |dlogp| = {max(diffs):.4f}; "
        f"tokenisation mismatch rate = {tok_mismatch:.3f}"
    )

    # 2) pick the scoring rule on validation
    null_sum, null_mean = scorer.score(NULL_MESSAGE)
    v_sum, v_mean, v_sec = _score_all(scorer, s.val_text, "val")
    variants = {
        "sum": (v_sum, null_sum),
        "mean": (v_mean, null_mean),
    }
    val_rows = {}
    for name, (sc, null) in variants.items():
        for calib in (False, True):
            key = f"{name}{'-minus-null' if calib else ''}"
            m = evaluate_probs(softmax(sc - null if calib else sc), s.val_label, s.label_names)
            val_rows[key] = {"val_accuracy": m["accuracy"], "val_macro_f1": m["macro_f1"]}
    best_key = max(val_rows, key=lambda k: val_rows[k]["val_macro_f1"])
    print(f"[llm] val variants: {val_rows} -> {best_key}")
    base, calib = best_key.split("-")[0], best_key.endswith("minus-null")
    null = null_sum if base == "sum" else null_mean

    def pick(sum_, mean_):
        sc = sum_ if base == "sum" else mean_
        return sc - null if calib else sc

    # 3) score the test set once with the chosen rule
    if max_test and max_test < len(s.test_text):
        idx = stratified_subsample(s.test_label, max_test / len(s.test_text), config.SEED)
    else:
        idx = np.arange(len(s.test_text))
    t_sum, t_mean, t_sec = _score_all(scorer, [s.test_text[i] for i in idx], "test")
    peak_gb = torch.cuda.max_memory_allocated() / 1e9

    params = {
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "dtype": "float16",
        "scoring": best_key,
        "prompt_prefix_tokens": scorer.P,
        "test_rows": len(idx),
    }
    extra = {
        "family": "zero_shot_llm",
        "params": params,
        "val_variant_search": val_rows,
        "packed_vs_naive_max_abs_logprob_diff": float(max(diffs)),
        "segment_tokenisation_mismatch_rate": float(tok_mismatch),
        "test_scope": "full test set"
        if len(idx) == len(s.test_text)
        else f"stratified test sample n={len(idx)}",
        "throughput_msgs_per_s": {"val": len(s.val_text) / v_sec, "test": len(idx) / t_sec},
        "gpu_seconds_scoring": v_sec + t_sec,
        "peak_vram_gb": peak_gb,
        "hardware": f"{torch.cuda.get_device_name(0)}, batch 1, fp16",
    }
    with tracking.run(RUN_NAME, params=params, tags={"family": "zero_shot_llm", "stage": "final"}):
        report = build_report(
            RUN_NAME, pick(v_sum, v_mean), pick(t_sum, t_mean), s, extra=extra, test_labels=s.test_label[idx]
        )
        log_report_to_mlflow(report)
    print(
        f"[llm] test acc={report['test']['accuracy']:.4f} macroF1={report['test']['macro_f1']:.4f} "
        f"peak VRAM {peak_gb:.2f} GB"
    )
    del scorer
    torch.cuda.empty_cache()
    return report
