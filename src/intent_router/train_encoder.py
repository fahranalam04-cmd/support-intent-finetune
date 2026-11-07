"""Rungs (c) and (d): encoder fine-tuning with a hand-written PyTorch loop.

Full fine-tuning and LoRA (PEFT) share the same loop, so the comparison is controlled:
AMP (fp16 autocast + GradScaler), AdamW without decay on bias/LayerNorm, linear warmup then linear decay,
gradient clipping, per-epoch validation, early stopping on validation macro-F1, fully seeded.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np

from intent_router import config, tracking
from intent_router.data import Splits, load_splits, stratified_subsample
from intent_router.metrics import evaluate_probs, softmax
from intent_router.results import build_report, log_report_to_mlflow

REVISIONS = {
    "distilbert/distilroberta-base": "fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b",
    "FacebookAI/roberta-large": "722cf37b1afa9454edce342e7895e588b6ff1d59",
}


@dataclass(frozen=True)
class TrainConfig:
    name: str
    model_id: str
    method: str  # "full" | "lora"
    lr: float
    max_epochs: int
    batch_size: int = 32
    warmup_ratio: float = 0.06
    weight_decay: float = 0.01
    max_len: int = 128
    patience: int = 3
    grad_clip: float = 1.0
    amp: str = "fp16"  # "fp16" (GradScaler) | "bf16" | "none"
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    lora_targets: tuple[str, ...] = ("query", "value")
    train_fraction: float = 1.0
    seed: int = config.SEED
    evaluate_test: bool = True
    save_checkpoint: bool = True
    log_to_mlflow: bool = True

    @property
    def revision(self) -> str:
        return REVISIONS[self.model_id]


PRESETS: dict[str, TrainConfig] = {
    "full-distilroberta": TrainConfig(
        name="full_ft_distilroberta-base",
        model_id="distilbert/distilroberta-base",
        method="full",
        lr=8e-5,
        max_epochs=15,
        patience=4,
    ),
    "lora-distilroberta": TrainConfig(
        name="lora_distilroberta-base",
        model_id="distilbert/distilroberta-base",
        method="lora",
        lr=1e-3,
        max_epochs=15,
        patience=4,
    ),
    "lora-roberta-large": TrainConfig(
        name="lora_roberta-large",
        model_id="FacebookAI/roberta-large",
        method="lora",
        lr=5e-4,
        max_epochs=12,
        patience=3,
    ),
}


def seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def linear_warmup_decay(step: int, warmup: int, total: int) -> float:
    """LR multiplier: 0 -> 1 linearly over `warmup` steps, then 1 -> 0 linearly until `total`."""
    if step < warmup:
        return (step + 1) / max(1, warmup)
    return max(0.0, (total - step) / max(1, total - warmup))


def build_model(cfg: TrainConfig, label_names: list[str]):
    import torch
    from transformers import AutoModelForSequenceClassification

    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_id,
        revision=cfg.revision,
        num_labels=len(label_names),
        id2label=dict(enumerate(label_names)),
        label2id={n: i for i, n in enumerate(label_names)},
        dtype=torch.float32,
    )
    total = sum(p.numel() for p in model.parameters())
    if cfg.method == "lora":
        from peft import LoraConfig, TaskType, get_peft_model

        lcfg = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=list(cfg.lora_targets),
        )
        model = get_peft_model(model, lcfg)
    elif cfg.method != "full":
        raise ValueError(cfg.method)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return model, {
        "base_params": total,
        "trainable_params": trainable,
        "trainable_share_pct": 100.0 * trainable / total,
    }


class Batcher:
    """Tokenise once, then yield dynamically padded batches (no DataLoader workers needed on Windows)."""

    def __init__(self, tok, texts: list[str], labels: np.ndarray, max_len: int) -> None:
        enc = tok(texts, truncation=True, max_length=max_len)
        self.ids: list[list[int]] = enc["input_ids"]
        self.labels = labels
        self.pad_id = tok.pad_token_id
        self.truncated = int(sum(len(x) >= max_len for x in self.ids))

    def batches(self, batch_size: int, shuffle: bool, rng: np.random.Generator | None = None):
        import torch

        order = rng.permutation(len(self.ids)) if shuffle and rng is not None else np.arange(len(self.ids))
        for i in range(0, len(order), batch_size):
            idx = order[i : i + batch_size]
            L = max(len(self.ids[j]) for j in idx)
            ids = torch.full((len(idx), L), self.pad_id, dtype=torch.long)
            att = torch.zeros((len(idx), L), dtype=torch.long)
            for r, j in enumerate(idx):
                ids[r, : len(self.ids[j])] = torch.tensor(self.ids[j])
                att[r, : len(self.ids[j])] = 1
            yield ids, att, torch.as_tensor(self.labels[idx])


def predict_logits(model, batcher: Batcher, device: str, amp_dtype, batch_size: int = 128) -> np.ndarray:
    import torch

    model.eval()
    out = []
    with torch.no_grad(), torch.autocast(device, dtype=amp_dtype, enabled=amp_dtype is not None):
        for ids, att, _ in batcher.batches(batch_size, shuffle=False):
            out.append(model(input_ids=ids.to(device), attention_mask=att.to(device)).logits.float().cpu())
    return torch.cat(out).numpy()


def train(cfg: TrainConfig, splits: Splits | None = None, device: str = "cuda") -> dict[str, Any]:
    import torch
    from transformers import AutoTokenizer

    s = splits or load_splits()
    cuda = device == "cuda"
    seed_everything(cfg.seed)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "none": None}[cfg.amp]

    tok = AutoTokenizer.from_pretrained(cfg.model_id, revision=cfg.revision)
    tr_idx = stratified_subsample(s.train_label, cfg.train_fraction, cfg.seed)
    train_b = Batcher(tok, [s.train_text[i] for i in tr_idx], s.train_label[tr_idx], cfg.max_len)
    val_b = Batcher(tok, s.val_text, s.val_label, cfg.max_len)

    model, pinfo = build_model(cfg, s.label_names)
    model.to(device)

    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if p.requires_grad:
            (no_decay if p.ndim < 2 or "LayerNorm" in n or "layer_norm" in n else decay).append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg.lr,
        fused=cuda,
    )
    steps_per_epoch = math.ceil(len(train_b.ids) / cfg.batch_size)
    total_steps = steps_per_epoch * cfg.max_epochs
    warmup = int(cfg.warmup_ratio * total_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: linear_warmup_decay(st, warmup, total_steps))
    scaler = torch.amp.GradScaler(device, enabled=cfg.amp == "fp16")
    loss_fn = torch.nn.CrossEntropyLoss()
    rng = np.random.default_rng(cfg.seed)

    history: list[dict[str, float]] = []
    best_f1, best_epoch, best_state, bad_epochs = -1.0, -1, None, 0
    t_start = time.perf_counter()
    step = 0
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        t_ep, loss_sum, n_seen = time.perf_counter(), 0.0, 0
        for ids, att, y in train_b.batches(cfg.batch_size, shuffle=True, rng=rng):
            ids, att, y = ids.to(device), att.to(device), y.to(device)
            with torch.autocast(device, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(input_ids=ids, attention_mask=att).logits
            loss = loss_fn(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            loss_sum += loss.item() * len(y)
            n_seen += len(y)
        train_sec = time.perf_counter() - t_ep
        val_logits = predict_logits(model, val_b, device, amp_dtype)
        vm = evaluate_probs(softmax(val_logits), s.val_label, s.label_names)
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / n_seen,
            "val_accuracy": vm["accuracy"],
            "val_macro_f1": vm["macro_f1"],
            "val_nll": vm["nll"],
            "lr": sched.get_last_lr()[0],
            "epoch_train_seconds": train_sec,
        }
        history.append(row)
        print(
            f"[{cfg.name}] ep {epoch:2d} loss {row['train_loss']:.4f} val acc {vm['accuracy']:.4f} "
            f"macroF1 {vm['macro_f1']:.4f} ({train_sec:.0f}s)",
            flush=True,
        )
        if vm["macro_f1"] > best_f1:
            best_f1, best_epoch, bad_epochs = vm["macro_f1"], epoch, 0
            best_state = {
                k: v.detach().to("cpu", copy=True)
                for k, v in model.state_dict().items()
                if cfg.method == "full" or "lora_" in k or "modules_to_save" in k
            }
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                print(f"[{cfg.name}] early stop at epoch {epoch} (best {best_epoch})", flush=True)
                break
    train_wall = time.perf_counter() - t_start
    peak_alloc = torch.cuda.max_memory_allocated() / 1e9 if cuda else 0.0
    peak_reserved = torch.cuda.max_memory_reserved() / 1e9 if cuda else 0.0

    model.load_state_dict(best_state, strict=False)
    val_logits = predict_logits(model, val_b, device, amp_dtype)
    test_logits = None
    if cfg.evaluate_test:
        test_b = Batcher(tok, s.test_text, s.test_label, cfg.max_len)
        test_logits = predict_logits(model, test_b, device, amp_dtype)

    ckpt_dir = config.RUNS_DIR / cfg.name / "checkpoint"
    if cfg.save_checkpoint:
        model.save_pretrained(ckpt_dir)  # LoRA: adapter + classifier head only
        tok.save_pretrained(ckpt_dir)

    params = {
        **asdict(cfg),
        **pinfo,
        "steps_per_epoch": steps_per_epoch,
        "warmup_steps": warmup,
        "n_train": len(tr_idx),
        "train_truncated_rows": train_b.truncated,
    }
    extra = {
        "family": f"encoder_{cfg.method}",
        "params": params,
        "history": history,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "train_wall_seconds": train_wall,
        "peak_vram_allocated_gb": peak_alloc,
        "peak_vram_reserved_gb": peak_reserved,
        "checkpoint": ckpt_dir.as_posix() if cfg.save_checkpoint else None,
        "hardware": f"{torch.cuda.get_device_name(0) if cuda else 'CPU'}, AMP {cfg.amp}, "
        f"train batch {cfg.batch_size}",
    }
    report = build_report(cfg.name, val_logits, test_logits, s, extra=extra)
    if cfg.log_to_mlflow:
        import mlflow

        tags = {
            "family": f"encoder_{cfg.method}",
            "stage": "final" if cfg.train_fraction == 1 else "learning_curve",
        }
        with tracking.run(cfg.name, params=params, tags=tags):
            for h in history:
                # "epoch_" prefix keeps per-epoch curves separate from the final best-checkpoint metrics
                curves = {f"epoch_{k}": v for k, v in h.items() if k != "epoch"}
                mlflow.log_metrics(curves, step=int(h["epoch"]))
            mlflow.log_metrics(
                {
                    "train_wall_seconds": train_wall,
                    "peak_vram_allocated_gb": peak_alloc,
                    "trainable_share_pct": pinfo["trainable_share_pct"],
                }
            )
            log_report_to_mlflow(report)
    msg = f"[{cfg.name}] best ep {best_epoch} val macroF1 {report['val']['macro_f1']:.4f}"
    if test_logits is not None:
        msg += f" | test acc {report['test']['accuracy']:.4f} macroF1 {report['test']['macro_f1']:.4f}"
    print(msg + f" | {train_wall / 60:.1f} min, peak VRAM {peak_alloc:.2f} GB", flush=True)
    del model, opt
    if cuda:
        torch.cuda.empty_cache()
    return report


def fraction_config(cfg: TrainConfig, fraction: float) -> TrainConfig:
    """Learning-curve variant: smaller train subset gets more epochs (x 1/sqrt(f)) so it is not
    starved of optimisation steps; no checkpoint saved."""
    return replace(
        cfg,
        name=f"{cfg.name}_frac{round(fraction * 100):03d}",
        train_fraction=fraction,
        max_epochs=math.ceil(cfg.max_epochs / math.sqrt(fraction)),
        save_checkpoint=False,
    )
