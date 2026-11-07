import math

import pytest

from intent_router.train_encoder import PRESETS, fraction_config, linear_warmup_decay


def test_schedule_warms_up_then_decays_to_zero():
    total, warmup = 100, 10
    lr = [linear_warmup_decay(s, warmup, total) for s in range(total + 1)]
    assert lr[0] == pytest.approx(0.1)
    assert max(lr) == pytest.approx(1.0)
    assert lr.index(max(lr)) == warmup - 1 or lr.index(max(lr)) == warmup
    assert all(a >= b for a, b in zip(lr[warmup:], lr[warmup + 1 :], strict=False))  # monotone decay
    assert lr[-1] == 0.0


def test_fraction_config_scales_epochs_and_never_saves():
    base = PRESETS["lora-roberta-large"]
    c = fraction_config(base, 0.25)
    assert c.train_fraction == 0.25
    assert c.max_epochs == math.ceil(base.max_epochs / 0.5)
    assert not c.save_checkpoint and c.name.endswith("frac025")
    assert c.seed == base.seed and c.lr == base.lr  # only data size / epoch budget change


def test_presets_compare_full_and_lora_on_same_backbone():
    full, lora = PRESETS["full-distilroberta"], PRESETS["lora-distilroberta"]
    assert full.model_id == lora.model_id and full.method == "full" and lora.method == "lora"
    assert full.seed == lora.seed and full.batch_size == lora.batch_size
