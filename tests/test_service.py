"""API contract tests against a tiny hand-built ONNX bundle (no torch, no downloads)."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from intent_router.service.app import create_app
from intent_router.service.dummy import LABELS, build_bundle
from intent_router.service.predictor import OnnxIntentPredictor


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    return build_bundle(tmp_path_factory.mktemp("bundle"), threshold=0.9)


@pytest.fixture(scope="module")
def client(bundle):
    with TestClient(create_app(model_dir=str(bundle), threads=1)) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body == {"status": "ok", "model_version": "dummy-test-bundle", "n_intents": 3, "threshold": 0.9}


def test_predict_confident_message_is_auto_routed(client):
    r = client.post("/predict", json={"text": "I think my card was stolen"})
    assert r.status_code == 200
    body = r.json()
    assert body["intent"] == "lost_or_stolen_card"
    assert body["auto_route"] is True and body["confidence"] >= body["threshold"]
    assert next(x["intent"] for x in body["top_k"]) == body["intent"]
    confs = [x["confidence"] for x in body["top_k"]]
    assert confs == sorted(confs, reverse=True) and len(confs) == 3
    assert sum(confs) == pytest.approx(1.0)  # 3 intents, top-3 covers the full distribution


def test_predict_ambiguous_message_goes_to_human(client):
    body = client.post("/predict", json={"text": "hello there, quick question"}).json()
    assert body["auto_route"] is False
    assert body["confidence"] == pytest.approx(1 / 3)


def test_top_k_parameter(client):
    body = client.post("/predict", json={"text": "how do I change my pin", "top_k": 1}).json()
    assert body["intent"] == "change_pin" and len(body["top_k"]) == 1


@pytest.mark.parametrize(
    "payload", [{"text": ""}, {"text": "   "}, {"text": "card", "top_k": 0}, {}, {"txt": "x"}]
)
def test_invalid_requests_are_rejected(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_padding_does_not_change_predictions(bundle):
    p = OnnxIntentPredictor(bundle, threads=1)
    texts = ["transfer pending", "my pin code needs a reset please now", "card"]
    batched = p.logits(texts)
    single = np.concatenate([p.logits([t]) for t in texts])
    np.testing.assert_allclose(batched, single, atol=1e-5)
    assert [LABELS[i] for i in batched.argmax(1)] == ["pending_transfer", "change_pin", "lost_or_stolen_card"]


def test_temperature_changes_confidence_not_ranking(tmp_path):
    hot = OnnxIntentPredictor(build_bundle(tmp_path / "hot", temperature=4.0), threads=1)
    cold = OnnxIntentPredictor(build_bundle(tmp_path / "cold", temperature=1.0), threads=1)
    a, b = hot.predict(["lost card"])[0], cold.predict(["lost card"])[0]
    assert a.intent == b.intent and a.confidence < b.confidence
