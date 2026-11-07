"""Register the served model (INT8 ONNX bundle) in the MLflow Model Registry as a pyfunc.

The pyfunc wraps the same `OnnxIntentPredictor` the API uses, so a registry consumer gets tokeniser,
calibrated temperature and routing threshold together with the weights. After registering, the model is
loaded back through `models:/<name>@champion` and scored on a few messages as a smoke test.
"""

from __future__ import annotations

from typing import Any

from intent_router import config, tracking

try:
    import mlflow.pyfunc

    class IntentRouterPyfunc(mlflow.pyfunc.PythonModel):
        def load_context(self, context) -> None:
            from intent_router.service.predictor import OnnxIntentPredictor

            self.predictor = OnnxIntentPredictor(context.artifacts["bundle"], threads=4)

        def predict(self, context, model_input, params=None):
            import pandas as pd

            texts = list(model_input["text"]) if hasattr(model_input, "columns") else list(model_input)
            preds = self.predictor.predict(texts, top_k=3)
            return pd.DataFrame(
                {
                    "intent": [p.intent for p in preds],
                    "confidence": [p.confidence for p in preds],
                    "auto_route": [p.auto_route for p in preds],
                }
            )

except ImportError:  # pragma: no cover - mlflow is a training-only dependency
    IntentRouterPyfunc = None  # type: ignore[assignment,misc]


def run() -> dict[str, Any]:
    import mlflow
    import pandas as pd
    from mlflow import MlflowClient
    from mlflow.models import infer_signature

    bench = config.read_json(config.REPORTS_DIR / "onnx_benchmark.json")
    best = bench["served_model"]
    served = next(m for m in bench["models"] if m["run_name"] == best)
    sample = pd.DataFrame({"text": ["I still have not received my new card", "How do I change my PIN?"]})
    with tracking.run(
        "register_serving_bundle",
        params={"source_run": best, "format": "onnx-int8-pyfunc"},
        tags={"stage": "registry"},
    ) as r:
        model = IntentRouterPyfunc()
        model.load_context(type("Ctx", (), {"artifacts": {"bundle": str(config.SERVING_DIR)}})())
        sig = infer_signature(sample, model.predict(None, sample))
        info = mlflow.pyfunc.log_model(
            name="intent_router",
            python_model=IntentRouterPyfunc(),
            artifacts={"bundle": str(config.SERVING_DIR)},
            code_paths=[str(config.REPO_ROOT / "src" / "intent_router")],
            pip_requirements=["onnxruntime", "tokenizers", "numpy", "pandas"],
            signature=sig,
            registered_model_name=config.REGISTERED_MODEL_NAME,
        )
        int8 = served["variants"]["onnx_int8"]
        mlflow.log_metrics(
            {
                "test_accuracy": int8["test_accuracy"],
                "test_macro_f1": int8["test_macro_f1"],
                "latency_ms_p50": int8["latency_ms_p50"],
                "size_mb": int8["size_mb"],
            }
        )
        run_id = r.info.run_id
    client = MlflowClient()
    version = info.registered_model_version
    client.set_registered_model_alias(config.REGISTERED_MODEL_NAME, "champion", version)
    client.set_model_version_tag(config.REGISTERED_MODEL_NAME, version, "source_run", best)
    loaded = mlflow.pyfunc.load_model(f"models:/{config.REGISTERED_MODEL_NAME}@champion")
    smoke = loaded.predict(sample)
    out = {
        "registered_model": config.REGISTERED_MODEL_NAME,
        "version": int(version),
        "alias": "champion",
        "run_id": run_id,
        "source_run": best,
        "model_uri": info.model_uri,
        "smoke_test_predictions": smoke.to_dict(orient="records"),
    }
    config.write_json(config.REPORTS_DIR / "mlflow_registry.json", out)
    print(
        f"[registry] registered {config.REGISTERED_MODEL_NAME} v{version}: {smoke.to_dict(orient='records')}"
    )
    return out
