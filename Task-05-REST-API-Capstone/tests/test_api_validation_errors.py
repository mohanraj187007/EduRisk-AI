"""
Unit & Integration Tests for Input Validation, Missing Fields, Extra Fields & 503 Unloaded State.
"""

from fastapi.testclient import TestClient

from src.api import create_app
from src.api_config import load_api_config
from src.model_registry import ChampionModelManager


def test_missing_required_field_returns_422(api_client, valid_payload):
    bad = dict(valid_payload)
    del bad["purpose"]
    resp = api_client.post("/predict", json=bad)
    assert resp.status_code == 422
    assert resp.json()["error_code"] == "INVALID_INPUT_PAYLOAD"


def test_out_of_range_numeric_fields_return_422(api_client, valid_payload):
    bad_age = dict(valid_payload, age=12.0)
    assert api_client.post("/predict", json=bad_age).status_code == 422

    bad_duration = dict(valid_payload, duration=-5.0)
    assert api_client.post("/predict", json=bad_duration).status_code == 422

    bad_amount = dict(valid_payload, credit_amount=0.0)
    assert api_client.post("/predict", json=bad_amount).status_code == 422


def test_extra_unexpected_field_forbidden_422(api_client, valid_payload):
    bad = dict(valid_payload, unexpected_leak_column="hack")
    assert api_client.post("/predict", json=bad).status_code == 422


def test_empty_batch_rejected_422(api_client):
    assert api_client.post("/predict/batch", json={"records": []}).status_code == 422


def test_unloaded_model_returns_degraded_health_and_503_on_inference(tmp_path, valid_payload):
    mgr = ChampionModelManager(config=load_api_config())
    mgr.load(
        model_path=tmp_path / "nonexistent_champion.joblib",
        summary_path=tmp_path / "nonexistent_summary.json",
    )
    app = create_app(manager=mgr)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "degraded"
        assert health.json()["model_loaded"] is False

        assert client.get("/model/info").status_code == 503
        assert client.post("/predict", json=valid_payload).status_code == 503
        assert client.post("/predict/batch", json={"records": [valid_payload]}).status_code == 503
