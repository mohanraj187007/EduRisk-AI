"""
Integration Tests for Task 05 FastAPI Endpoints, Probabilities, Batching & Human-Review Flags.
"""

import numpy as np


def test_health_model_info_and_openapi_docs(api_client):
    health = api_client.get("/health")
    assert health.status_code == 200
    h_json = health.json()
    assert h_json["status"] == "healthy"
    assert h_json["model_loaded"] is True

    info = api_client.get("/model/info")
    assert info.status_code == 200
    i_json = info.json()
    assert i_json["champion_model"] == "Logistic Regression"
    assert len(i_json["expected_features"]) == 20
    assert i_json["human_review_band"] == [0.40, 0.60]

    assert api_client.get("/openapi.json").status_code == 200
    assert api_client.get("/docs").status_code == 200


def test_single_predict_valid_and_probability_bounds(api_client, valid_payload):
    resp = api_client.post("/predict", json=valid_payload)
    assert resp.status_code == 200
    data = resp.json()

    assert data["applicant_id"] == "APP_9001"
    assert data["predicted_class"] in (0, 1)
    assert data["predicted_label"] in ("Low Risk (0)", "High Risk (1)")
    probs = data["probabilities"]
    assert np.isclose(probs["low_risk"] + probs["high_risk"], 1.0, atol=1e-3)
    assert np.isclose(data["confidence"], max(probs["low_risk"], probs["high_risk"]), atol=1e-4)
    assert isinstance(data["human_review_required"], bool)
    assert data["missing_features_imputed"] == 0


def test_single_predict_handles_unseen_categories_and_missing_optional_fields(api_client, valid_payload):
    payload = dict(valid_payload)
    payload["purpose"] = "unseen_space_scholarship"
    payload["employment"] = None
    payload["credit_amount"] = None
    payload["housing"] = None

    resp = api_client.post("/predict", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["missing_features_imputed"] == 3
    assert np.isclose(data["probabilities"]["low_risk"] + data["probabilities"]["high_risk"], 1.0, atol=1e-3)


def test_predict_triggers_human_review_on_excessive_missingness(api_client, valid_payload):
    payload = dict(valid_payload)
    for col in ("duration", "credit_amount", "savings_status", "employment", "residence_since", "housing"):
        payload[col] = None

    resp = api_client.post("/predict", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["missing_features_imputed"] == 6
    assert data["human_review_required"] is True
    assert "missingness" in data["human_review_reason"].lower()


def test_batch_predict_endpoint(api_client, valid_payload):
    rec1 = dict(valid_payload, applicant_id="B1")
    rec2 = dict(valid_payload, applicant_id="B2", purpose="unseen_category_xyz", employment=None)
    rec3 = dict(valid_payload, applicant_id="B3", duration=60.0, credit_amount=12000.0)

    resp = api_client.post("/predict/batch", json={"records": [rec1, rec2, rec3]})
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 3
    assert len(data["predictions"]) == 3
    assert [p["applicant_id"] for p in data["predictions"]] == ["B1", "B2", "B3"]
