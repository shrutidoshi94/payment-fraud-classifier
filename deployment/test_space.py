import json

import pytest
from fastapi.testclient import TestClient

from deployment.space import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    model = tmp_path / "model.json"
    model.write_text(json.dumps({
        "model": "test-model", "intercept": 0, "amount_mean": 100, "amount_scale": 10,
        "amount_weight": 1, "product_weights": {"W": 0, "C": 1},
    }))
    monkeypatch.setattr(app, "MODEL", model)
    return TestClient(app.app)


def test_form_health_and_ordered_scores(client):
    assert "Score payment" in client.get("/").text
    assert client.get("/health").json() == {"status": "ok", "model": "test-model"}
    response = client.post("/predict", json={"payments": [
        {"amount": 100, "product_code": "W"}, {"amount": 100, "product_code": "C"},
    ]})
    assert response.status_code == 200
    scores = response.json()["predictions"]
    assert scores[0]["fraud_score"] == 0.5 < scores[1]["fraud_score"] < 1


@pytest.mark.parametrize("payments", [[], [{"amount": -1, "product_code": "W"}],
                                     [{"amount": 10, "product_code": "unknown"}],
                                     [{"amount": 10, "product_code": "W", "card": "test"}],
                                     [{"amount": 10, "product_code": "W"}] * 101])
def test_invalid_requests(client, payments):
    assert client.post("/predict", json={"payments": payments}).status_code == 422


def test_missing_model_returns_unavailable(client, monkeypatch, tmp_path):
    monkeypatch.setattr(app, "MODEL", tmp_path / "missing.json")
    assert client.get("/health").status_code == 503
