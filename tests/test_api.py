import pytest
from fastapi.testclient import TestClient

from app.main import app

SAMPLE = [14.23, 1.71, 2.43, 15.6, 127.0, 2.8, 3.06, 0.28, 2.29, 5.64, 1.04, 3.92, 1065.0]


@pytest.fixture
def client(model_dir, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(model_dir / "model.joblib"))
    with TestClient(app) as c:
        yield c


@pytest.fixture
def client_no_model(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    with TestClient(app) as c:
        yield c


def test_health_with_model(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True}


def test_health_without_model(client_no_model):
    r = client_no_model.get("/health")
    assert r.status_code == 200
    assert r.json()["model_loaded"] is False


def test_predict(client):
    r = client.post("/predict", json={"features": SAMPLE})
    assert r.status_code == 200
    body = r.json()
    assert body["class_id"] in (0, 1, 2)
    assert body["class_name"] == f"cultivar_{body['class_id']}"
    assert 0.0 <= body["probability"] <= 1.0
    assert body["model_build"] == "pytest"


def test_predict_wrong_feature_count(client):
    r = client.post("/predict", json={"features": [1.0, 2.0]})
    assert r.status_code == 422


def test_predict_invalid_payload(client):
    r = client.post("/predict", json={"features": "abc"})
    assert r.status_code == 422


def test_predict_without_model(client_no_model):
    r = client_no_model.post("/predict", json={"features": SAMPLE})
    assert r.status_code == 503


def test_info(client):
    r = client.get("/info")
    assert r.status_code == 200
    body = r.json()
    assert len(body["features"]) == 13
    assert "accuracy" in body["metrics"]
