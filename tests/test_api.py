from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert "model_loaded" in r.json()


def test_predict_rejects_short_text():
    r = client.post("/predict", json={"text": "short"})
    assert r.status_code == 422

    

def test_metrics_endpoint():
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "fakenews_predictions" in r.text