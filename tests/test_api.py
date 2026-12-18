from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)

VALID = {"zone": 161, "hour": 18, "dow": 4, "lag_1": 120, "lag_24": 110, "lag_168": 115, "roll_3": 118}


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_predict_returns_non_negative_number():
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    assert r.json()["predicted_demand"] >= 0


def test_predict_rejects_invalid_hour():
    r = client.post("/predict", json={**VALID, "hour": 30})
    assert r.status_code == 422