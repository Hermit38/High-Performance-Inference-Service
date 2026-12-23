"""Юнит-тесты эндпоинтов FastPredict.

TestClient используется как context manager — так отрабатывает lifespan
и модель загружается до запросов.
"""

import pytest
from fastapi.testclient import TestClient

from app.main import app

VALID_PAYLOAD = {
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2,
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


class TestHealth:
    def test_health_ok(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok", "model_loaded": True}


class TestPredict:
    def test_valid_request(self, client):
        response = client.post("/predict", json=VALID_PAYLOAD)
        assert response.status_code == 200
        body = response.json()
        assert body["prediction"] == 0  # эталонный пример setosa
        assert body["prediction_label"] == "setosa"
        assert 0.0 <= body["confidence"] <= 1.0

    def test_response_schema(self, client):
        response = client.post("/predict", json=VALID_PAYLOAD)
        assert set(response.json()) == {"prediction", "prediction_label", "confidence"}

    def test_negative_value_returns_422(self, client):
        payload = {**VALID_PAYLOAD, "sepal_length": -1.0}
        response = client.post("/predict", json=payload)
        assert response.status_code == 422
        errors = response.json()["detail"]
        assert errors[0]["loc"] == ["body", "sepal_length"]

    def test_missing_fields_returns_422(self, client):
        response = client.post("/predict", json={"sepal_length": 5.1})
        assert response.status_code == 422
        missing = {e["loc"][-1] for e in response.json()["detail"]}
        assert missing == {"sepal_width", "petal_length", "petal_width"}

    def test_wrong_type_returns_422(self, client):
        payload = {**VALID_PAYLOAD, "petal_width": "не число"}
        response = client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_empty_body_returns_422(self, client):
        response = client.post("/predict", json={})
        assert response.status_code == 422


class TestMetrics:
    def test_metrics_schema_and_counters(self, client):
        # Метрики глобальны и накапливают запросы других тестов,
        # поэтому проверяем приращения, а не абсолютные значения
        before = client.get("/metrics").json()
        client.post("/predict", json=VALID_PAYLOAD)
        after = client.get("/metrics").json()

        assert after["total_requests"] >= before["total_requests"] + 1
        assert after["total_errors"] == before["total_errors"]  # валидный запрос не добавил ошибок
        assert after["avg_response_time_ms"] > 0

    def test_errors_are_counted(self, client):
        before = client.get("/metrics").json()["total_errors"]
        client.post("/predict", json={})  # 422
        after = client.get("/metrics").json()["total_errors"]
        assert after == before + 1
