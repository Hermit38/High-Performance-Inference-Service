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

    def test_infinity_returns_422_not_500(self, client):
        body = '{"sepal_length": 1e999, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}'
        response = client.post(
            "/predict", content=body, headers={"content-type": "application/json"}
        )
        assert response.status_code == 422

    def test_huge_value_returns_422(self, client):
        payload = {**VALID_PAYLOAD, "sepal_length": 1e308}
        response = client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_value_at_upper_bound_is_accepted(self, client):
        # граница le=100 не должна резать валидные большие значения
        payload = {**VALID_PAYLOAD, "sepal_length": 100.0}
        response = client.post("/predict", json=payload)
        assert response.status_code == 200


class TestErrorHandling:
    def test_model_not_loaded_returns_503(self, client, monkeypatch):
        # Имитация состояния "сервис жив, но модель не загружена"
        monkeypatch.setattr("app.model_loader._model", None)
        response = client.post("/predict", json=VALID_PAYLOAD)
        assert response.status_code == 503
        assert response.json() == {"error": "Model is not loaded"}

    def test_unexpected_error_returns_500_json(self, monkeypatch):
        # Непредвиденная ошибка модели -> единый формат 500, без traceback клиенту.
        # Отдельный клиент с raise_server_exceptions=False: middleware FastAPI
        # отдаёт 500-ответ и параллельно пробрасывает исключение для логов —
        # в тесте нас интересует только ответ.
        def broken_predict(features):
            raise ValueError("что-то сломалось внутри модели")

        monkeypatch.setattr("app.main.predict", broken_predict)
        with TestClient(app, raise_server_exceptions=False) as local_client:
            response = local_client.post("/predict", json=VALID_PAYLOAD)
        assert response.status_code == 500
        assert response.json() == {"error": "Internal server error"}


class TestMetrics:
    def test_metrics_schema_and_counters(self, client):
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
