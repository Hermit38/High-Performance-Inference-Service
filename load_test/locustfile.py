"""Сценарий нагрузочного тестирования FastPredict (Часть 5 ТЗ).

Запуск (headless, 50 пользователей, 1 минута):
    locust -f load_test/locustfile.py --headless \
        -u 50 -r 10 -t 1m --host http://127.0.0.1:8001

Нагрузка: ~1 RPS на пользователя -> ~50 RPS суммарно.
При 10 RPS на пользователя (500 RPS) вариант А (без тредпула, потолок ~10 RPS)
вырождается в таймауты вместо сравнения latency, поэтому нагрузка снижена
до уровня, на котором обе конфигурации завершают тест.
"""

from locust import HttpUser, between, task

PAYLOAD = {
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2,
}


class PredictUser(HttpUser):
    wait_time = between(0.9, 1.1)  # ~1 запрос/с на пользователя

    @task
    def predict(self) -> None:
        # timeout ограничивает ожидание при перегрузке сервера:
        # превышение засчитывается как ошибка, а не зависший поток
        self.client.post("/predict", json=PAYLOAD, timeout=30)
