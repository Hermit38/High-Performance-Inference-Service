"""Сбор метрик сервиса (Часть 4 ТЗ).

Запросы к /predict выполняются в потоках (run_in_threadpool), а middleware —
в event loop, поэтому все обновления статистики защищены threading.Lock.
"""

import threading


class MetricsCollector:
    """Потокобезопасное хранилище статистики запросов."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._total_requests = 0
        self._total_errors = 0
        self._total_response_time = 0.0

    def record_request(self, response_time: float, status_code: int) -> None:
        with self._lock:
            self._total_requests += 1
            self._total_response_time += response_time
            if status_code >= 400:
                self._total_errors += 1

    def snapshot(self) -> dict:
        with self._lock:
            avg = (
                self._total_response_time / self._total_requests
                if self._total_requests
                else 0.0
            )
            return {
                "total_requests": self._total_requests,
                "total_errors": self._total_errors,
                "avg_response_time_ms": round(avg * 1000, 2),
            }


metrics = MetricsCollector()
