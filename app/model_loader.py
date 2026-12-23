"""Загрузка ML-модели (Часть 2 ТЗ).

Модель загружается из artifacts/model.pkl ОДИН раз при старте сервиса
и хранится в module-level переменной — не при каждом запросе.
"""

from pathlib import Path

import joblib
from sklearn.base import BaseEstimator

MODEL_PATH = Path(__file__).parent.parent / "artifacts" / "model.pkl"

# Названия классов в том порядке, в котором их кодирует Iris
CLASS_LABELS = ["setosa", "versicolor", "virginica"]

_model: BaseEstimator | None = None


class ModelNotLoadedError(RuntimeError):
    """Модель не загружена: сервис жив, но не готов (клиенту — 503)."""


def load_model(path: Path = MODEL_PATH) -> BaseEstimator:
    """Загружает модель с диска и сохраняет в глобальную переменную."""
    global _model
    _model = joblib.load(path)
    return _model


def get_model() -> BaseEstimator:
    """Возвращает загруженную модель. Падает, если startup не отработал."""
    if _model is None:
        raise ModelNotLoadedError("Модель не загружена: сервис запущен без lifespan-инициализации")
    return _model


def is_model_loaded() -> bool:
    return _model is not None
