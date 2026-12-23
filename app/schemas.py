"""Pydantic-модели запросов и ответов (Часть 2 ТЗ)."""

import math
from typing import Annotated

from pydantic import BaseModel, BeforeValidator, Field


def _replace_non_finite(value: object) -> object:
    """inf/NaN -> None.

    Если просто запретить inf (allow_inf_nan=False или le), pydantic
    вернёт 422 с inf в теле ошибки, и FastAPI упадёт при сериализации
    этого тела. Замена на None переносит ошибку на этап проверки типа,
    где input уже JSON-совместим.
    """
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


class IrisInput(BaseModel):
    """Входные признаки ириса (в сантиметрах, неотрицательные).

    Верхний предел le=100 отсекает значения, бессмысленные
    для признаков в сантиметрах (раньше 1e308 давал 200 с confidence=1.0).
    """

    sepal_length: Annotated[float, BeforeValidator(_replace_non_finite)] = Field(
        ge=0, le=100, description="Длина чашелистника, см"
    )
    sepal_width: Annotated[float, BeforeValidator(_replace_non_finite)] = Field(
        ge=0, le=100, description="Ширина чашелистника, см"
    )
    petal_length: Annotated[float, BeforeValidator(_replace_non_finite)] = Field(
        ge=0, le=100, description="Длина лепестка, см"
    )
    petal_width: Annotated[float, BeforeValidator(_replace_non_finite)] = Field(
        ge=0, le=100, description="Ширина лепестка, см"
    )

    model_config = {
        "json_schema_extra": {
            "examples": [{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}]
        }
    }

    def to_feature_list(self) -> list[list[float]]:
        """Признаки в том порядке, в котором обучалась модель."""
        return [[self.sepal_length, self.sepal_width, self.petal_length, self.petal_width]]


class PredictionResponse(BaseModel):
    """Ответ сервиса: класс и уверенность модели."""

    prediction: int = Field(description="Класс: 0 (setosa), 1 (versicolor), 2 (virginica)")
    prediction_label: str = Field(description="Название вида")
    confidence: float = Field(ge=0, le=1, description="Вероятность предсказанного класса")


class HealthResponse(BaseModel):
    """Состояние сервиса."""

    status: str
    model_loaded: bool


class MetricsResponse(BaseModel):
    """Статистика запросов."""

    total_requests: int
    total_errors: int
    avg_response_time_ms: float
