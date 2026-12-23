"""Pydantic-модели запросов и ответов (Часть 2 ТЗ)."""

from pydantic import BaseModel, Field


class IrisInput(BaseModel):
    """Входные признаки ириса (в сантиметрах, неотрицательные)."""

    sepal_length: float = Field(ge=0, description="Длина чашелистника, см")
    sepal_width: float = Field(ge=0, description="Ширина чашелистника, см")
    petal_length: float = Field(ge=0, description="Длина лепестка, см")
    petal_width: float = Field(ge=0, description="Ширина лепестка, см")

    def to_feature_list(self) -> list[list[float]]:
        """Признаки в том порядке, в котором обучалась модель."""
        return [[self.sepal_length, self.sepal_width, self.petal_length, self.petal_width]]

    model_config = {
        "json_schema_extra": {
            "examples": [{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}]
        }
    }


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
