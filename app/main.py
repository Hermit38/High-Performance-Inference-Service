"""Точка входа FastAPI (Часть 2 ТЗ).

Запуск: uvicorn app.main:app --reload
Документация API: http://localhost:8000/docs
"""

import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from app.metrics import metrics
from app.model_loader import (
    CLASS_LABELS,
    ModelNotLoadedError,
    get_model,
    is_model_loaded,
    load_model,
)
from app.schemas import HealthResponse, IrisInput, MetricsResponse, PredictionResponse

logger = logging.getLogger("fast_predict")

# Легенда ТЗ: модель считает ~0.1 с. Реальный inference LogisticRegression
# занимает ~1-2 мс, поэтому для демонстрации concurrency (Часть 3 ТЗ)
# добавляем искусственную CPU-bound нагрузку. Блокирующий time.sleep
# здесь имитирует тяжёлые вычисления (GIL не отпускается "честной" работой,
# но для демонстрации блокировки event loop эффект тот же).
SIMULATED_INFERENCE_SECONDS = 0.1


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Модель грузится один раз при старте, а не при каждом запросе
    load_model()
    yield


app = FastAPI(title="FastPredict", version="0.1.0", lifespan=lifespan)


@app.middleware("http")
async def measure_response_time(request: Request, call_next):
    """Замеряет время обработки каждого запроса и пишет в метрики."""
    start = time.perf_counter()
    response = await call_next(request)
    metrics.record_request(time.perf_counter() - start, response.status_code)
    return response


def predict(features: list[list[float]]) -> tuple[int, float]:
    """Синхронный вызов модели: предсказанный класс и его вероятность."""
    model = get_model()
    prediction = int(model.predict(features)[0])
    confidence = float(model.predict_proba(features)[0][prediction])
    time.sleep(SIMULATED_INFERENCE_SECONDS)  # имитация тяжёлого inference
    return prediction, confidence


@app.post("/predict", response_model=PredictionResponse)
async def make_prediction(data: IrisInput) -> PredictionResponse:
    # Неверный JSON или отрицательные признаки отсекаются pydantic -> 422

    # Вариант А (простой): прямой вызов блокирующей функции в async-коде.
    # Пока predict() выполняется, event loop стоит — все остальные запросы ждут.
    # Замер: 10 параллельных запросов -> 1.02 с (последовательная обработка).
    # prediction, confidence = predict(data.to_feature_list())

    # Вариант Б (правильный для CPU-bound): вынос блокирующего вызова
    # в пул потоков. Event loop свободен и обслуживает другие запросы,
    # пока потоки выполняют inference.
    prediction, confidence = await run_in_threadpool(predict, data.to_feature_list())
    return PredictionResponse(
        prediction=prediction,
        prediction_label=CLASS_LABELS[prediction],
        confidence=confidence,
    )


@app.exception_handler(ModelNotLoadedError)
async def model_not_loaded_handler(request: Request, exc: ModelNotLoadedError) -> JSONResponse:
    # Сервис жив, но не готов: 503, а не 500
    return JSONResponse(status_code=503, content={"error": "Model is not loaded"})


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    # Клиенту — единый формат без внутренностей, диагностика — в лог
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"error": "Internal server error"})


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(status="ok", model_loaded=is_model_loaded())


@app.get("/metrics", response_model=MetricsResponse)
async def get_metrics() -> MetricsResponse:
    return MetricsResponse(**metrics.snapshot())
