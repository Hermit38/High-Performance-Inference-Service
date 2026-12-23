"""Точка входа FastAPI (Часть 2 ТЗ).

Запуск: uvicorn app.main:app --reload
Документация API: http://localhost:8000/docs
"""

import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from starlette.concurrency import run_in_threadpool

from app.model_loader import CLASS_LABELS, get_model, load_model
from app.schemas import IrisInput, PredictionResponse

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
