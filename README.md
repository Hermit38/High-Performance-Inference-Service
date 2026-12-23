# FastPredict — High-Performance Inference Service

Микросервис для быстрого ML-инференса: модель (LogisticRegression на Iris)
загружается один раз при старте, запросы обрабатываются параллельно,
сервис отдаёт метрики производительности.

## Структура

```
├── app/
│   ├── main.py            # Точка входа FastAPI (lifespan, эндпоинты, middleware)
│   ├── model_loader.py    # Загрузка модели (joblib, один раз при старте)
│   ├── schemas.py         # Pydantic-модели запросов/ответов
│   └── metrics.py         # Сбор метрик (threading.Lock)
├── artifacts/
│   └── model.pkl          # Обученная модель (scikit-learn==1.5.2)
├── tests/
│   └── test_api.py        # Юнит-тесты эндпоинтов (pytest)
├── load_test/
│   └── locustfile.py      # Сценарий нагрузочного тестирования
├── train_model.py         # Скрипт обучения (запускается отдельно)
└── requirements.txt
```

## Быстрый старт

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python train_model.py                          # обучить и сохранить модель
uvicorn app.main:app --port 8000               # запустить сервис
```

Те же шаги через Makefile (`make install`, `make train`, `make run`,
`make test`, `make test-load`, `make docker-build`, `make docker-run`).

Документация API (Swagger): http://localhost:8000/docs

## Docker

```bash
docker build -t fast-predict .
docker run --rm -p 8000:8000 fast-predict
```

Образ на `python:3.11-slim`, модель (`artifacts/model.pkl`) копируется
внутрь; если её нет — раскомментируйте `RUN python train_model.py`
в Dockerfile, чтобы обучить при сборке. Встроен `HEALTHCHECK` по `/health`.

## API

| Метод | Путь | Описание |
|---|---|---|
| POST | `/predict` | Предсказание вида ириса: `{"sepal_length", "sepal_width", "petal_length", "petal_width"}` → `{"prediction", "prediction_label", "confidence"}` |
| GET | `/health` | `{"status": "ok", "model_loaded": true}` |
| GET | `/metrics` | Счётчик запросов, ошибок, среднее время ответа |

Неверные данные (отрицательные/нечисловые/пропущенные признаки) → `422 Unprocessable Entity` с указанием поля.

## Concurrency: вариант А vs вариант Б

CPU-bound inference в `async def` блокирует event loop. В `app/main.py`
оба варианта рядом, один закомментирован:

- **Вариант А** — прямой вызов `predict()` в асинхронном эндпоинте;
- **Вариант Б** (активен) — `await run_in_threadpool(predict, ...)`.

Для демонстрации эффекта inference замедлен до ~0.1 с
(`SIMULATED_INFERENCE_SECONDS` в `app/main.py`) — реальный
LogisticRegression считает ~1.6 мс, на такой скорости блокировка не видна.

## Тесты

```bash
pytest tests/ -v          # 9 тестов: health, predict, валидация 422, метрики
```

## Нагрузочное тестирование

```bash
locust -f load_test/locustfile.py --headless \
    -u 50 -r 10 -t 1m --host http://127.0.0.1:8001
```

Нагрузка: 50 пользователей, ~1 RPS на пользователя (~50 RPS суммарно),
1 минута. Нагрузка снижена относительно ТЗ (10 RPS/пользователя): при
500 RPS вариант А вырождается в таймауты вместо сравнения latency.

## Performance Benchmarks

Замерено локально (Windows, Python 3.13, uvicorn 1 воркер, inference ~0.1 с),
50 пользователей, ~50 RPS, 1 минута:

| Конфигурация | Запросов | RPS | Median | P95 | Max | Ошибки |
|---|---|---|---|---|---|---|
| Вариант А (без тредпула) | 583 | 9.9 | **4000 мс** | **4400 мс** | 9376 мс | 0 |
| Вариант Б (run_in_threadpool) | 2623 | 43.9 | **100 мс** | **110 мс** | 146 мс | 0 |

Честный вывод: без тредпула P95 был **4400 мс**, с тредпулом стал **110 мс**
(ускорение ~40× по P95, ~4.5× по пропускной способности). Вариант А упёрся
в потолок ~10 RPS (0.1 с на запрос, последовательная обработка), очередь
росла всю минуту — медиана 4 с и max 9.4 с это время ожидания в очереди,
а не время инференса.
