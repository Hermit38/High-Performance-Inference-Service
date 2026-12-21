"""Обучение и сохранение модели FastPredict (Часть 1 ТЗ).

Запуск: python train_model.py
Результат: artifacts/model.pkl + замер времени одного предсказания.

Версии библиотек (важно для воспроизводимости — pickle-модель
чувствительна к версии sklearn):
    scikit-learn==1.5.2
    joblib==1.4.2

Входные признаки (датасет Iris, 4 признака в сантиметрах):
    0. sepal length (длина чашелистника)
    1. sepal width  (ширина чашелистника)
    2. petal length (длина лепестка)
    3. petal width  (ширина лепестка)
Целевая переменная: вид ириса — 0 (setosa), 1 (versicolor), 2 (virginica).
"""

import time
import warnings
from pathlib import Path

import joblib

# scipy >= 1.14 передаёт в lbfgs неизвестную опцию iprint — предупреждение безвредно
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
warnings.filterwarnings("ignore", message=".*iprint.*")
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

MODEL_PATH = Path(__file__).parent / "artifacts" / "model.pkl"


def train() -> None:
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=42
    )

    model = LogisticRegression(max_iter=200)
    model.fit(X_train, y_train)
    print(f"Точность на тестовой выборке: {model.score(X_test, y_test):.3f}")

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Модель сохранена: {MODEL_PATH}")


def predict_raw(input_data: list[list[float]]) -> list[int]:
    """Загружает модель из файла и делает предсказание."""
    model = joblib.load(MODEL_PATH)
    return model.predict(input_data).tolist()


if __name__ == "__main__":
    train()

    sample = [[5.1, 3.5, 1.4, 0.2]]  # классический пример setosa
    start = time.perf_counter()
    prediction = predict_raw(sample)
    elapsed_ms = (time.perf_counter() - start) * 1000
    print(f"Предсказание для {sample}: {prediction}")
    print(f"Время одного предсказания (включая загрузку модели): {elapsed_ms:.2f} мс")
