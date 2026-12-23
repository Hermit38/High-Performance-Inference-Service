FROM python:3.11-slim

WORKDIR /app

# Зависимости отдельным слоем — кэшируются, пока не меняется requirements.txt
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY train_model.py .
COPY app ./app
COPY artifacts ./artifacts

# На случай отсутствия model.pkl в репозитории — обучить при сборке:
# RUN python train_model.py

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
