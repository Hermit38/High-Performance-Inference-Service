PY := .venv/Scripts/python
# Для Linux/macOS заменить на: PY := .venv/bin/python

.PHONY: install train run test test-load docker-build docker-run

install:
	python -m venv .venv
	$(PY) -m pip install -r requirements.txt

train:
	$(PY) train_model.py

run:
	$(PY) -m uvicorn app.main:app --port 8000 --reload

test:
	$(PY) -m pytest tests/ -v

test-load:
	$(PY) -m locust -f load_test/locustfile.py --headless \
		-u 50 -r 10 -t 1m --host http://127.0.0.1:8000

docker-build:
	docker build -t fast-predict .

docker-run:
	docker run --rm -p 8000:8000 fast-predict
