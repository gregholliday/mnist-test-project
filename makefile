VENV=.venv
PY=$(VENV)/bin/python

.PHONY: venv install train train10 predict docker-build docker-train clean

venv:
	python -m venv $(VENV)

install: venv
	$(VENV)/bin/pip install -U pip
	$(VENV)/bin/pip install -r requirements.txt

train:
	$(PY) -m src.train --epochs 5 --batch-size 128 --seed 42 --device auto

train10:
	$(PY) -m src.train --epochs 10 --batch-size 128 --seed 42 --device auto

predict:
	$(PY) -m src.predict --model models/model.pt --image $(IMG) --device auto

docker-build:
	docker compose build

docker-train:
	docker compose run --rm train

clean:
	rm -rf models/*.pt models/*.json __pycache__ src/__pycache__ .pytest_cache
