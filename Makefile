.PHONY: install test lint run docker-build docker-up train score seed clean

install:
	pip install -r requirements.txt

test:
	PYTHONPATH=. pytest tests/ -v --tb=short

lint:
	python -m py_compile config/settings.py
	python -m py_compile src/utils/logger.py
	python -m py_compile src/utils/db.py
	python -m py_compile src/utils/helpers.py
	python -m py_compile src/ingestion/validator.py
	python -m py_compile src/enrichment/feature_engine.py
	python -m py_compile src/scoring/trainer.py
	python -m py_compile src/scoring/predictor.py
	python -m py_compile src/delivery/api_server.py

run:
	PYTHONPATH=. gunicorn --bind 0.0.0.0:8000 --workers 4 --timeout 120 "src.delivery.api_server:create_app()"

run-dev:
	PYTHONPATH=. python -m src.delivery.api_server

seed:
	PYTHONPATH=. python scripts/seed_data.py

train:
	PYTHONPATH=. python scripts/train_model.py

score:
	PYTHONPATH=. python -c "from src.scoring.ensemble import score_leads; print('Score pipeline ready')"

docker-build:
	docker build -t ai-lead-scoring .

docker-up:
	docker-compose up -d

docker-down:
	docker-compose down

clean:
	rm -rf __pycache__ .pytest_cache
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
