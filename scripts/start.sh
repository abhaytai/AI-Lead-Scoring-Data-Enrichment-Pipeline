#!/bin/bash
set -e

echo "=== AI Lead Scoring Pipeline - Starting ==="

# Initialize database
python -c "from src.utils.db import init_db; init_db()"
echo "Database initialized."

# Train model if not exists
if [ ! -f "models/ensemble_v${MODEL_VERSION:-1.0.0}.joblib" ]; then
    echo "No trained model found. Training on seed data..."
    python scripts/seed_data.py
    python scripts/train_model.py
    echo "Model trained successfully."
else
    echo "Model already exists. Skipping training."
fi

echo "Starting API server on port ${PORT:-8000}..."
exec gunicorn --bind "0.0.0.0:${PORT:-8000}" --workers 2 --timeout 120 "src.delivery.api_server:create_app()"
