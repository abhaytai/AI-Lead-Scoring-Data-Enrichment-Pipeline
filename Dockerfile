FROM python:3.11-slim

WORKDIR /app

# Install system dependencies (including libgomp for XGBoost)
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create data directories
RUN mkdir -p data/raw data/processed data/output models logs

# Set Python path
ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

# Expose API port
EXPOSE 8000

# Use startup script (seeds data, trains model if needed, starts gunicorn)
RUN chmod +x scripts/start.sh
CMD ["bash", "scripts/start.sh"]
