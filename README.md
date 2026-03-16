# AI Lead Scoring & Data Enrichment Pipeline

Production-grade predictive lead scoring system for education marketing (admissions conversion for Bunts Sangha Mumbai colleges: RPH, UKS, ALC).

## Deploy

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/abhaytai/AI-Lead-Scoring-Data-Enrichment-Pipeline)

One-click deploy with free PostgreSQL database included. The app auto-generates seed data and trains the ML model on first startup.

## Architecture

```
Raw Contacts → Validation → Feature Engineering (16 features) → ML Ensemble → Scored Leads
     ↑              ↓                    ↓                           ↓            ↓
Google Sheets   Dedup/Clean    Temporal+Channel+Geo+Engagement   XGB+RF+LR    Sheets/API
CSV/Webhook     Normalize      Course Demand + RFM               SHAP         Alerts
```

## Quick Start

```bash
# Install dependencies
make install

# Generate 1000 synthetic contacts
make seed

# Train the ensemble model
make train

# Run tests
make test

# Start API server (development)
make run-dev

# Start with Docker (production)
make docker-up
```

## Scoring Tiers

| Tier | Score Range | Action |
|------|-----------|--------|
| HOT  | >= 0.70   | Priority call within 24 hours |
| WARM | 0.40-0.69 | Nurture via WhatsApp + email sequence |
| COLD | < 0.40    | Add to long-term drip campaign |

## ML Ensemble

- **XGBoost** (weight: 0.5): 200 trees, max_depth=5
- **Random Forest** (weight: 0.3): 150 trees, balanced classes
- **Logistic Regression** (weight: 0.2): L2 regularized, balanced

Training: SMOTE oversampling, Platt calibration, 5-fold stratified CV.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/score` | Score single lead |
| POST | `/api/v1/score/batch` | Score up to 500 leads |
| GET | `/api/v1/scores/{id}` | Retrieve stored score |
| POST | `/api/v1/pipeline/run` | Trigger full pipeline |
| GET | `/api/v1/pipeline/status/{id}` | Check run status |
| GET | `/api/v1/model/metrics` | Model performance |
| POST | `/api/v1/webhook/ingest` | Receive leads (HMAC) |
| GET | `/api/v1/health` | Health check |

Auth: `Authorization: Bearer <API_KEY>`. Webhook: HMAC-SHA256 via `X-Signature-256` header.

## Environment Variables

Copy `.env.example` to `.env` and configure. See the file for all available settings.

## Project Structure

```
ai-lead-scoring-pipeline/
├── config/            # Settings, feature config, model config, geo data
├── src/
│   ├── ingestion/     # CSV, Sheets, webhook loaders + validator
│   ├── enrichment/    # 16 engineered features across 5 modules
│   ├── scoring/       # XGB/RF/LR ensemble, SHAP explainer, evaluator
│   ├── delivery/      # Flask API, Sheets writer, Slack/WhatsApp alerts
│   └── utils/         # Logger, database, helpers
├── tests/             # Pytest suite with fixtures
├── scripts/           # Seed data generator, training script
├── models/            # Serialized model artifacts
├── data/              # Raw, processed, output data
└── notebooks/         # EDA and analysis notebooks
```
