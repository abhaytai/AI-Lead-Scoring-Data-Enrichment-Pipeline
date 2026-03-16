"""Central configuration loaded from environment variables."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_DIR = BASE_DIR / "config"
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = Path(os.getenv("MODEL_DIR", str(BASE_DIR / "models")))

# ---------------------------------------------------------------------------
# Google Sheets
# ---------------------------------------------------------------------------
GOOGLE_SERVICE_ACCOUNT_JSON = os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON", "")
GOOGLE_SHEET_ID = os.getenv("GOOGLE_SHEET_ID", "")
RAW_CONTACTS_TAB = os.getenv("RAW_CONTACTS_TAB", "Raw Contacts")
SCORES_OUTPUT_TAB = os.getenv("SCORES_OUTPUT_TAB", "Lead Scores")

# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------
DATABASE_URL = os.getenv(
    "DATABASE_URL", f"sqlite:///{DATA_DIR / 'lead_scoring.db'}"
)

# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))
API_KEY = os.getenv("API_KEY", "changeme")
WEBHOOK_SECRET = os.getenv("WEBHOOK_SECRET", "changeme")

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
MODEL_VERSION = os.getenv("MODEL_VERSION", "1.0.0")

_raw_weights = os.getenv("ENSEMBLE_WEIGHTS", "0.5,0.3,0.2")
ENSEMBLE_WEIGHTS: List[float] = [float(w) for w in _raw_weights.split(",")]

# ---------------------------------------------------------------------------
# Scoring thresholds
# ---------------------------------------------------------------------------
SCORE_THRESHOLD_HOT = float(os.getenv("SCORE_THRESHOLD_HOT", "0.70"))
SCORE_THRESHOLD_WARM = float(os.getenv("SCORE_THRESHOLD_WARM", "0.40"))

# ---------------------------------------------------------------------------
# Integrations
# ---------------------------------------------------------------------------
SLACK_WEBHOOK_URL = os.getenv("SLACK_WEBHOOK_URL", "")
WHATSAPP_API_URL = os.getenv("WHATSAPP_API_URL", "")
WHATSAPP_API_TOKEN = os.getenv("WHATSAPP_API_TOKEN", "")

# ---------------------------------------------------------------------------
# Observability
# ---------------------------------------------------------------------------
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
SENTRY_DSN = os.getenv("SENTRY_DSN", "")
