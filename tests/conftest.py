"""Shared pytest fixtures."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

# Add project root to path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("DATABASE_URL", "sqlite:///test_lead_scoring.db")
os.environ.setdefault("LOG_LEVEL", "WARNING")
os.environ.setdefault("API_KEY", "test-api-key")
os.environ.setdefault("WEBHOOK_SECRET", "test-webhook-secret")

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture
def sample_contacts() -> List[Dict[str, Any]]:
    """Load 50 sample contacts from fixtures."""
    with open(FIXTURES_DIR / "sample_contacts.json") as f:
        return json.load(f)


@pytest.fixture
def single_valid_contact() -> Dict[str, Any]:
    """A single valid contact record."""
    return {
        "contact_id": "test-uuid-001",
        "full_name": "Rahul Shetty",
        "email": "rahul.shetty@gmail.com",
        "phone": "+919876543210",
        "city": "Mumbai",
        "state": "Maharashtra",
        "source_channel": "referral",
        "course_interest": "BMS",
        "inquiry_date": "2025-12-15T10:30:00",
        "last_interaction": "2026-01-10T14:00:00",
        "interaction_count": 5,
        "brochure_downloaded": True,
        "whatsapp_opted_in": True,
        "parent_contacted": True,
        "previous_score": 0.65,
    }


@pytest.fixture
def invalid_contact() -> Dict[str, Any]:
    """A contact with missing required fields."""
    return {
        "contact_id": "test-uuid-invalid",
        "email": "bad-email",
        "city": "Mumbai",
    }


@pytest.fixture
def db_session():
    """Create a test database session."""
    from src.utils.db import Base, engine, SessionLocal
    Base.metadata.create_all(bind=engine)
    session = SessionLocal()
    yield session
    session.close()
    Base.metadata.drop_all(bind=engine)


@pytest.fixture
def api_client():
    """Flask test client."""
    from src.delivery.api_server import app, create_app
    create_app()
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client
