"""Shared utility helpers."""

from __future__ import annotations

import hashlib
import re
import uuid
from datetime import datetime
from typing import Any, Dict, Optional


def generate_uuid() -> str:
    """Generate a UUID4 string."""
    return str(uuid.uuid4())


def compute_dedup_hash(phone: str, email: Optional[str] = None) -> str:
    """Create a SHA-256 hash from phone + email for deduplication."""
    raw = f"{phone.strip().lower()}|{(email or '').strip().lower()}"
    return hashlib.sha256(raw.encode()).hexdigest()


def normalize_phone(phone: str) -> str:
    """Normalize phone number to E.164 format (Indian)."""
    digits = re.sub(r"[^\d]", "", phone)
    if digits.startswith("91") and len(digits) == 12:
        return f"+{digits}"
    if digits.startswith("0") and len(digits) == 11:
        return f"+91{digits[1:]}"
    if len(digits) == 10:
        return f"+91{digits}"
    return f"+{digits}" if not phone.startswith("+") else phone


def normalize_email(email: Optional[str]) -> Optional[str]:
    """Lowercase and strip email."""
    if not email:
        return None
    return email.strip().lower()


def normalize_name(name: str) -> str:
    """Title-case and strip name."""
    return name.strip().title()


def is_valid_email(email: str) -> bool:
    """Basic RFC 5322 email validation."""
    pattern = r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$"
    return bool(re.match(pattern, email))


def is_valid_phone(phone: str) -> bool:
    """Validate E.164 phone format."""
    pattern = r"^\+\d{10,15}$"
    return bool(re.match(pattern, phone))


def parse_datetime(value: Any) -> Optional[datetime]:
    """Parse ISO 8601 datetime string."""
    if isinstance(value, datetime):
        return value
    if not value or str(value).strip() == "":
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return None


def classify_tier(score: float, hot: float = 0.70, warm: float = 0.40) -> str:
    """Classify score into tier."""
    if score >= hot:
        return "HOT"
    if score >= warm:
        return "WARM"
    return "COLD"


def tier_action(tier: str) -> str:
    """Return recommended action for tier."""
    actions = {
        "HOT": "Priority call within 24 hours",
        "WARM": "Nurture via WhatsApp + email sequence",
        "COLD": "Add to long-term drip campaign",
    }
    return actions.get(tier, "Unknown tier")


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Safe division avoiding ZeroDivisionError."""
    if denominator == 0:
        return default
    return numerator / denominator
