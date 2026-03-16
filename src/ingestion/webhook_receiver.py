"""Webhook receiver for ingesting leads from Meta/website forms."""

from __future__ import annotations

import hashlib
import hmac
from typing import Any, Dict

from config.settings import WEBHOOK_SECRET
from src.ingestion.validator import ValidationResult, validate_and_clean
from src.utils.helpers import generate_uuid
from src.utils.logger import get_logger

logger = get_logger(__name__)


def verify_hmac_signature(payload: bytes, signature: str) -> bool:
    """Verify HMAC-SHA256 signature from webhook source."""
    expected = hmac.new(
        WEBHOOK_SECRET.encode(),
        payload,
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(f"sha256={expected}", signature)


def process_webhook_payload(payload: Dict[str, Any]) -> ValidationResult:
    """Process and validate a webhook payload containing lead data."""
    logger.info("Processing webhook payload")

    # Handle single lead or batch
    if "leads" in payload:
        records = payload["leads"]
    else:
        records = [payload]

    # Ensure each record has a contact_id
    for record in records:
        if not record.get("contact_id"):
            record["contact_id"] = generate_uuid()

    return validate_and_clean(records)
