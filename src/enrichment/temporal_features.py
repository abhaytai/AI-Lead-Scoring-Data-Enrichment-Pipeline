"""Temporal feature engineering."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict

from src.utils.helpers import safe_divide
from src.utils.logger import get_logger

logger = get_logger(__name__)


def compute_temporal_features(record: Dict[str, Any]) -> Dict[str, Any]:
    """Compute time-based features for a contact record."""
    now = datetime.utcnow()

    inquiry_date = record.get("inquiry_date")
    last_interaction = record.get("last_interaction")
    interaction_count = int(record.get("interaction_count", 0))

    # Days since inquiry
    if inquiry_date and isinstance(inquiry_date, datetime):
        days_since_inquiry = max((now - inquiry_date).total_seconds() / 86400, 0)
    else:
        days_since_inquiry = 999.0

    # Days since last touch
    if last_interaction and isinstance(last_interaction, datetime):
        days_since_last_touch = max((now - last_interaction).total_seconds() / 86400, 0)
    else:
        days_since_last_touch = days_since_inquiry

    # Interaction velocity
    interaction_velocity = safe_divide(
        interaction_count, max(days_since_inquiry, 1.0)
    )

    record["days_since_inquiry"] = round(days_since_inquiry, 2)
    record["days_since_last_touch"] = round(days_since_last_touch, 2)
    record["interaction_velocity"] = round(interaction_velocity, 4)

    return record
