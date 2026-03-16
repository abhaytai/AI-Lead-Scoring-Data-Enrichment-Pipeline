"""Engagement and behavioral feature engineering."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict

from src.utils.logger import get_logger

logger = get_logger(__name__)

ENGAGEMENT_WEIGHTS = {
    "brochure": 0.25,
    "whatsapp": 0.20,
    "parent": 0.35,
    "multi_touch": 0.20,
}

MULTI_TOUCH_THRESHOLD = 3


def compute_engagement_features(record: Dict[str, Any]) -> Dict[str, Any]:
    """Compute engagement features."""
    brochure = 1 if record.get("brochure_downloaded") else 0
    whatsapp = 1 if record.get("whatsapp_opted_in") else 0
    parent = 1 if record.get("parent_contacted") else 0
    multi_touch = 1 if int(record.get("interaction_count", 0)) >= MULTI_TOUCH_THRESHOLD else 0

    composite = (
        brochure * ENGAGEMENT_WEIGHTS["brochure"]
        + whatsapp * ENGAGEMENT_WEIGHTS["whatsapp"]
        + parent * ENGAGEMENT_WEIGHTS["parent"]
        + multi_touch * ENGAGEMENT_WEIGHTS["multi_touch"]
    )

    record["brochure_engagement"] = brochure
    record["whatsapp_opt_in_flag"] = whatsapp
    record["parent_involvement"] = parent
    record["multi_touch_flag"] = multi_touch
    record["composite_engagement"] = round(composite, 4)

    # Behavioral: weekend inquiry
    inquiry_date = record.get("inquiry_date")
    if isinstance(inquiry_date, datetime):
        record["weekend_inquiry"] = 1 if inquiry_date.weekday() >= 5 else 0
        hour = inquiry_date.hour
        if 6 <= hour < 12:
            record["time_of_day_bucket"] = "morning"
        elif 12 <= hour < 17:
            record["time_of_day_bucket"] = "afternoon"
        else:
            record["time_of_day_bucket"] = "evening"
    else:
        record["weekend_inquiry"] = 0
        record["time_of_day_bucket"] = "afternoon"

    return record
