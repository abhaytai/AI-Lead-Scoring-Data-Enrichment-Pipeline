"""Channel/source quality feature engineering."""

from __future__ import annotations

from typing import Any, Dict

from src.utils.logger import get_logger

logger = get_logger(__name__)

SOURCE_QUALITY_TIERS: Dict[str, float] = {
    "referral": 0.95,
    "walk_in": 0.90,
    "google_ads": 0.70,
    "website_form": 0.65,
    "meta_ads": 0.55,
    "whatsapp": 0.50,
    "organic": 0.30,
}

# Historical conversion rates (can be updated from DB)
CHANNEL_CONVERSION_RATES: Dict[str, float] = {
    "referral": 0.35,
    "walk_in": 0.30,
    "google_ads": 0.18,
    "website_form": 0.15,
    "meta_ads": 0.12,
    "whatsapp": 0.10,
    "organic": 0.05,
}


def compute_channel_features(record: Dict[str, Any]) -> Dict[str, Any]:
    """Compute channel-based features."""
    channel = str(record.get("source_channel", "")).lower()

    record["source_quality_tier"] = SOURCE_QUALITY_TIERS.get(channel, 0.3)
    record["channel_conversion_rate"] = CHANNEL_CONVERSION_RATES.get(channel, 0.05)

    return record
