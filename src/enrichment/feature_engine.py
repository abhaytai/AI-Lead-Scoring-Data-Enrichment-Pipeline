"""Main feature engineering orchestrator."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd

from src.enrichment.channel_features import compute_channel_features
from src.enrichment.engagement_features import compute_engagement_features
from src.enrichment.geo_features import compute_geo_features
from src.enrichment.temporal_features import compute_temporal_features
from src.utils.helpers import safe_divide
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Course demand index mapping
COURSE_DEMAND: Dict[str, float] = {
    "BMS": 0.95, "BAF": 0.90, "BBI": 0.85, "BSc IT": 0.90, "BCA": 0.85,
    "BCom": 0.60, "BA": 0.55, "BMM": 0.65,
    "BSc": 0.40, "MA": 0.35, "MCom": 0.30,
}

# Institution routing
INSTITUTION_MAP: Dict[str, str] = {
    "BMS": "RPH", "BAF": "RPH", "BBI": "RPH", "BCom": "RPH",
    "BSc IT": "UKS", "BCA": "UKS", "BSc": "UKS",
    "BA": "ALC", "BMM": "ALC", "MA": "ALC", "MCom": "ALC",
}

FEATURE_COLUMNS = [
    "days_since_inquiry",
    "days_since_last_touch",
    "interaction_velocity",
    "channel_conversion_rate",
    "source_quality_tier",
    "geo_cluster_score",
    "brochure_engagement",
    "whatsapp_opt_in_flag",
    "parent_involvement",
    "multi_touch_flag",
    "composite_engagement",
    "weekend_inquiry",
    "time_of_day_encoded",
    "course_demand_index",
    "institution_match_encoded",
    "recency_frequency_score",
]


def _encode_time_bucket(bucket: str) -> float:
    """Encode time-of-day bucket as numeric."""
    mapping = {"morning": 0.8, "afternoon": 0.5, "evening": 0.3}
    return mapping.get(bucket, 0.5)


def _encode_institution(inst: str) -> float:
    """Encode institution as numeric."""
    mapping = {"RPH": 1.0, "UKS": 0.7, "ALC": 0.5}
    return mapping.get(inst, 0.3)


def enrich_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """Apply all feature engineering to a single record."""
    record = compute_temporal_features(record)
    record = compute_channel_features(record)
    record = compute_geo_features(record)
    record = compute_engagement_features(record)

    # Course demand index
    course = str(record.get("course_interest", ""))
    record["course_demand_index"] = COURSE_DEMAND.get(course, 0.5)

    # Institution match
    record["institution_match"] = INSTITUTION_MAP.get(course, "UKS")

    # Recency-frequency score (RFM composite)
    days_inquiry = record.get("days_since_inquiry", 999)
    recency = max(0, 1.0 - (days_inquiry / 365))
    frequency = min(1.0, int(record.get("interaction_count", 0)) / 10)
    record["recency_frequency_score"] = round(0.6 * recency + 0.4 * frequency, 4)

    # Encode categorical features for ML
    record["time_of_day_encoded"] = _encode_time_bucket(
        record.get("time_of_day_bucket", "afternoon")
    )
    record["institution_match_encoded"] = _encode_institution(
        record.get("institution_match", "UKS")
    )

    return record


def enrich_batch(records: List[Dict[str, Any]]) -> pd.DataFrame:
    """Enrich a batch of records and return a DataFrame with feature columns."""
    logger.info(f"Enriching {len(records)} records")
    enriched = [enrich_record(record) for record in records]
    df = pd.DataFrame(enriched)
    logger.info(f"Enrichment complete. Features: {FEATURE_COLUMNS}")
    return df


def extract_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Extract the ML feature matrix from enriched DataFrame."""
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        logger.warning(f"Missing feature columns, filling with 0: {missing}")
        for col in missing:
            df[col] = 0.0
    return df[FEATURE_COLUMNS].astype(float)
