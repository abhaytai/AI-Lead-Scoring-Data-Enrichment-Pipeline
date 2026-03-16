"""Ensemble model management and scoring orchestration."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List

import pandas as pd

from config.settings import ENSEMBLE_WEIGHTS
from src.enrichment.feature_engine import INSTITUTION_MAP, enrich_batch, extract_feature_matrix
from src.scoring.predictor import predict_batch
from src.utils.helpers import classify_tier, tier_action
from src.utils.logger import get_logger

logger = get_logger(__name__)


def score_leads(records: List[Dict[str, Any]]) -> pd.DataFrame:
    """Full scoring pipeline: enrich -> extract features -> predict.

    Returns DataFrame with original data + scores.
    """
    logger.info(f"Scoring {len(records)} leads")

    # Enrich
    enriched_df = enrich_batch(records)

    # Extract feature matrix
    X = extract_feature_matrix(enriched_df)

    # Predict
    predictions = predict_batch(X)

    # Merge predictions back
    for i, pred in enumerate(predictions):
        for key, value in pred.items():
            enriched_df.loc[i, key] = value

    # Add institution routing
    enriched_df["institution_route"] = enriched_df.get(
        "institution_match", "UKS"
    )
    enriched_df["scored_at"] = datetime.utcnow().isoformat()

    logger.info(
        f"Scoring complete. "
        f"HOT: {(enriched_df['tier'] == 'HOT').sum()}, "
        f"WARM: {(enriched_df['tier'] == 'WARM').sum()}, "
        f"COLD: {(enriched_df['tier'] == 'COLD').sum()}"
    )

    return enriched_df
