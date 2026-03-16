"""Script to train the ensemble model on seed/real data."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import DATA_DIR, MODEL_DIR, MODEL_VERSION
from src.enrichment.feature_engine import enrich_batch, extract_feature_matrix, FEATURE_COLUMNS
from src.scoring.evaluator import evaluate_model
from src.scoring.trainer import train_models
from src.utils.db import ModelRegistry, SessionLocal, init_db
from src.utils.logger import get_logger

logger = get_logger(__name__)


def main() -> None:
    """Train model on available data."""
    init_db()

    # Load data
    data_path = DATA_DIR / "raw" / "seed_contacts.csv"
    if not data_path.exists():
        print(f"Data not found at {data_path}. Run seed_data.py first.")
        sys.exit(1)

    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} records from {data_path}")

    # Separate labels
    y = df["converted"].astype(int)
    records = df.drop(columns=["converted"]).to_dict(orient="records")

    # Enrich
    enriched_df = enrich_batch(records)
    X = extract_feature_matrix(enriched_df)

    print(f"Feature matrix shape: {X.shape}")
    print(f"Positive class ratio: {y.mean():.3f}")

    # Train
    result = train_models(X, y)
    print(f"\nCV Scores: {result['cv_scores']}")

    # Evaluate on test set
    X_test = result["splits"]["X_test"]
    y_test = result["splits"]["y_test"]
    X_test_scaled = result["splits"]["X_test_scaled"]

    artifacts = result["artifacts"]
    import numpy as np
    from config.settings import ENSEMBLE_WEIGHTS

    w_xgb, w_rf, w_lr = ENSEMBLE_WEIGHTS
    xgb_proba = artifacts["xgb"].predict_proba(X_test.values)[:, 1]
    rf_proba = artifacts["rf"].predict_proba(X_test.values)[:, 1]
    lr_proba = artifacts["lr"].predict_proba(X_test_scaled)[:, 1]

    ensemble_proba = w_xgb * xgb_proba + w_rf * rf_proba + w_lr * lr_proba

    eval_result = evaluate_model(y_test.values, ensemble_proba)

    print(f"\nTest Set Metrics:")
    for metric, value in eval_result["metrics"].items():
        print(f"  {metric}: {value}")

    print(f"\nTargets Met: {eval_result['targets_met']}")
    print(f"All Targets Met: {eval_result['all_targets_met']}")

    # Register model
    session = SessionLocal()
    try:
        model_entry = ModelRegistry(
            version=MODEL_VERSION,
            auc_roc=eval_result["metrics"]["auc_roc"],
            precision_at_20=eval_result["metrics"]["precision_at_top_20"],
            recall_at_40=eval_result["metrics"]["recall_at_top_40"],
            brier_score=eval_result["metrics"]["brier_score"],
            model_path=result["artifact_path"],
            is_active=True,
        )
        session.add(model_entry)
        session.commit()
        print(f"\nModel v{MODEL_VERSION} registered in database")
    except Exception as e:
        session.rollback()
        print(f"Error registering model: {e}")
    finally:
        session.close()


if __name__ == "__main__":
    main()
