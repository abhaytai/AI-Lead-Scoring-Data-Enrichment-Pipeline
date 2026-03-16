"""Lead score prediction using trained ensemble."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from config.settings import ENSEMBLE_WEIGHTS, MODEL_DIR, MODEL_VERSION
from src.utils.helpers import classify_tier, tier_action
from src.utils.logger import get_logger

logger = get_logger(__name__)

_loaded_artifacts: Optional[Dict[str, Any]] = None


def load_model(model_dir: Path | None = None, version: str | None = None) -> Dict[str, Any]:
    """Load trained model artifacts from disk."""
    global _loaded_artifacts
    model_dir = Path(model_dir or MODEL_DIR)
    version = version or MODEL_VERSION

    artifact_path = model_dir / f"ensemble_v{version}.joblib"
    if not artifact_path.exists():
        raise FileNotFoundError(f"Model not found: {artifact_path}")

    _loaded_artifacts = joblib.load(artifact_path)
    logger.info(f"Loaded model v{version} from {artifact_path}")
    return _loaded_artifacts


def get_model() -> Dict[str, Any]:
    """Get currently loaded model, loading if necessary."""
    global _loaded_artifacts
    if _loaded_artifacts is None:
        return load_model()
    return _loaded_artifacts


def predict_single(features: Dict[str, float]) -> Dict[str, Any]:
    """Score a single lead from a feature dict."""
    artifacts = get_model()
    feature_cols = artifacts["feature_columns"]

    X = pd.DataFrame([features])[feature_cols].astype(float)
    return _predict(X, artifacts)[0]


def predict_batch(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Score a batch of leads from a DataFrame with feature columns."""
    artifacts = get_model()
    feature_cols = artifacts["feature_columns"]

    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        logger.warning(f"Missing features, filling with 0: {missing}")
        for col in missing:
            df[col] = 0.0

    X = df[feature_cols].astype(float)
    return _predict(X, artifacts)


def _predict(X: pd.DataFrame, artifacts: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Internal prediction logic."""
    xgb = artifacts["xgb"]
    rf = artifacts["rf"]
    lr = artifacts["lr"]
    scaler = artifacts["scaler"]

    w_xgb, w_rf, w_lr = ENSEMBLE_WEIGHTS

    # Get calibrated probabilities
    xgb_proba = xgb.predict_proba(X.values)[:, 1]
    rf_proba = rf.predict_proba(X.values)[:, 1]
    lr_proba = lr.predict_proba(scaler.transform(X.values))[:, 1]

    # Weighted ensemble
    ensemble_scores = w_xgb * xgb_proba + w_rf * rf_proba + w_lr * lr_proba

    results = []
    for i in range(len(X)):
        score = float(np.clip(ensemble_scores[i], 0, 1))
        tier = classify_tier(score)
        results.append({
            "score": round(score, 4),
            "tier": tier,
            "recommended_action": tier_action(tier),
            "xgb_score": round(float(xgb_proba[i]), 4),
            "rf_score": round(float(rf_proba[i]), 4),
            "lr_score": round(float(lr_proba[i]), 4),
            "model_version": artifacts.get("version", MODEL_VERSION),
        })

    return results
