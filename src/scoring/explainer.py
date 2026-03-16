"""SHAP-based model explanations."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import shap

from src.scoring.predictor import get_model
from src.utils.logger import get_logger

logger = get_logger(__name__)

_explainer: Optional[shap.TreeExplainer] = None


def get_explainer() -> shap.TreeExplainer:
    """Get or create SHAP explainer for the XGBoost model."""
    global _explainer
    if _explainer is None:
        artifacts = get_model()
        # Use the base XGBoost estimator from calibrated model
        xgb_cal = artifacts["xgb"]
        base_estimator = xgb_cal.estimators_[0]
        _explainer = shap.TreeExplainer(base_estimator)
        logger.info("SHAP TreeExplainer initialized")
    return _explainer


def explain_single(features: Dict[str, float]) -> Dict[str, Any]:
    """Generate SHAP explanation for a single lead."""
    artifacts = get_model()
    feature_cols = artifacts["feature_columns"]

    X = pd.DataFrame([features])[feature_cols].astype(float)
    explainer = get_explainer()
    shap_values = explainer.shap_values(X)

    if isinstance(shap_values, list):
        shap_values = shap_values[1]  # Class 1 (positive)

    shap_dict = dict(zip(feature_cols, shap_values[0]))
    sorted_features = sorted(shap_dict.items(), key=lambda x: abs(x[1]), reverse=True)

    top_factors = []
    for feat, val in sorted_features[:5]:
        direction = "increases" if val > 0 else "decreases"
        top_factors.append(f"{feat} ({direction} score by {abs(val):.3f})")

    return {
        "shap_values": {k: round(float(v), 4) for k, v in shap_dict.items()},
        "base_value": float(explainer.expected_value if isinstance(explainer.expected_value, float)
                           else explainer.expected_value[1]),
        "top_factors": top_factors,
        "explanation_text": "; ".join(top_factors[:3]),
    }


def explain_batch(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Generate SHAP explanations for a batch."""
    artifacts = get_model()
    feature_cols = artifacts["feature_columns"]

    X = df[feature_cols].astype(float)
    explainer = get_explainer()
    shap_values = explainer.shap_values(X)

    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    explanations = []
    for i in range(len(X)):
        shap_dict = dict(zip(feature_cols, shap_values[i]))
        sorted_features = sorted(shap_dict.items(), key=lambda x: abs(x[1]), reverse=True)
        top_factors = []
        for feat, val in sorted_features[:3]:
            direction = "+" if val > 0 else "-"
            top_factors.append(f"{feat}({direction}{abs(val):.3f})")

        explanations.append({
            "explanation_text": "; ".join(top_factors),
            "top_feature": sorted_features[0][0] if sorted_features else "",
        })

    return explanations


def global_feature_importance(X: pd.DataFrame) -> Dict[str, float]:
    """Compute global SHAP feature importance."""
    artifacts = get_model()
    feature_cols = artifacts["feature_columns"]

    X_features = X[feature_cols].astype(float)
    explainer = get_explainer()
    shap_values = explainer.shap_values(X_features)

    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    importance = np.abs(shap_values).mean(axis=0)
    result = dict(zip(feature_cols, importance))
    return {k: round(float(v), 4) for k, v in sorted(result.items(), key=lambda x: -x[1])}
