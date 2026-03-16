"""Model evaluation and metrics computation."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.utils.logger import get_logger

logger = get_logger(__name__)

TARGET_METRICS = {
    "auc_roc": 0.82,
    "precision_at_top_20": 0.60,
    "recall_at_top_40": 0.75,
    "brier_score": 0.15,
}


def evaluate_model(y_true: np.ndarray, y_proba: np.ndarray) -> Dict[str, Any]:
    """Comprehensive model evaluation against target metrics."""
    y_pred = (y_proba >= 0.5).astype(int)

    # Core metrics
    auc_roc = roc_auc_score(y_true, y_proba)
    brier = brier_score_loss(y_true, y_proba)
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    # Precision@Top20%
    n_top20 = max(1, int(len(y_true) * 0.2))
    top20_idx = np.argsort(y_proba)[-n_top20:]
    precision_at_20 = y_true[top20_idx].mean()

    # Recall@Top40%
    n_top40 = max(1, int(len(y_true) * 0.4))
    top40_idx = np.argsort(y_proba)[-n_top40:]
    recall_at_40 = y_true[top40_idx].sum() / max(1, y_true.sum())

    metrics = {
        "auc_roc": round(float(auc_roc), 4),
        "brier_score": round(float(brier), 4),
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "precision_at_top_20": round(float(precision_at_20), 4),
        "recall_at_top_40": round(float(recall_at_40), 4),
    }

    # Check against targets
    targets_met = {
        "auc_roc": metrics["auc_roc"] >= TARGET_METRICS["auc_roc"],
        "precision_at_top_20": metrics["precision_at_top_20"] >= TARGET_METRICS["precision_at_top_20"],
        "recall_at_top_40": metrics["recall_at_top_40"] >= TARGET_METRICS["recall_at_top_40"],
        "brier_score": metrics["brier_score"] <= TARGET_METRICS["brier_score"],
    }

    logger.info(f"Evaluation metrics: {metrics}")
    logger.info(f"Targets met: {targets_met}")

    return {
        "metrics": metrics,
        "targets_met": targets_met,
        "all_targets_met": all(targets_met.values()),
        "classification_report": classification_report(y_true, y_pred, output_dict=True),
    }
