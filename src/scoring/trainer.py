"""Model training pipeline with SMOTE, cross-validation, and calibration."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from config.settings import MODEL_DIR, MODEL_VERSION
from src.utils.logger import get_logger

logger = get_logger(__name__)


def train_models(
    X: pd.DataFrame,
    y: pd.Series,
    model_dir: Path | None = None,
) -> Dict[str, Any]:
    """Train the ensemble of 3 models with SMOTE and calibration.

    Returns dict with trained models, scaler, and CV metrics.
    """
    model_dir = Path(model_dir or MODEL_DIR)
    model_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Training on {len(X)} samples, {X.shape[1]} features")
    logger.info(f"Positive class ratio: {y.mean():.3f}")

    # Stratified split: 70/15/15
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.1765, stratify=y_train_full, random_state=42
    )
    # 0.1765 of 0.85 ≈ 0.15 of total

    logger.info(f"Split sizes - Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    # SMOTE on training set only
    smote = SMOTE(sampling_strategy=0.5, random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
    logger.info(f"After SMOTE: {len(X_train_resampled)} samples, positive ratio: {y_train_resampled.mean():.3f}")

    # StandardScaler for LR
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_resampled)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # 1. XGBoost
    logger.info("Training XGBoost...")
    xgb = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        eval_metric="logloss",
        use_label_encoder=False,
        random_state=42,
    )
    xgb.fit(
        X_train_resampled, y_train_resampled,
        eval_set=[(X_val.values, y_val.values)],
        verbose=False,
    )

    # 2. Random Forest
    logger.info("Training Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=150,
        max_depth=8,
        min_samples_leaf=5,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
    )
    rf.fit(X_train_resampled, y_train_resampled)

    # 3. Logistic Regression (on scaled data)
    logger.info("Training Logistic Regression...")
    lr = LogisticRegression(
        C=1.0,
        penalty="l2",
        solver="lbfgs",
        max_iter=1000,
        class_weight="balanced",
    )
    lr.fit(X_train_scaled, y_train_resampled)

    # Calibration (Platt scaling)
    logger.info("Calibrating models...")
    xgb_cal = CalibratedClassifierCV(xgb, cv=5, method="sigmoid")
    xgb_cal.fit(X_val.values, y_val.values)

    rf_cal = CalibratedClassifierCV(rf, cv=5, method="sigmoid")
    rf_cal.fit(X_val.values, y_val.values)

    lr_cal = CalibratedClassifierCV(lr, cv=5, method="sigmoid")
    lr_cal.fit(X_val_scaled, y_val.values)

    # 5-Fold CV scores
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    xgb_cv = cross_val_score(xgb, X_train_resampled, y_train_resampled, cv=cv, scoring="roc_auc").mean()
    rf_cv = cross_val_score(rf, X_train_resampled, y_train_resampled, cv=cv, scoring="roc_auc").mean()
    lr_cv = cross_val_score(lr, X_train_scaled, y_train_resampled, cv=cv, scoring="roc_auc").mean()

    logger.info(f"CV AUC-ROC - XGB: {xgb_cv:.4f}, RF: {rf_cv:.4f}, LR: {lr_cv:.4f}")

    # Save models
    artifacts = {
        "xgb": xgb_cal,
        "rf": rf_cal,
        "lr": lr_cal,
        "scaler": scaler,
        "feature_columns": list(X.columns),
        "version": MODEL_VERSION,
    }

    artifact_path = model_dir / f"ensemble_v{MODEL_VERSION}.joblib"
    joblib.dump(artifacts, artifact_path)
    logger.info(f"Models saved to {artifact_path}")

    return {
        "artifacts": artifacts,
        "artifact_path": str(artifact_path),
        "cv_scores": {"xgb": xgb_cv, "rf": rf_cv, "lr": lr_cv},
        "splits": {
            "X_test": X_test,
            "y_test": y_test,
            "X_test_scaled": X_test_scaled,
        },
    }
