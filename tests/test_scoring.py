"""Tests for the scoring layer."""

from __future__ import annotations

import numpy as np
import pytest

from src.scoring.evaluator import evaluate_model


class TestEvaluator:
    def test_perfect_predictions(self):
        y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        y_proba = np.array([0.1, 0.2, 0.1, 0.2, 0.9, 0.8, 0.85, 0.95])
        result = evaluate_model(y_true, y_proba)
        assert result["metrics"]["auc_roc"] == 1.0
        assert result["metrics"]["accuracy"] == 1.0

    def test_random_predictions(self):
        np.random.seed(42)
        y_true = np.random.randint(0, 2, 100)
        y_proba = np.random.random(100)
        result = evaluate_model(y_true, y_proba)
        assert "auc_roc" in result["metrics"]
        assert "brier_score" in result["metrics"]


class TestTierClassification:
    def test_hot_tier(self):
        from src.utils.helpers import classify_tier
        assert classify_tier(0.85) == "HOT"
        assert classify_tier(0.70) == "HOT"

    def test_warm_tier(self):
        from src.utils.helpers import classify_tier
        assert classify_tier(0.50) == "WARM"
        assert classify_tier(0.40) == "WARM"

    def test_cold_tier(self):
        from src.utils.helpers import classify_tier
        assert classify_tier(0.39) == "COLD"
        assert classify_tier(0.0) == "COLD"
