"""Tests for the enrichment layer."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from src.enrichment.channel_features import compute_channel_features
from src.enrichment.engagement_features import compute_engagement_features
from src.enrichment.feature_engine import (
    FEATURE_COLUMNS,
    enrich_batch,
    enrich_record,
    extract_feature_matrix,
)
from src.enrichment.geo_features import compute_geo_features, haversine_distance
from src.enrichment.temporal_features import compute_temporal_features


class TestTemporalFeatures:
    def test_days_since_inquiry(self):
        record = {
            "inquiry_date": datetime.utcnow() - timedelta(days=10),
            "last_interaction": datetime.utcnow() - timedelta(days=2),
            "interaction_count": 5,
        }
        result = compute_temporal_features(record)
        assert 9.5 <= result["days_since_inquiry"] <= 10.5
        assert 1.5 <= result["days_since_last_touch"] <= 2.5
        assert result["interaction_velocity"] > 0

    def test_missing_dates(self):
        record = {"inquiry_date": None, "last_interaction": None, "interaction_count": 0}
        result = compute_temporal_features(record)
        assert result["days_since_inquiry"] == 999.0
        assert result["interaction_velocity"] == 0.0


class TestChannelFeatures:
    def test_referral_tier(self):
        record = {"source_channel": "referral"}
        result = compute_channel_features(record)
        assert result["source_quality_tier"] == 0.95

    def test_organic_tier(self):
        record = {"source_channel": "organic"}
        result = compute_channel_features(record)
        assert result["source_quality_tier"] == 0.30

    def test_unknown_channel(self):
        record = {"source_channel": "unknown"}
        result = compute_channel_features(record)
        assert result["source_quality_tier"] == 0.3


class TestGeoFeatures:
    def test_mumbai_local(self):
        record = {"city": "Mumbai"}
        result = compute_geo_features(record)
        assert result["geo_cluster_score"] == 1.0

    def test_pune_regional(self):
        record = {"city": "Pune"}
        result = compute_geo_features(record)
        assert result["geo_cluster_score"] == 0.7

    def test_delhi_national(self):
        record = {"city": "Delhi"}
        result = compute_geo_features(record)
        assert result["geo_cluster_score"] == 0.2

    def test_missing_city(self):
        record = {"city": ""}
        result = compute_geo_features(record)
        assert result["geo_cluster_score"] == 0.2

    def test_haversine(self):
        # Mumbai to Pune ~120km
        dist = haversine_distance(19.076, 72.877, 18.520, 73.856)
        assert 110 < dist < 130


class TestEngagementFeatures:
    def test_full_engagement(self):
        record = {
            "brochure_downloaded": True,
            "whatsapp_opted_in": True,
            "parent_contacted": True,
            "interaction_count": 5,
            "inquiry_date": datetime.utcnow(),
        }
        result = compute_engagement_features(record)
        assert result["composite_engagement"] == 1.0
        assert result["brochure_engagement"] == 1
        assert result["multi_touch_flag"] == 1

    def test_no_engagement(self):
        record = {
            "brochure_downloaded": False,
            "whatsapp_opted_in": False,
            "parent_contacted": False,
            "interaction_count": 0,
            "inquiry_date": datetime.utcnow(),
        }
        result = compute_engagement_features(record)
        assert result["composite_engagement"] == 0.0

    def test_weekend_detection(self):
        # Find a Saturday
        now = datetime.utcnow()
        days_until_sat = (5 - now.weekday()) % 7
        saturday = now + timedelta(days=days_until_sat)
        record = {
            "brochure_downloaded": False,
            "whatsapp_opted_in": False,
            "parent_contacted": False,
            "interaction_count": 0,
            "inquiry_date": saturday,
        }
        result = compute_engagement_features(record)
        assert result["weekend_inquiry"] == 1


class TestFeatureEngine:
    def test_enrich_record(self, single_valid_contact):
        from src.utils.helpers import parse_datetime
        single_valid_contact["inquiry_date"] = parse_datetime(single_valid_contact["inquiry_date"])
        single_valid_contact["last_interaction"] = parse_datetime(single_valid_contact["last_interaction"])
        result = enrich_record(single_valid_contact)
        for col in FEATURE_COLUMNS:
            assert col in result or col.replace("_encoded", "") in result

    def test_enrich_batch(self, single_valid_contact):
        from src.utils.helpers import parse_datetime
        single_valid_contact["inquiry_date"] = parse_datetime(single_valid_contact["inquiry_date"])
        single_valid_contact["last_interaction"] = parse_datetime(single_valid_contact["last_interaction"])
        df = enrich_batch([single_valid_contact])
        assert len(df) == 1

    def test_extract_feature_matrix(self, single_valid_contact):
        from src.utils.helpers import parse_datetime
        single_valid_contact["inquiry_date"] = parse_datetime(single_valid_contact["inquiry_date"])
        single_valid_contact["last_interaction"] = parse_datetime(single_valid_contact["last_interaction"])
        df = enrich_batch([single_valid_contact])
        X = extract_feature_matrix(df)
        assert X.shape[1] == len(FEATURE_COLUMNS)
