"""Tests for the ingestion layer."""

from __future__ import annotations

import pytest

from src.ingestion.validator import (
    ValidationResult,
    deduplicate,
    detect_anomalies,
    impute_location,
    normalize_record,
    validate_and_clean,
    validate_schema,
)
from src.utils.helpers import (
    compute_dedup_hash,
    is_valid_email,
    is_valid_phone,
    normalize_email,
    normalize_name,
    normalize_phone,
)


class TestSchemaValidation:
    def test_valid_record(self, single_valid_contact):
        is_valid, errors = validate_schema(single_valid_contact)
        assert is_valid
        assert len(errors) == 0

    def test_missing_required_fields(self, invalid_contact):
        is_valid, errors = validate_schema(invalid_contact)
        assert not is_valid
        assert any("full_name" in e for e in errors)

    def test_invalid_channel(self, single_valid_contact):
        single_valid_contact["source_channel"] = "invalid_channel"
        is_valid, errors = validate_schema(single_valid_contact)
        assert not is_valid

    def test_invalid_email_format(self, single_valid_contact):
        single_valid_contact["email"] = "not-an-email"
        is_valid, errors = validate_schema(single_valid_contact)
        assert not is_valid


class TestNormalization:
    def test_normalize_phone_10_digits(self):
        assert normalize_phone("9876543210") == "+919876543210"

    def test_normalize_phone_with_country_code(self):
        assert normalize_phone("919876543210") == "+919876543210"

    def test_normalize_phone_with_plus(self):
        assert normalize_phone("+919876543210") == "+919876543210"

    def test_normalize_phone_with_zero(self):
        assert normalize_phone("09876543210") == "+919876543210"

    def test_normalize_email(self):
        assert normalize_email("  Test@Gmail.COM  ") == "test@gmail.com"

    def test_normalize_email_none(self):
        assert normalize_email(None) is None

    def test_normalize_name(self):
        assert normalize_name("  rahul shetty  ") == "Rahul Shetty"

    def test_valid_email(self):
        assert is_valid_email("user@example.com")
        assert not is_valid_email("not-email")

    def test_valid_phone(self):
        assert is_valid_phone("+919876543210")
        assert not is_valid_phone("9876543210")


class TestDeduplication:
    def test_dedup_keeps_latest(self):
        records = [
            {"phone": "+919876543210", "email": "a@b.com", "inquiry_date": "2025-01-01T00:00:00", "contact_id": "1"},
            {"phone": "+919876543210", "email": "a@b.com", "inquiry_date": "2025-06-01T00:00:00", "contact_id": "2"},
        ]
        from src.utils.helpers import parse_datetime
        for r in records:
            r["inquiry_date"] = parse_datetime(r["inquiry_date"])
        deduped, removed = deduplicate(records)
        assert len(deduped) == 1
        assert removed == 1
        assert deduped[0]["contact_id"] == "2"

    def test_no_duplicates(self):
        records = [
            {"phone": "+919876543210", "email": "a@b.com", "contact_id": "1"},
            {"phone": "+919876543211", "email": "b@c.com", "contact_id": "2"},
        ]
        deduped, removed = deduplicate(records)
        assert len(deduped) == 2
        assert removed == 0


class TestAnomalyDetection:
    def test_future_date(self, single_valid_contact):
        single_valid_contact["inquiry_date"] = "2099-01-01T00:00:00"
        from src.utils.helpers import parse_datetime
        single_valid_contact["inquiry_date"] = parse_datetime(single_valid_contact["inquiry_date"])
        flags = detect_anomalies(single_valid_contact)
        assert any("Future" in f for f in flags)

    def test_bot_pattern(self, single_valid_contact):
        single_valid_contact["full_name"] = "Test User"
        flags = detect_anomalies(single_valid_contact)
        assert any("bot" in f.lower() or "test" in f.lower() for f in flags)


class TestImputation:
    def test_impute_city_from_phone(self):
        record = {"phone": "+912212345678", "city": None, "state": None}
        result = impute_location(record)
        assert result["city"] == "Mumbai"
        assert result["state"] == "Maharashtra"

    def test_no_impute_when_present(self):
        record = {"phone": "+912212345678", "city": "Pune", "state": "Maharashtra"}
        result = impute_location(record)
        assert result["city"] == "Pune"


class TestFullPipeline:
    def test_validate_and_clean_batch(self, sample_contacts):
        result = validate_and_clean(sample_contacts)
        assert isinstance(result, ValidationResult)
        assert result.summary["valid"] > 0
        assert result.summary["valid"] + result.summary["invalid"] <= len(sample_contacts) + result.dedup_removed
