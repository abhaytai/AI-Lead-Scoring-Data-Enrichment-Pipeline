"""Data validation, normalization, and deduplication for raw contacts."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Dict, List, Tuple

import pandas as pd

from src.utils.helpers import (
    compute_dedup_hash,
    is_valid_email,
    is_valid_phone,
    normalize_email,
    normalize_name,
    normalize_phone,
    parse_datetime,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

VALID_CHANNELS = {
    "meta_ads", "google_ads", "organic", "referral",
    "walk_in", "whatsapp", "website_form",
}

REQUIRED_FIELDS = {"contact_id", "full_name", "phone", "source_channel", "course_interest", "inquiry_date"}

# Phone area code to city/state mapping (Indian STD codes)
AREA_CODE_MAP = {
    "22": ("Mumbai", "Maharashtra"),
    "20": ("Pune", "Maharashtra"),
    "79": ("Ahmedabad", "Gujarat"),
    "80": ("Bangalore", "Karnataka"),
    "44": ("Chennai", "Tamil Nadu"),
    "11": ("Delhi", "Delhi"),
    "33": ("Kolkata", "West Bengal"),
    "40": ("Hyderabad", "Telangana"),
}


class ValidationResult:
    """Container for validation outcomes."""

    def __init__(self) -> None:
        self.valid_records: List[Dict[str, Any]] = []
        self.invalid_records: List[Dict[str, Any]] = []
        self.anomalies: List[Dict[str, Any]] = []
        self.dedup_removed: int = 0

    @property
    def summary(self) -> Dict[str, int]:
        return {
            "valid": len(self.valid_records),
            "invalid": len(self.invalid_records),
            "anomalies": len(self.anomalies),
            "duplicates_removed": self.dedup_removed,
        }


def validate_schema(record: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Check that all required fields exist and have correct types."""
    errors: List[str] = []

    for field in REQUIRED_FIELDS:
        if field not in record or record[field] is None or str(record[field]).strip() == "":
            errors.append(f"Missing required field: {field}")

    if "source_channel" in record and record["source_channel"] not in VALID_CHANNELS:
        errors.append(f"Invalid source_channel: {record.get('source_channel')}")

    if "email" in record and record.get("email"):
        if not is_valid_email(str(record["email"])):
            errors.append(f"Invalid email format: {record['email']}")

    return len(errors) == 0, errors


def detect_anomalies(record: Dict[str, Any]) -> List[str]:
    """Flag anomalous data patterns."""
    flags: List[str] = []
    now = datetime.utcnow()

    inquiry_date = parse_datetime(record.get("inquiry_date"))
    if inquiry_date and inquiry_date > now:
        flags.append("Future inquiry_date detected")

    last_interaction = parse_datetime(record.get("last_interaction"))
    if last_interaction and last_interaction > now:
        flags.append("Future last_interaction detected")

    phone = str(record.get("phone", ""))
    if phone and not is_valid_phone(normalize_phone(phone)):
        flags.append(f"Invalid phone number: {phone}")

    # Bot pattern: multiple inquiries with sequential IDs in short time
    name = str(record.get("full_name", ""))
    if re.match(r"^(test|bot|dummy|fake)\b", name, re.IGNORECASE):
        flags.append(f"Possible bot pattern in name: {name}")

    return flags


def impute_location(record: Dict[str, Any]) -> Dict[str, Any]:
    """Impute missing city/state from phone area code."""
    if record.get("city") and record.get("state"):
        return record

    phone = str(record.get("phone", ""))
    digits = re.sub(r"[^\d]", "", phone)

    # Try matching Indian STD/mobile codes
    if digits.startswith("91"):
        digits = digits[2:]

    for code, (city, state) in AREA_CODE_MAP.items():
        if digits.startswith(code):
            if not record.get("city"):
                record["city"] = city
            if not record.get("state"):
                record["state"] = state
            break

    return record


def normalize_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize all fields in a record."""
    if record.get("full_name"):
        record["full_name"] = normalize_name(str(record["full_name"]))

    if record.get("email"):
        record["email"] = normalize_email(str(record["email"]))

    if record.get("phone"):
        record["phone"] = normalize_phone(str(record["phone"]))

    if record.get("inquiry_date"):
        record["inquiry_date"] = parse_datetime(record["inquiry_date"])

    if record.get("last_interaction"):
        record["last_interaction"] = parse_datetime(record["last_interaction"])

    # Ensure boolean fields
    for bool_field in ("brochure_downloaded", "whatsapp_opted_in", "parent_contacted"):
        val = record.get(bool_field)
        if isinstance(val, str):
            record[bool_field] = val.lower() in ("true", "1", "yes")
        elif val is None:
            record[bool_field] = False

    # Ensure numeric fields
    if record.get("interaction_count") is None:
        record["interaction_count"] = 0
    else:
        record["interaction_count"] = int(record["interaction_count"])

    if record.get("previous_score") is not None:
        record["previous_score"] = float(record["previous_score"])

    return record


def deduplicate(records: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    """Deduplicate on phone+email composite key, keeping latest inquiry_date."""
    seen: Dict[str, Dict[str, Any]] = {}

    for record in records:
        dedup_key = compute_dedup_hash(
            str(record.get("phone", "")),
            record.get("email"),
        )
        record["dedup_hash"] = dedup_key

        if dedup_key in seen:
            existing_date = seen[dedup_key].get("inquiry_date")
            current_date = record.get("inquiry_date")
            if current_date and existing_date and current_date > existing_date:
                seen[dedup_key] = record
        else:
            seen[dedup_key] = record

    removed = len(records) - len(seen)
    return list(seen.values()), removed


def validate_and_clean(records: List[Dict[str, Any]]) -> ValidationResult:
    """Full validation pipeline: schema check -> normalize -> impute -> dedup -> anomaly flag."""
    result = ValidationResult()
    valid_records: List[Dict[str, Any]] = []

    logger.info(f"Starting validation of {len(records)} records")

    for record in records:
        is_valid, errors = validate_schema(record)
        if not is_valid:
            record["_validation_errors"] = errors
            result.invalid_records.append(record)
            logger.warning(f"Invalid record {record.get('contact_id', 'unknown')}: {errors}")
            continue

        record = normalize_record(record)
        record = impute_location(record)

        anomalies = detect_anomalies(record)
        if anomalies:
            record["_anomaly_flags"] = anomalies
            result.anomalies.append(record)
            logger.warning(f"Anomalies in {record.get('contact_id')}: {anomalies}")

        valid_records.append(record)

    deduped, removed = deduplicate(valid_records)
    result.valid_records = deduped
    result.dedup_removed = removed

    logger.info(f"Validation complete: {result.summary}")
    return result
