"""Load raw contacts from Google Sheets."""

from __future__ import annotations

from typing import Any, Dict, List

import gspread
from google.oauth2.service_account import Credentials

from config.settings import (
    GOOGLE_SERVICE_ACCOUNT_JSON,
    GOOGLE_SHEET_ID,
    RAW_CONTACTS_TAB,
)
from src.ingestion.validator import ValidationResult, validate_and_clean
from src.utils.logger import get_logger

logger = get_logger(__name__)

SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive.readonly",
]


def get_sheets_client() -> gspread.Client:
    """Authenticate and return a gspread client."""
    creds = Credentials.from_service_account_file(
        GOOGLE_SERVICE_ACCOUNT_JSON, scopes=SCOPES
    )
    return gspread.authorize(creds)


def load_from_sheets(
    sheet_id: str | None = None,
    tab_name: str | None = None,
) -> ValidationResult:
    """Load and validate contacts from a Google Sheet tab."""
    sheet_id = sheet_id or GOOGLE_SHEET_ID
    tab_name = tab_name or RAW_CONTACTS_TAB

    logger.info(f"Loading from Google Sheet {sheet_id}, tab '{tab_name}'")

    client = get_sheets_client()
    spreadsheet = client.open_by_key(sheet_id)
    worksheet = spreadsheet.worksheet(tab_name)

    records: List[Dict[str, Any]] = worksheet.get_all_records()
    logger.info(f"Loaded {len(records)} records from Google Sheets")

    return validate_and_clean(records)
