"""Write scored leads back to Google Sheets."""

from __future__ import annotations

from typing import Any, Dict, List

import gspread
from google.oauth2.service_account import Credentials

from config.settings import (
    GOOGLE_SERVICE_ACCOUNT_JSON,
    GOOGLE_SHEET_ID,
    SCORES_OUTPUT_TAB,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive",
]

OUTPUT_COLUMNS = [
    "contact_id",
    "full_name",
    "phone",
    "score",
    "tier",
    "score_explanation",
    "recommended_action",
    "institution_route",
    "scored_at",
    "model_version",
]


def get_sheets_client() -> gspread.Client:
    """Authenticate and return a gspread client."""
    creds = Credentials.from_service_account_file(
        GOOGLE_SERVICE_ACCOUNT_JSON, scopes=SCOPES
    )
    return gspread.authorize(creds)


def write_scores_to_sheet(
    scores: List[Dict[str, Any]],
    sheet_id: str | None = None,
    tab_name: str | None = None,
) -> int:
    """Write scored leads to the Google Sheet 'Lead Scores' tab.

    Returns the number of rows written.
    """
    sheet_id = sheet_id or GOOGLE_SHEET_ID
    tab_name = tab_name or SCORES_OUTPUT_TAB

    logger.info(f"Writing {len(scores)} scores to sheet '{tab_name}'")

    client = get_sheets_client()
    spreadsheet = client.open_by_key(sheet_id)

    try:
        worksheet = spreadsheet.worksheet(tab_name)
    except gspread.WorksheetNotFound:
        worksheet = spreadsheet.add_worksheet(
            title=tab_name, rows=1000, cols=len(OUTPUT_COLUMNS)
        )
        worksheet.update("A1", [OUTPUT_COLUMNS])
        logger.info(f"Created new worksheet: {tab_name}")

    rows = []
    for score in scores:
        row = [str(score.get(col, "")) for col in OUTPUT_COLUMNS]
        rows.append(row)

    if rows:
        # Append after existing data
        existing = worksheet.get_all_values()
        start_row = len(existing) + 1
        worksheet.update(f"A{start_row}", rows)
        logger.info(f"Wrote {len(rows)} rows starting at row {start_row}")

    return len(rows)
