"""Load raw contacts from CSV files."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from src.ingestion.validator import ValidationResult, validate_and_clean
from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_csv(file_path: str | Path) -> ValidationResult:
    """Load and validate contacts from a CSV file."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")

    logger.info(f"Loading CSV from {path}")
    df = pd.read_csv(path, dtype=str)
    records: List[Dict[str, Any]] = df.to_dict(orient="records")
    logger.info(f"Loaded {len(records)} records from CSV")

    return validate_and_clean(records)
