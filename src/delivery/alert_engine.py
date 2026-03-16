"""Alert engine for pipeline events and lead notifications."""

from __future__ import annotations

from typing import Any, Dict, List

from src.delivery.webhook_dispatcher import send_slack_notification
from src.utils.logger import get_logger

logger = get_logger(__name__)


def alert_pipeline_complete(
    run_id: str,
    records_scored: int,
    hot_count: int,
    warm_count: int,
    cold_count: int,
) -> None:
    """Send alert when pipeline completes."""
    message = (
        f"\u2705 *Pipeline run complete*\n"
        f"Run ID: `{run_id}`\n"
        f"Records scored: {records_scored}\n"
        f"\u2022 HOT: {hot_count}\n"
        f"\u2022 WARM: {warm_count}\n"
        f"\u2022 COLD: {cold_count}"
    )
    send_slack_notification(message)
    logger.info(f"Pipeline complete alert sent for run {run_id}")


def alert_pipeline_error(run_id: str, error: str) -> None:
    """Send alert on pipeline failure."""
    message = (
        f"\u274c *Pipeline run failed*\n"
        f"Run ID: `{run_id}`\n"
        f"Error: {error}"
    )
    send_slack_notification(message)
    logger.error(f"Pipeline error alert sent for run {run_id}: {error}")


def alert_model_drift(metric: str, current: float, threshold: float) -> None:
    """Send alert when model performance drifts below threshold."""
    message = (
        f"\u26a0\ufe0f *Model drift detected*\n"
        f"Metric: {metric}\n"
        f"Current: {current:.4f}\n"
        f"Threshold: {threshold:.4f}\n"
        f"Action: Retrain model recommended"
    )
    send_slack_notification(message)
    logger.warning(f"Model drift alert: {metric}={current:.4f} (threshold={threshold:.4f})")


def alert_high_value_lead(lead: Dict[str, Any]) -> None:
    """Send immediate alert for exceptionally high-scoring leads."""
    score = lead.get("score", 0)
    if score < 0.90:
        return

    message = (
        f"\u2b50 *High-value lead detected!*\n"
        f"Name: {lead.get('full_name', 'Unknown')}\n"
        f"Score: {score:.2f}\n"
        f"Course: {lead.get('course_interest', 'N/A')}\n"
        f"Institution: {lead.get('institution_route', 'N/A')}\n"
        f"Action: Immediate personal outreach"
    )
    send_slack_notification(message)
    logger.info(f"High-value lead alert: {lead.get('contact_id')}")
