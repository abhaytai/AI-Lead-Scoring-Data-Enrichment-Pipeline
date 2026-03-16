"""Dispatch notifications via webhooks (Slack, WhatsApp)."""

from __future__ import annotations

from typing import Any, Dict, List

import requests

from config.settings import SLACK_WEBHOOK_URL, WHATSAPP_API_TOKEN, WHATSAPP_API_URL
from src.utils.logger import get_logger

logger = get_logger(__name__)


def send_slack_notification(message: str) -> bool:
    """Send a notification to Slack via incoming webhook."""
    if not SLACK_WEBHOOK_URL:
        logger.warning("Slack webhook URL not configured")
        return False

    try:
        response = requests.post(
            SLACK_WEBHOOK_URL,
            json={"text": message},
            timeout=10,
        )
        response.raise_for_status()
        logger.info("Slack notification sent")
        return True
    except requests.RequestException as e:
        logger.error(f"Slack notification failed: {e}")
        return False


def send_whatsapp_message(phone: str, message: str) -> bool:
    """Send a WhatsApp message via WATI API."""
    if not WHATSAPP_API_URL or not WHATSAPP_API_TOKEN:
        logger.warning("WhatsApp API not configured")
        return False

    try:
        response = requests.post(
            f"{WHATSAPP_API_URL}/sendSessionMessage/{phone}",
            headers={
                "Authorization": f"Bearer {WHATSAPP_API_TOKEN}",
                "Content-Type": "application/json",
            },
            json={"messageText": message},
            timeout=10,
        )
        response.raise_for_status()
        logger.info(f"WhatsApp message sent to {phone}")
        return True
    except requests.RequestException as e:
        logger.error(f"WhatsApp send failed: {e}")
        return False


def notify_hot_leads(leads: List[Dict[str, Any]]) -> None:
    """Send alerts for HOT tier leads."""
    hot_leads = [l for l in leads if l.get("tier") == "HOT"]
    if not hot_leads:
        return

    # Slack summary
    names = ", ".join(l.get("full_name", "Unknown") for l in hot_leads[:10])
    message = (
        f"\U0001f525 *{len(hot_leads)} HOT leads detected!*\n"
        f"Top leads: {names}\n"
        f"Action: Priority call within 24 hours"
    )
    send_slack_notification(message)

    logger.info(f"Notified {len(hot_leads)} hot leads")
