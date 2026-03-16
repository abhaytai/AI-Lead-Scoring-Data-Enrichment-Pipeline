"""Structured logging configuration using Loguru."""

from __future__ import annotations

import sys
from pathlib import Path

from loguru import logger

from config.settings import BASE_DIR, LOG_LEVEL


def setup_logger() -> None:
    """Configure loguru with console + rotating file sinks."""
    logger.remove()  # Remove default handler

    # Console sink
    logger.add(
        sys.stderr,
        level=LOG_LEVEL,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        colorize=True,
    )

    # File sink with rotation
    log_dir = BASE_DIR / "logs"
    log_dir.mkdir(exist_ok=True)

    logger.add(
        str(log_dir / "pipeline_{time}.log"),
        level="DEBUG",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
        rotation="10 MB",
        retention="30 days",
        compression="gz",
        serialize=True,
    )


def get_logger(name: str = __name__) -> logger.__class__:
    """Return a contextualized logger instance."""
    return logger.bind(module=name)


# Auto-setup on import
setup_logger()
