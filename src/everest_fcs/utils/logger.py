"""Centralized logging infrastructure for Everest-FCS."""

import logging
from pathlib import Path


def setup_logger(
    name: str = "everest_fcs",
    log_directory: str = "logs",
    level: str = "INFO",
) -> logging.Logger:
    """Configure and return the application logger."""

    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    log_path = Path(log_directory)
    log_path.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")

    file_handler = logging.FileHandler(
        log_path / "everest.log",
        encoding="utf-8",
    )

    console_handler = logging.StreamHandler()

    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger
