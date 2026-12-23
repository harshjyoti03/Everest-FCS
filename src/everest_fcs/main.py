"""Everest-FCS application entry point."""

import json
from pathlib import Path

from everest_fcs.utils.logger import setup_logger

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_configuration() -> dict:
    """Load application configuration from the project directory."""

    config_path = PROJECT_ROOT / "config" / "settings.json"

    with config_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def main() -> None:
    """Initialize the Everest-FCS application."""

    config = load_configuration()

    logging_config = config["logging"]

    logger = setup_logger(
        log_directory=str(PROJECT_ROOT / logging_config["directory"]),
        level=logging_config["level"],
    )

    logger.info("Everest-FCS initialization started")
    logger.info("Application: %s", config["application"]["name"])
    logger.info("Version: %s", config["application"]["version"])
    logger.info("Default CRS: %s", config["geospatial"]["default_crs"])
    logger.info("Application initialization successful")


if __name__ == "__main__":
    main()
