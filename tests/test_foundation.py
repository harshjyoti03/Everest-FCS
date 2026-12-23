"""Foundation tests for Everest-FCS."""

import json
from pathlib import Path

from everest_fcs.main import PROJECT_ROOT, load_configuration
from everest_fcs.utils.logger import setup_logger


def test_project_configuration_exists():
    config_path = PROJECT_ROOT / "config" / "settings.json"

    assert config_path.exists()


def test_configuration_loads():
    config = load_configuration()

    assert isinstance(config, dict)
    assert config["application"]["name"] == "Everest-FCS"


def test_default_crs():
    config = load_configuration()

    assert config["geospatial"]["default_crs"] == "EPSG:4326"


def test_configuration_is_valid_json():
    config_path = PROJECT_ROOT / "config" / "settings.json"

    with config_path.open(encoding="utf-8") as file:
        config = json.load(file)

    assert "application" in config
    assert "geospatial" in config
    assert "logging" in config


def test_logger_initialization(tmp_path: Path):
    logger = setup_logger(
        name="everest_test_logger",
        log_directory=str(tmp_path),
    )

    logger.info("Foundation test successful")

    assert logger.handlers
    assert (tmp_path / "everest.log").exists()
