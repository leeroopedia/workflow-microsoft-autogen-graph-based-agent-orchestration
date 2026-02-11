"""Configuration loading and validation.

Loads workflow configuration from YAML files, providing defaults
and environment-variable overrides for sensitive values like API keys.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

import yaml
from dotenv import load_dotenv


def load_config(config_path: str | Path) -> Dict[str, Any]:
    """Load workflow configuration from a YAML file.

    Environment variables are loaded from a .env file (if present)
    before reading the YAML config.  The ``model.api_key`` field is
    automatically populated from the ``OPENAI_API_KEY`` environment
    variable when not explicitly set in the config file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the configuration file does not exist.
        yaml.YAMLError: If the file contains invalid YAML.
    """
    load_dotenv()

    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path, "r") as f:
        config: Dict[str, Any] = yaml.safe_load(f) or {}

    # Inject API key from environment if not in config
    model_cfg = config.get("model", {})
    if not model_cfg.get("api_key"):
        api_key = os.getenv("OPENAI_API_KEY", "")
        model_cfg["api_key"] = api_key
        config["model"] = model_cfg

    return config
