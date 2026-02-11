"""Tests for configuration loading."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import yaml

from src.utils.config import load_config


def test_load_config_valid():
    """Valid YAML config loads correctly."""
    data = {"model": {"model": "gpt-4o"}, "max_turns": 10}
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(data, f)
        f.flush()
        config = load_config(f.name)
    assert config["model"]["model"] == "gpt-4o"
    assert config["max_turns"] == 10


def test_load_config_missing_file():
    """Missing config file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_config("/nonexistent/path.yaml")


def test_load_config_injects_api_key(monkeypatch):
    """API key is populated from environment when missing from config."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-123")
    data = {"model": {"model": "gpt-4o"}}
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(data, f)
        f.flush()
        config = load_config(f.name)
    assert config["model"]["api_key"] == "sk-test-123"
