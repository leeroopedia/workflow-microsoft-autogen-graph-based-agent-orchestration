"""Model client factory.

Creates an OpenAI-compatible chat completion client from a configuration
dictionary, supporting both OpenAI and Azure OpenAI endpoints.
"""

from __future__ import annotations

import logging
from typing import Any, Dict

from autogen_ext.models.openai import OpenAIChatCompletionClient

logger = logging.getLogger(__name__)


def create_model_client(model_config: Dict[str, Any]) -> OpenAIChatCompletionClient:
    """Create an OpenAI chat completion client from configuration.

    Args:
        model_config: Dictionary with keys ``model``, ``api_key``, and
            optionally ``base_url`` and ``organization``.

    Returns:
        Configured ``OpenAIChatCompletionClient`` instance.

    Raises:
        ValueError: If required fields are missing from the config.
    """
    model_name = model_config.get("model")
    api_key = model_config.get("api_key")

    if not model_name:
        raise ValueError("model_config must include 'model' (e.g. 'gpt-4o')")
    if not api_key:
        raise ValueError(
            "model_config must include 'api_key' or set OPENAI_API_KEY env var"
        )

    kwargs: Dict[str, Any] = {
        "model": model_name,
        "api_key": api_key,
    }

    if base_url := model_config.get("base_url"):
        kwargs["base_url"] = base_url
    if organization := model_config.get("organization"):
        kwargs["organization"] = organization

    logger.info("Creating model client for %s", model_name)
    return OpenAIChatCompletionClient(**kwargs)
