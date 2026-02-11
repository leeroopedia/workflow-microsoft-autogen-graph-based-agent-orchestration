"""Agent factory functions.

Provides convenience wrappers for creating ``AssistantAgent`` and
``MessageFilterAgent`` instances used as nodes in a graph workflow.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.agents import MessageFilterAgent
from autogen_agentchat.agents._message_filter_agent import (
    MessageFilterConfig,
    PerSourceFilter,
)
from autogen_core.models import ChatCompletionClient

logger = logging.getLogger(__name__)


def create_agent(
    name: str,
    model_client: ChatCompletionClient,
    *,
    system_message: str = "You are a helpful assistant.",
    description: str = "",
    tools: Optional[List[Any]] = None,
) -> AssistantAgent:
    """Create an ``AssistantAgent`` for use as a graph node.

    Args:
        name: Unique agent name (must match the graph node identifier).
        model_client: LLM client for the agent.
        system_message: System prompt defining the agent's role.
        description: Short description used by team-level components.
        tools: Optional list of tools available to the agent.

    Returns:
        Configured ``AssistantAgent`` instance.
    """
    logger.info("Creating agent: %s", name)
    kwargs: Dict[str, Any] = {
        "name": name,
        "model_client": model_client,
        "system_message": system_message,
    }
    if description:
        kwargs["description"] = description
    if tools:
        kwargs["tools"] = tools

    return AssistantAgent(**kwargs)


def create_filtered_agent(
    name: str,
    wrapped_agent: AssistantAgent,
    source_filters: Sequence[Dict[str, Any]],
) -> MessageFilterAgent:
    """Wrap an agent with a ``MessageFilterAgent`` for context control.

    This is essential for agents participating in graph cycles to prevent
    context explosion from accumulated message history.

    Args:
        name: Name for the filter wrapper (typically ``"{agent}_filtered"``).
        wrapped_agent: The inner agent to wrap.
        source_filters: List of filter specs, each a dict with keys:
            - ``source`` (str): Agent name to filter messages from.
            - ``position`` (str | None): ``"first"`` or ``"last"``.
            - ``count`` (int | None): Number of messages to keep.

    Returns:
        ``MessageFilterAgent`` wrapping the inner agent.

    Example::

        filters = [
            {"source": "reviewer", "position": "last", "count": 1},
            {"source": "writer", "position": "last", "count": 1},
        ]
        filtered = create_filtered_agent("writer_filtered", writer, filters)
    """
    per_source = [
        PerSourceFilter(
            source=f["source"],
            position=f.get("position"),
            count=f.get("count"),
        )
        for f in source_filters
    ]
    filter_config = MessageFilterConfig(per_source=per_source)

    logger.info("Creating filtered agent: %s (wrapping %s)", name, wrapped_agent.name)
    return MessageFilterAgent(
        name=name,
        wrapped_agent=wrapped_agent,
        filter=filter_config,
    )
