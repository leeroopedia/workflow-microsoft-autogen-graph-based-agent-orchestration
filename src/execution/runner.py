"""Graph workflow execution.

Provides functions to run a ``GraphFlow`` team to completion, either
collecting the full result or streaming events as they occur.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, AsyncGenerator, Dict, List, Optional, Sequence, Union

from autogen_agentchat.base import ChatAgent, TaskResult
from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
from autogen_agentchat.base import TerminationCondition
from autogen_agentchat.messages import BaseAgentEvent, BaseChatMessage
from autogen_agentchat.teams._group_chat._graph import DiGraph, GraphFlow
from autogen_agentchat.ui import Console

logger = logging.getLogger(__name__)


def _build_termination(config: Dict[str, Any]) -> Optional[TerminationCondition]:
    """Build a termination condition from config dict.

    Supports combining ``text_mention`` and ``max_messages`` with OR logic.
    """
    conditions: List[TerminationCondition] = []

    if text := config.get("text_mention"):
        conditions.append(TextMentionTermination(text))
    if max_msg := config.get("max_messages"):
        conditions.append(MaxMessageTermination(max_msg))

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    # Combine with OR
    result = conditions[0]
    for cond in conditions[1:]:
        result = result | cond
    return result


async def run_graph_workflow(
    participants: List[ChatAgent],
    graph: DiGraph,
    task: str,
    *,
    termination_config: Optional[Dict[str, Any]] = None,
    max_turns: Optional[int] = None,
) -> TaskResult:
    """Execute a graph workflow and return the result.

    This is the primary entry point for running a graph-based agent
    orchestration pipeline.  It constructs a ``GraphFlow`` team from the
    provided graph and participants, then runs it on the given task.

    Args:
        participants: Agent instances (must match graph nodes).
        graph: Validated ``DiGraph`` defining execution topology.
        task: The task description or prompt to submit to the team.
        termination_config: Optional dict with ``text_mention`` and/or
            ``max_messages`` keys to configure termination conditions.
        max_turns: Safety limit on total execution steps.

    Returns:
        ``TaskResult`` containing the full message thread and stop reason.
    """
    termination = _build_termination(termination_config or {})

    team = GraphFlow(
        participants=participants,
        graph=graph,
        termination_condition=termination,
        max_turns=max_turns,
    )

    logger.info("Running graph workflow with task: %s", task[:100])
    result = await Console(team.run_stream(task=task))
    logger.info("Workflow complete. Stop reason: %s", result.stop_reason)
    return result


async def run_graph_workflow_streaming(
    participants: List[ChatAgent],
    graph: DiGraph,
    task: str,
    *,
    termination_config: Optional[Dict[str, Any]] = None,
    max_turns: Optional[int] = None,
) -> AsyncGenerator[Union[BaseAgentEvent, BaseChatMessage, TaskResult], None]:
    """Execute a graph workflow and yield events as they occur.

    Unlike :func:`run_graph_workflow`, this function yields each agent
    event and message individually, allowing callers to process them
    incrementally (e.g., for real-time UIs).

    Args:
        participants: Agent instances (must match graph nodes).
        graph: Validated ``DiGraph`` defining execution topology.
        task: The task description or prompt to submit to the team.
        termination_config: Optional dict with termination settings.
        max_turns: Safety limit on total execution steps.

    Yields:
        Agent events, chat messages, and the final ``TaskResult``.
    """
    termination = _build_termination(termination_config or {})

    team = GraphFlow(
        participants=participants,
        graph=graph,
        termination_condition=termination,
        max_turns=max_turns,
    )

    logger.info("Streaming graph workflow with task: %s", task[:100])
    async for event in team.run_stream(task=task):
        yield event
