"""Graph construction helpers.

Convenience functions that build common graph topologies on top of the
``DiGraphBuilder`` fluent API.  Each function accepts a list of agents
and returns a ``(participants, digraph)`` tuple ready for ``GraphFlow``.
"""

from __future__ import annotations

import logging
from typing import Callable, Dict, List, Optional, Tuple, Union

from autogen_agentchat.base import ChatAgent
from autogen_agentchat.messages import BaseChatMessage
from autogen_agentchat.teams._group_chat._graph import DiGraph, DiGraphBuilder

logger = logging.getLogger(__name__)


def build_sequential_graph(
    agents: List[ChatAgent],
) -> Tuple[List[ChatAgent], DiGraph]:
    """Build a sequential chain: agent_0 -> agent_1 -> ... -> agent_n.

    Args:
        agents: Ordered list of agents forming the chain.

    Returns:
        Tuple of (participants list, validated DiGraph).

    Raises:
        ValueError: If fewer than two agents are provided.
    """
    if len(agents) < 2:
        raise ValueError("Sequential graph requires at least 2 agents")

    builder = DiGraphBuilder()
    for agent in agents:
        builder.add_node(agent)

    builder.set_entry_point(agents[0])

    for i in range(len(agents) - 1):
        builder.add_edge(agents[i], agents[i + 1])

    logger.info(
        "Built sequential graph: %s",
        " -> ".join(a.name for a in agents),
    )
    return builder.get_participants(), builder.build()


def build_parallel_graph(
    source: ChatAgent,
    parallel_agents: List[ChatAgent],
    sink: Optional[ChatAgent] = None,
) -> Tuple[List[ChatAgent], DiGraph]:
    """Build a fan-out (and optional fan-in) graph.

    ``source`` fans out to all ``parallel_agents``.  If ``sink`` is given,
    all parallel agents converge into it.

    Args:
        source: The starting agent.
        parallel_agents: Agents that execute concurrently.
        sink: Optional merge agent that waits for all parallel results.

    Returns:
        Tuple of (participants list, validated DiGraph).
    """
    builder = DiGraphBuilder()
    builder.add_node(source)
    builder.set_entry_point(source)

    for agent in parallel_agents:
        builder.add_node(agent)
        builder.add_edge(source, agent)

    if sink is not None:
        builder.add_node(sink, activation="all")
        for agent in parallel_agents:
            builder.add_edge(agent, sink)

    node_names = [source.name] + [a.name for a in parallel_agents]
    if sink:
        node_names.append(sink.name)
    logger.info("Built parallel graph: %s", " | ".join(node_names))
    return builder.get_participants(), builder.build()


def build_conditional_graph(
    source: ChatAgent,
    branches: Dict[str, ChatAgent],
    default: Optional[ChatAgent] = None,
) -> Tuple[List[ChatAgent], DiGraph]:
    """Build a conditional branching graph.

    ``source`` routes to one of several ``branches`` based on string
    conditions evaluated against the source agent's output message.

    Args:
        source: The decision-making agent.
        branches: Mapping of condition strings to target agents.  If the
            source agent's output contains the condition string, that
            branch is taken.
        default: Optional fallback agent when no condition matches.

    Returns:
        Tuple of (participants list, validated DiGraph).
    """
    builder = DiGraphBuilder()
    builder.add_node(source)
    builder.set_entry_point(source)

    for condition_text, agent in branches.items():
        builder.add_node(agent)
        builder.add_edge(source, agent, condition=condition_text)

    if default is not None:
        builder.add_node(default)
        builder.add_edge(source, default)

    logger.info(
        "Built conditional graph: %s -> {%s}",
        source.name,
        ", ".join(f"{k}: {v.name}" for k, v in branches.items()),
    )
    return builder.get_participants(), builder.build()


def build_cyclic_graph(
    agents: List[ChatAgent],
    exit_condition: Union[str, Callable[[BaseChatMessage], bool]],
    exit_agent: Optional[ChatAgent] = None,
) -> Tuple[List[ChatAgent], DiGraph]:
    """Build an iterative loop graph with an exit condition.

    Agents execute in sequence and loop back to the first agent until
    the ``exit_condition`` is satisfied, at which point execution either
    ends or proceeds to ``exit_agent``.

    Args:
        agents: Agents forming the loop body (minimum 2).
        exit_condition: String or callable that, when matched on the
            last agent's output, breaks the loop.
        exit_agent: Optional agent to execute after the loop exits.

    Returns:
        Tuple of (participants list, validated DiGraph).

    Raises:
        ValueError: If fewer than two agents are provided.
    """
    if len(agents) < 2:
        raise ValueError("Cyclic graph requires at least 2 agents")

    builder = DiGraphBuilder()
    for agent in agents:
        builder.add_node(agent)

    builder.set_entry_point(agents[0])

    # Forward chain through the loop body
    for i in range(len(agents) - 1):
        builder.add_edge(agents[i], agents[i + 1])

    # Loop-back edge (unconditional — fires when exit condition is NOT met)
    last_agent = agents[-1]
    first_agent = agents[0]

    # Exit edge from last agent
    if exit_agent is not None:
        builder.add_node(exit_agent)
        builder.add_edge(last_agent, exit_agent, condition=exit_condition)
    else:
        # Self-terminating: the exit condition will trigger graph completion
        builder.add_edge(last_agent, first_agent)
        # We need the exit condition on a separate edge — restructure
        # Actually, for cyclic graphs, the pattern is:
        #   last -> first (loop back, no condition = always fires if exit doesn't)
        #   last -> exit_agent (exit condition)
        # Without an exit_agent, we must provide one to break the cycle.
        # Re-raise with guidance.
        raise ValueError(
            "Cyclic graph requires an exit_agent to break the loop. "
            "Provide an agent that executes after the exit_condition is met."
        )

    # Loop-back edge (fires when exit condition is NOT met)
    builder.add_edge(last_agent, first_agent)

    logger.info(
        "Built cyclic graph: %s (exit on %s)",
        " -> ".join(a.name for a in agents),
        exit_condition if isinstance(exit_condition, str) else "<callable>",
    )
    return builder.get_participants(), builder.build()
