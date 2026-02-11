"""Tests for graph builder helpers.

These tests verify that the graph builder functions produce valid
DiGraph objects with the correct topology, without requiring an
LLM backend (agents are mocked).
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.graph.builder import (
    build_conditional_graph,
    build_parallel_graph,
    build_sequential_graph,
)


def _mock_agent(name: str) -> MagicMock:
    """Create a mock ChatAgent with a given name."""
    agent = MagicMock()
    agent.name = name
    agent.description = f"Mock agent {name}"
    agent.produced_message_types = []
    return agent


def test_sequential_graph_two_agents():
    """Sequential graph with two agents has correct structure."""
    a = _mock_agent("a")
    b = _mock_agent("b")
    participants, graph = build_sequential_graph([a, b])
    assert len(participants) == 2
    assert graph.default_start_node == "a"
    assert "a" in graph.nodes
    assert "b" in graph.nodes


def test_sequential_graph_needs_two_agents():
    """Sequential graph requires at least two agents."""
    a = _mock_agent("a")
    with pytest.raises(ValueError, match="at least 2"):
        build_sequential_graph([a])


def test_parallel_graph_with_sink():
    """Parallel graph fans out and converges into a sink."""
    source = _mock_agent("source")
    p1 = _mock_agent("p1")
    p2 = _mock_agent("p2")
    sink = _mock_agent("sink")
    participants, graph = build_parallel_graph(source, [p1, p2], sink)
    assert len(participants) == 4
    assert graph.default_start_node == "source"
    assert "sink" in graph.nodes


def test_parallel_graph_without_sink():
    """Parallel graph without a sink just fans out."""
    source = _mock_agent("source")
    p1 = _mock_agent("p1")
    p2 = _mock_agent("p2")
    participants, graph = build_parallel_graph(source, [p1, p2])
    assert len(participants) == 3
    assert "source" in graph.nodes


def test_conditional_graph():
    """Conditional graph creates edges with string conditions."""
    source = _mock_agent("source")
    branch_a = _mock_agent("branch_a")
    branch_b = _mock_agent("branch_b")
    participants, graph = build_conditional_graph(
        source, {"option_a": branch_a, "option_b": branch_b}
    )
    assert len(participants) == 3
    assert graph.default_start_node == "source"
    # Source node should have conditional edges
    source_edges = graph.nodes["source"].edges
    assert len(source_edges) == 2
