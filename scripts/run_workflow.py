#!/usr/bin/env python3
"""Run a graph-based agent orchestration workflow.

Loads configuration from a YAML file, builds the agent graph, and
executes it on a user-provided task.

Usage:
    python scripts/run_workflow.py --config config/default.yaml --task "Write a blog post about AI agents"
    python scripts/run_workflow.py --config config/parallel.yaml --task "Analyze market trends for EV adoption"
    python scripts/run_workflow.py --config config/cyclic_review.yaml --task "Draft a technical proposal"
    python scripts/run_workflow.py --help
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agents.factory import create_agent, create_filtered_agent
from src.execution.runner import run_graph_workflow
from src.graph.builder import (
    build_conditional_graph,
    build_cyclic_graph,
    build_parallel_graph,
    build_sequential_graph,
)
from src.utils.config import load_config
from src.utils.model_client import create_model_client

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def build_agents_from_config(config: dict, model_client) -> dict:
    """Create agent instances from the config's ``agents`` section."""
    agents = {}
    for key, agent_cfg in config.get("agents", {}).items():
        agents[key] = create_agent(
            name=agent_cfg["name"],
            model_client=model_client,
            system_message=agent_cfg.get("system_message", "You are a helpful assistant."),
            description=agent_cfg.get("description", ""),
        )
    return agents


def apply_message_filters(agents: dict, config: dict) -> dict:
    """Wrap agents with MessageFilterAgent where configured."""
    filters_cfg = config.get("message_filters", {})
    for agent_key, source_filters in filters_cfg.items():
        if agent_key in agents:
            original = agents[agent_key]
            agents[agent_key] = create_filtered_agent(
                name=original.name,
                wrapped_agent=original,
                source_filters=source_filters,
            )
    return agents


def build_graph_from_config(agents: dict, config: dict):
    """Build the graph topology from the config's ``graph`` section."""
    graph_cfg = config.get("graph", {})
    pattern = graph_cfg.get("pattern", "sequential")

    if pattern == "sequential":
        agent_order = graph_cfg.get("agent_order", list(agents.keys()))
        ordered_agents = [agents[name] for name in agent_order]
        return build_sequential_graph(ordered_agents)

    elif pattern == "parallel":
        source = agents[graph_cfg["source"]]
        parallel = [agents[name] for name in graph_cfg["parallel_agents"]]
        sink = agents.get(graph_cfg.get("sink")) if graph_cfg.get("sink") else None
        return build_parallel_graph(source, parallel, sink)

    elif pattern == "conditional":
        source = agents[graph_cfg["source"]]
        branches = {
            cond: agents[name]
            for cond, name in graph_cfg.get("branches", {}).items()
        }
        default = agents.get(graph_cfg.get("default")) if graph_cfg.get("default") else None
        return build_conditional_graph(source, branches, default)

    elif pattern == "cyclic":
        loop_agents = [agents[name] for name in graph_cfg["loop_agents"]]
        exit_condition = graph_cfg["exit_condition"]
        exit_agent = agents.get(graph_cfg.get("exit_agent"))
        return build_cyclic_graph(loop_agents, exit_condition, exit_agent)

    else:
        raise ValueError(f"Unknown graph pattern: {pattern}")


async def main_async(config_path: str, task: str) -> None:
    """Main async entry point."""
    config = load_config(config_path)

    # Step 1: Create model client
    model_client = create_model_client(config["model"])

    # Step 2: Create agents
    agents = build_agents_from_config(config, model_client)

    # Step 3: Apply message filters (for cyclic patterns)
    agents = apply_message_filters(agents, config)

    # Step 4: Build graph
    participants, graph = build_graph_from_config(agents, config)

    # Step 5: Execute workflow
    result = await run_graph_workflow(
        participants=participants,
        graph=graph,
        task=task,
        termination_config=config.get("termination"),
        max_turns=config.get("max_turns"),
    )

    # Step 6: Summary
    logger.info("=" * 60)
    logger.info("Workflow completed")
    logger.info("Stop reason: %s", result.stop_reason)
    logger.info("Total messages: %d", len(result.messages))
    logger.info("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to YAML configuration file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--task",
        type=str,
        required=True,
        help="Task description for the agent workflow",
    )
    args = parser.parse_args()

    asyncio.run(main_async(args.config, args.task))


if __name__ == "__main__":
    main()
