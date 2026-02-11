#!/usr/bin/env python3
"""Run a custom graph workflow defined programmatically.

Demonstrates how to use the DiGraphBuilder API directly for advanced
graph topologies that go beyond the built-in patterns (sequential,
parallel, conditional, cyclic).

Usage:
    python scripts/run_custom_graph.py --task "Design a REST API for a bookstore"
    python scripts/run_custom_graph.py --help
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

from autogen_agentchat.teams._group_chat._graph import DiGraphBuilder
from src.agents.factory import create_agent
from src.execution.runner import run_graph_workflow
from src.utils.model_client import create_model_client

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


async def main_async(task: str) -> None:
    """Build and execute a custom multi-pattern graph."""
    load_dotenv()

    model_client = create_model_client({
        "model": os.getenv("OPENAI_MODEL", "gpt-4o"),
        "api_key": os.getenv("OPENAI_API_KEY", ""),
    })

    # --- Create agents ---
    architect = create_agent(
        "architect", model_client,
        system_message="You are a software architect. Design the high-level structure and components.",
        description="Designs system architecture.",
    )
    backend_dev = create_agent(
        "backend_dev", model_client,
        system_message="You are a backend developer. Implement the server-side logic and API endpoints.",
        description="Implements backend logic.",
    )
    frontend_dev = create_agent(
        "frontend_dev", model_client,
        system_message="You are a frontend developer. Design the user interface and client-side components.",
        description="Implements frontend components.",
    )
    reviewer = create_agent(
        "reviewer", model_client,
        system_message=(
            "You are a code reviewer. Review the architecture, backend, and frontend designs. "
            "If everything looks good, include TERMINATE in your response. "
            "Otherwise, provide feedback."
        ),
        description="Reviews all components.",
    )

    # --- Build custom graph ---
    # Architecture -> parallel (backend, frontend) -> review
    builder = DiGraphBuilder()
    builder.add_node(architect)
    builder.add_node(backend_dev)
    builder.add_node(frontend_dev)
    builder.add_node(reviewer, activation="all")  # Wait for both devs

    builder.set_entry_point(architect)
    builder.add_edge(architect, backend_dev)
    builder.add_edge(architect, frontend_dev)
    builder.add_edge(backend_dev, reviewer)
    builder.add_edge(frontend_dev, reviewer)

    participants = builder.get_participants()
    graph = builder.build()

    # --- Execute ---
    result = await run_graph_workflow(
        participants=participants,
        graph=graph,
        task=task,
        termination_config={"text_mention": "TERMINATE", "max_messages": 20},
        max_turns=15,
    )

    logger.info("Custom workflow complete. Messages: %d", len(result.messages))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--task",
        type=str,
        default="Design a REST API for a bookstore application",
        help="Task description",
    )
    args = parser.parse_args()

    asyncio.run(main_async(args.task))


if __name__ == "__main__":
    main()
