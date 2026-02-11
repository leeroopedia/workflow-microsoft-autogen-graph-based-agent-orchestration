#!/usr/bin/env python3
"""Example: Cyclic review loop — Write → Review → (loop or finalize).

A writer and reviewer iterate until the reviewer approves, then
a finalizer produces the polished output. Uses MessageFilterAgent
to prevent context explosion in the loop.
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

from src.agents.factory import create_agent, create_filtered_agent
from src.execution.runner import run_graph_workflow
from src.graph.builder import build_cyclic_graph
from src.utils.model_client import create_model_client


async def main() -> None:
    load_dotenv()

    model_client = create_model_client({
        "model": os.getenv("OPENAI_MODEL", "gpt-4o"),
        "api_key": os.getenv("OPENAI_API_KEY", ""),
    })

    # Create base agents
    writer_base = create_agent(
        "writer_base", model_client,
        system_message=(
            "You are a writer. Draft or revise content based on the task and any "
            "feedback from the reviewer. Produce high-quality text."
        ),
    )
    reviewer_base = create_agent(
        "reviewer_base", model_client,
        system_message=(
            "You are a reviewer. Evaluate the writer's output. "
            "If it is good, include APPROVE in your response. "
            "Otherwise, give specific feedback."
        ),
    )

    # Wrap with message filters for the loop
    writer = create_filtered_agent(
        "writer", writer_base,
        source_filters=[
            {"source": "reviewer", "position": "last", "count": 1},
            {"source": "writer", "position": "last", "count": 1},
        ],
    )
    reviewer = create_filtered_agent(
        "reviewer", reviewer_base,
        source_filters=[
            {"source": "writer", "position": "last", "count": 1},
        ],
    )

    finalizer = create_agent(
        "finalizer", model_client,
        system_message=(
            "You are a finalizer. Take the approved content and format it as "
            "a polished deliverable. End with TERMINATE."
        ),
    )

    participants, graph = build_cyclic_graph(
        agents=[writer, reviewer],
        exit_condition="APPROVE",
        exit_agent=finalizer,
    )

    result = await run_graph_workflow(
        participants=participants,
        graph=graph,
        task="Write a 200-word summary of the benefits of graph-based agent orchestration",
        termination_config={"text_mention": "TERMINATE", "max_messages": 30},
        max_turns=20,
    )
    print(f"\nCompleted with {len(result.messages)} messages.")


if __name__ == "__main__":
    asyncio.run(main())
