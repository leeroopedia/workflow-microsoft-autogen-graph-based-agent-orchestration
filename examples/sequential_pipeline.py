#!/usr/bin/env python3
"""Example: Sequential pipeline — Plan → Research → Write.

A straightforward three-agent chain where each agent's output is
passed to the next agent in order.
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

from src.agents.factory import create_agent
from src.execution.runner import run_graph_workflow
from src.graph.builder import build_sequential_graph
from src.utils.model_client import create_model_client


async def main() -> None:
    load_dotenv()

    model_client = create_model_client({
        "model": os.getenv("OPENAI_MODEL", "gpt-4o"),
        "api_key": os.getenv("OPENAI_API_KEY", ""),
    })

    planner = create_agent(
        "planner", model_client,
        system_message="You are a planner. Break the task into 3-5 clear steps.",
    )
    researcher = create_agent(
        "researcher", model_client,
        system_message="You are a researcher. Provide detailed information for each step in the plan.",
    )
    writer = create_agent(
        "writer", model_client,
        system_message="You are a writer. Produce a polished final output based on the research. End with TERMINATE.",
    )

    participants, graph = build_sequential_graph([planner, researcher, writer])

    result = await run_graph_workflow(
        participants=participants,
        graph=graph,
        task="Write a concise guide on getting started with graph databases",
        termination_config={"text_mention": "TERMINATE"},
        max_turns=10,
    )
    print(f"\nCompleted with {len(result.messages)} messages.")


if __name__ == "__main__":
    asyncio.run(main())
