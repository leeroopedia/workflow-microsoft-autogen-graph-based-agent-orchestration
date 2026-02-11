#!/usr/bin/env python3
"""Example: Parallel fan-out / fan-in workflow.

A coordinator fans out to multiple specialists working in parallel,
then a synthesizer merges their outputs.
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
from src.graph.builder import build_parallel_graph
from src.utils.model_client import create_model_client


async def main() -> None:
    load_dotenv()

    model_client = create_model_client({
        "model": os.getenv("OPENAI_MODEL", "gpt-4o"),
        "api_key": os.getenv("OPENAI_API_KEY", ""),
    })

    coordinator = create_agent(
        "coordinator", model_client,
        system_message="You are a coordinator. Describe the task for parallel specialists.",
    )
    analyst = create_agent(
        "analyst", model_client,
        system_message="You are an analyst. Provide quantitative analysis and data insights.",
    )
    creative = create_agent(
        "creative", model_client,
        system_message="You are a creative thinker. Propose innovative ideas and approaches.",
    )
    synthesizer = create_agent(
        "synthesizer", model_client,
        system_message="You are a synthesizer. Combine all inputs into a unified output. End with TERMINATE.",
    )

    participants, graph = build_parallel_graph(
        source=coordinator,
        parallel_agents=[analyst, creative],
        sink=synthesizer,
    )

    result = await run_graph_workflow(
        participants=participants,
        graph=graph,
        task="Propose a strategy for a small business to adopt AI tools",
        termination_config={"text_mention": "TERMINATE"},
        max_turns=15,
    )
    print(f"\nCompleted with {len(result.messages)} messages.")


if __name__ == "__main__":
    asyncio.run(main())
