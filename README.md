# Graph-Based Agent Orchestration with Microsoft AutoGen

> Orchestrate LLM-powered agents through directed graphs with sequential, parallel, conditional, and cyclic execution patterns using AutoGen's GraphFlow and DiGraphBuilder APIs.

## Overview

### What is this?

This workflow lets you wire up multiple AI agents into a directed graph where each agent is a node and the edges define the execution order and branching logic. Instead of a rigid turn-taking loop, you define exactly which agents run, in what order, under what conditions, and whether they execute in parallel or in sequence.

### Why use this?

Standard multi-agent patterns (round-robin, selector-based) are limited when your process has branching logic, parallel workstreams, or iterative review loops. Graph-based orchestration gives you fine-grained control over execution flow — the same kind of control you get from workflow engines like Airflow, but applied to LLM agents.

Without this, you would need to manually coordinate agents with custom async code, handling dependency tracking, parallel execution, conditional routing, and cycle detection yourself.

### When to use this?

Use graph-based orchestration when your agent workflow requires structured control flow beyond simple turn-taking:

**Example use cases:**
- Multi-stage content pipelines where planning, research, and writing happen in sequence
- Parallel analysis where multiple specialist agents process the same input concurrently, then a synthesizer merges results
- Review loops where a writer and reviewer iterate until quality criteria are met
- Complex business processes with conditional routing based on agent output

---

## Quick Start

### Prerequisites

- Python 3.10+
- An OpenAI API key (or compatible endpoint)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-microsoft-autogen-graph-based-agent-orchestration.git
cd workflow-microsoft-autogen-graph-based-agent-orchestration
pip install -r requirements.txt
```

### Set up your API key

```bash
cp .env.example .env
# Edit .env and add your OpenAI API key
```

### Basic Usage

```bash
# Run the default sequential pipeline (Plan → Research → Write)
python scripts/run_workflow.py \
  --config config/default.yaml \
  --task "Write a concise guide on getting started with graph databases"

# Run a parallel fan-out workflow
python scripts/run_workflow.py \
  --config config/parallel.yaml \
  --task "Propose a strategy for a small business to adopt AI tools"

# Run a cyclic review loop
python scripts/run_workflow.py \
  --config config/cyclic_review.yaml \
  --task "Draft a technical proposal for migrating to microservices"
```

---

## Project Structure

```
workflow-microsoft-autogen-graph-based-agent-orchestration/
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── config/
│   ├── default.yaml            # Sequential pipeline config
│   ├── parallel.yaml           # Parallel fan-out / fan-in config
│   └── cyclic_review.yaml      # Iterative review loop config
├── src/
│   ├── __init__.py
│   ├── agents/
│   │   ├── __init__.py
│   │   └── factory.py          # Agent creation and MessageFilter wrapping
│   ├── graph/
│   │   ├── __init__.py
│   │   └── builder.py          # Graph topology construction helpers
│   ├── execution/
│   │   ├── __init__.py
│   │   └── runner.py           # GraphFlow execution and streaming
│   └── utils/
│       ├── __init__.py
│       ├── config.py           # YAML config loading with env var support
│       └── model_client.py     # OpenAI model client factory
├── scripts/
│   ├── run_workflow.py         # Config-driven entry point
│   └── run_custom_graph.py     # Programmatic graph example
├── examples/
│   ├── sequential_pipeline.py  # Minimal sequential example
│   ├── parallel_fanout.py      # Minimal parallel example
│   └── cyclic_review_loop.py   # Minimal cyclic example
└── tests/
    ├── __init__.py
    ├── test_config.py
    └── test_graph_builder.py
```

**Why this structure?** The code is organized by responsibility — agent creation, graph construction, and execution are separate concerns. Config files define the topology declaratively, while `scripts/` provides CLI entry points and `examples/` shows minimal standalone usage of each pattern. This separation makes it straightforward to swap patterns, add new agents, or integrate graph orchestration into a larger application.

---

## Configuration

All YAML config files follow the same structure. You define the model, agents, graph topology, and termination conditions.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model.model` | OpenAI model name | `gpt-4o` |
| `model.api_key` | API key (or use `OPENAI_API_KEY` env var) | — |
| `model.base_url` | Custom endpoint (Azure, etc.) | — |
| `termination.text_mention` | Stop when this text appears in output | `TERMINATE` |
| `termination.max_messages` | Safety limit on total messages | `20` |
| `max_turns` | Maximum graph traversal steps | `15` |
| `graph.pattern` | Graph topology type | `sequential` |

### Graph Patterns

| Pattern | Description | Config key |
|---------|-------------|------------|
| `sequential` | A → B → C chain | `graph.agent_order` |
| `parallel` | Fan-out to parallel agents, optional fan-in | `graph.source`, `graph.parallel_agents`, `graph.sink` |
| `conditional` | Branch based on output content | `graph.source`, `graph.branches` |
| `cyclic` | Iterative loop with exit condition | `graph.loop_agents`, `graph.exit_condition`, `graph.exit_agent` |

---

## Detailed Usage

### Step-by-Step Workflow

1. **Design the graph** — Decide which agents you need and how they connect (sequential, parallel, conditional, or cyclic).

2. **Create agents** — Each agent has a name, system message defining its role, and shares a model client. Names must match graph node identifiers.

3. **Build the graph** — Use the helper functions in `src/graph/builder.py` for common patterns, or use `DiGraphBuilder` directly for custom topologies.

4. **Configure execution** — Set termination conditions (text match, message limit) and a max-turns safety limit.

5. **Run** — Submit a task string. The GraphFlow engine executes agents according to the graph, handling parallel branches and conditional routing automatically.

6. **Collect results** — The `TaskResult` contains the full message thread from all agents that executed, the execution order, and the stop reason.

### Custom Graph (Programmatic)

For topologies beyond the four built-in patterns, use the `DiGraphBuilder` API directly:

```python
from autogen_agentchat.teams._group_chat._graph import DiGraphBuilder

builder = DiGraphBuilder()
builder.add_node(agent_a)
builder.add_node(agent_b)
builder.add_node(agent_c, activation="all")  # Wait for all parents

builder.set_entry_point(agent_a)
builder.add_edge(agent_a, agent_b)
builder.add_edge(agent_a, agent_c)
builder.add_edge(agent_b, agent_c)

# Conditional edge with a callable
builder.add_edge(agent_c, agent_d, condition=lambda msg: "error" not in msg.content.lower())

participants = builder.get_participants()
graph = builder.build()
```

See `scripts/run_custom_graph.py` for a complete example.

### Message Filtering for Loops

Agents in cyclic graphs accumulate message history on each iteration. Use `MessageFilterAgent` to limit context:

```python
from src.agents.factory import create_filtered_agent

filtered_writer = create_filtered_agent(
    "writer", writer_agent,
    source_filters=[
        {"source": "reviewer", "position": "last", "count": 1},
        {"source": "writer", "position": "last", "count": 1},
    ],
)
```

This ensures the writer only sees the most recent message from each source on every loop iteration.

### Environment Variables

| Variable | Description |
|----------|-------------|
| `OPENAI_API_KEY` | OpenAI API key |
| `OPENAI_MODEL` | Model override (used by example scripts) |
| `OPENAI_BASE_URL` | Custom endpoint URL |

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The project uses standard Python conventions with type hints on all function signatures. Format with `black` and lint with `ruff` if desired.

---

## References

- [Microsoft AutoGen Repository](https://github.com/microsoft/autogen)
- [AutoGen AgentChat User Guide](https://microsoft.github.io/autogen/stable/user-guide/agentchat-user-guide/)
- [GraphFlow and DiGraphBuilder API](https://microsoft.github.io/autogen/stable/reference/python/autogen_agentchat/autogen_agentchat.teams.html)

---

## License

MIT
