# tracegc-crewai

> **`tracegc-crewai`** provides deterministic, zero-LLM-call context compaction for [CrewAI](https://github.com/crewAIInc/crewAI) agents and crews, automatically pruning superseded decisions and failed step outputs via native callbacks.

[![PyPI version](https://img.shields.io/pypi/v/tracegc-crewai.svg)](https://pypi.org/project/tracegc-crewai/)
[![Python versions](https://img.shields.io/pypi/pyversions/tracegc-crewai.svg)](https://pypi.org/project/tracegc-crewai/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Tests](https://github.com/tracegc/tracegc/actions/workflows/tests.yml/badge.svg)](https://github.com/tracegc/tracegc/actions/workflows/tests.yml)

---

## Why This Exists

CrewAI agents coordinate complex multi-task workflows: investigating problems, querying databases, running command steps, and debating architectures. Throughout a run, agents produce extensive logs—temporary trial-and-error attempts, query timeouts, and superseded intermediate decisions.

Leaving this uncompacted step output in the crew's running context window causes:
1. **Token Bloat**: Each subsequent agent re-reads obsolete thoughts and failed commands, driving up token consumption.
2. **Action Loops & Confusion**: Agents get distracted by older, superseded decisions (e.g. attempting to use a database engine that was already replaced).

`tracegc-crewai` hooks directly into CrewAI's `step_callback` to normalize execution steps into a dependency DAG, deterministically pruning dead paths and superseded state in **~1–3 ms locally** with zero model calls.

---

## Installation

```bash
pip install tracegc-crewai
```

*(Requires `tracegc` and `crewai`.)*

---

## Quick Start (Native `step_callback`)

Pass `create_step_callback()` directly to any CrewAI `Crew` or `Agent`:

```python
from crewai import Agent, Crew, Task
from tracegc_crewai import create_step_callback

# 1-line callback setup
step_cb = create_step_callback(tracked_decision_keys={"database"})

agent = Agent(role="Architect", goal="Configure infrastructure", backstory="Staff DevOps")
task = Task(description="Optimize database choice", expected_output="Tech stack", agent=agent)

crew = Crew(agents=[agent], tasks=[task], step_callback=step_cb)
# crew.kickoff()

# Compact accumulated step context on-demand
result = step_cb.compact()
print(f"Surviving messages: {len(result.messages)} | Pruned receipts: {len(result.receipts)}")
```

---

## Real Benchmark: Before & After Compaction

In a reproducible test where an agent encounters a database query timeout, creates an index, and re-executes successfully:

```python
from tracegc_crewai import compact_messages

# Compact raw history containing a failed query attempt and successful retry
res = compact_messages(crew_history)
```

| Metric | Raw Steps (Before) | Compacted (After) | Impact |
| :--- | :--- | :--- | :--- |
| **Step Messages** | 3 steps | 1 surviving message | 2 failed/superseded steps pruned |
| **Token Count** | **135 tokens** | **66 tokens** | **51.1% reduction** (69 tokens saved) |
| **Execution Latency** | — | **< 1 ms** | Zero LLM calls |
| **Audit Receipts** | — | **6 receipts** | 100% recoverable |

### Full Receipt Recovery

Every pruned tool execution or failed attempt is preserved as an audit receipt:

```python
# Inspect reasons for pruning
for receipt in res.receipts:
    print(f"Pruned {receipt.node_id}: {receipt.reason}")
# Output: Pruned ext_msg_0_0: superseded by ext_msg_2_0
```

---

## How It Compares

| Dimension | CrewAI `memory=True` | LLM Summarization | `tracegc-crewai` |
| :--- | :--- | :--- | :--- |
| **Primary Mechanism** | Vector RAG (ChromaDB) | Model-driven prompt rewrite | **Deterministic graph DAG pruning** |
| **Stale State Pruning** | No (retains full history) | Heuristic (lossy) | **Yes (superseded writes & errors)** |
| **Execution Speed** | Vector embedding latency | 5–30+ seconds | **< 2 ms** |
| **Cost** | Embedding API calls | High (burns LLM tokens) | **Free (zero LLM calls)** |
| **Determinism** | No (top-k search varies) | No (varies per run) | **Yes (100% reproducible)** |
| **Provenance** | Vector similarity distance | None (re-written text) | **Exact receipts (`get_receipt`)** |

> **Better Together:** CrewAI's `memory=True` provides semantic search across distinct runs. `tracegc-crewai` ensures the current execution thread stays compact and free of obsolete decisions.

---

## Monorepo Packages

- **[`tracegc`](../)** — Core deterministic context compaction library.
- **[`tracegc-langgraph`](../tracegc-langgraph/)** — 1-line `wrap_graph` for LangGraph `StateGraph` workflows.
- **[`tracegc-mcp`](../tracegc-mcp/)** — Model Context Protocol server for Claude Code, Cursor, and MCP clients.
- **[`tracegc-storage`](../tracegc-storage/)** — Canonical storage protocol and SQLite backend.

