# tracegc-langgraph

> **`tracegc-langgraph`** provides deterministic, zero-LLM-call context compaction for [LangGraph](https://github.com/langchain-ai/langgraph) agents and state graphs, automatically pruning superseded node state and abandoned branches.

[![PyPI version](https://img.shields.io/pypi/v/tracegc-langgraph.svg)](https://pypi.org/project/tracegc-langgraph/)
[![Python versions](https://img.shields.io/pypi/pyversions/tracegc-langgraph.svg)](https://pypi.org/project/tracegc-langgraph/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Tests](https://github.com/tracegc/tracegc/actions/workflows/tests.yml/badge.svg)](https://github.com/tracegc/tracegc/actions/workflows/tests.yml)

---

## Why This Exists

LangGraph agents coordinate multi-step and cyclical graphs where nodes repeatedly update a shared state dictionary. Over multi-turn runs, state updates accumulate: older variable values, intermediate planning decisions, and abandoned branches remain in the execution record.

Re-submitting this uncompacted history to an LLM at each node step causes two problems:
1. **Token Bloat**: Rapidly expands input prompt token counts, increasing cost and response latency.
2. **Context Rot**: The model sees multiple historical values for the same key, risking hallucinations and decisions based on stale intermediate state.

`tracegc-langgraph` solves this with a one-line wrapper that diffs state transitions, detects superseded variables, and prunes dead branches in **~1–3 ms locally** with zero model calls.

---

## Installation

```bash
pip install tracegc-langgraph
```

*(Requires `tracegc` and `langgraph`.)*

---

## Quick Start (One-Line Wrap)

Wrap any `StateGraph` or compiled `CompiledStateGraph` with `wrap_graph()`. It automatically attaches state diffing and node tracking callbacks:

```python
from langgraph.graph import StateGraph, START, END
from tracegc_langgraph import wrap_graph

builder = StateGraph(dict)
builder.add_node("draft", lambda s: {"db": "mysql", "status": "drafting"})
builder.add_node("finalize", lambda s: {"db": "postgresql", "status": "active"})
builder.add_edge(START, "draft")
builder.add_edge("draft", "finalize")
builder.add_edge("finalize", END)

# 1-line wrap
graph = wrap_graph(builder)

# Run graph as normal
output = graph.invoke({})
assert output == {"db": "postgresql", "status": "active"}

# Compact accumulated graph context
result = graph.compact()
print(f"Surviving messages: {len(result.messages)} | Receipts: {len(result.receipts)}")
```

---

## Real Benchmark: Before & After Compaction

In a reproducible test benchmark with multi-line database schemas and versioned state updates:

| Metric | Raw History (Before) | Compacted (After) | Impact |
| :--- | :--- | :--- | :--- |
| **Recorded Events** | 6 events | 4 surviving events | 2 stale events pruned |
| **Token Count** | **489 tokens** | **404 tokens** | **17.4% reduction** (85 tokens saved) |
| **Execution Overhead** | — | **< 1 ms** | Zero LLM calls |
| **Audit Receipts** | — | **2 receipts** | 100% recoverable |

### Full Receipt Recovery

Pruned state is never permanently lost. Recover original superseded data at any time:

```python
# Recover the exact v1 state payload pruned by TraceGC
receipt = graph.get_receipt("set_draft_schema_schema_1788674273494")
print(receipt["key"], receipt["value"], receipt["pruned"])
# Output: schema ... True
```

---

## How It Compares

| Dimension | LangGraph `MemorySaver` | LLM Summarization | `tracegc-langgraph` |
| :--- | :--- | :--- | :--- |
| **Primary Purpose** | Thread checkpointing & time travel | Context reduction via text rewrite | **Deterministic context compaction** |
| **Stale State Pruning** | No (stores all versions) | Heuristic / lossy | **Yes (exact dependency DAG)** |
| **Latency Overhead** | Storage I/O | 5–30+ seconds | **< 2 ms** |
| **Cost** | Free (local) | High (burns LLM tokens) | **Free (zero LLM calls)** |
| **Determinism** | Yes | No (varies per run) | **Yes (100% reproducible)** |
| **Recoverability** | Roll back full checkpoint | None (paraphrased) | **Inline receipts (`get_receipt`)** |

> **Better Together:** `MemorySaver` persists session threads across restarts. `wrap_graph()` ensures that each active turn within that thread stays compact, minimal, and free of stale state.

---

## Monorepo Packages

- **[`tracegc`](../)** — Core deterministic context compaction library.
- **[`tracegc-crewai`](../tracegc-crewai/)** — Native `step_callback` for CrewAI agents and tasks.
- **[`tracegc-mcp`](../tracegc-mcp/)** — Model Context Protocol server for Claude Code, Cursor, and MCP clients.
- **[`tracegc-storage`](../tracegc-storage/)** — Canonical storage protocol and SQLite backend.

