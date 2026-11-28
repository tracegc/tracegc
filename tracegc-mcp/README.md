# tracegc-mcp

> **`tracegc-mcp`** is a Model Context Protocol (MCP) server that exposes TraceGC's deterministic, zero-LLM-call context compaction to Claude Code, Cursor, and any MCP-compatible agent.

[![PyPI version](https://img.shields.io/pypi/v/tracegc-mcp.svg)](https://pypi.org/project/tracegc-mcp/)
[![Python versions](https://img.shields.io/pypi/pyversions/tracegc-mcp.svg)](https://pypi.org/project/tracegc-mcp/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Tests](https://github.com/tracegc/tracegc/actions/workflows/tests.yml/badge.svg)](https://github.com/tracegc/tracegc/actions/workflows/tests.yml)

---

## Why This Exists

Agentic coding tools (Claude Code, Cursor, Windsurf) run long-lived agent loops that generate huge volumes of context: initial setup instructions, obsolete file reads, superseded configuration flags, and failed terminal commands.

Without context management:
1. **Context Window Saturation**: Traces hit provider limits, forcing emergency context truncation that destroys original requirements and design decisions.
2. **High Latency & Costs**: Resending hundreds of stale tool outputs on every turn multiplies token costs and slows down agent response times.

`tracegc-mcp` runs locally as a standard MCP server over stdio. It allows agent clients to record events incrementally, compact history deterministically in **~1–3 ms**, and retrieve pruned information on-demand via audit receipts.

---

## Installation

```bash
pip install tracegc-mcp
```

*(Requires `tracegc` and `mcp`.)*

---

## MCP Client Configuration

### Claude Desktop (`claude_desktop_config.json`)

Add `tracegc-mcp` to your Claude configuration:

```json
{
  "mcpServers": {
    "tracegc": {
      "command": "tracegc-mcp",
      "args": ["--db-path", "./tracegc_sessions.db", "--max-sessions", "100"]
    }
  }
}
```

### Claude Code CLI

Register with a single command:

```bash
claude mcp add tracegc -- tracegc-mcp --db-path ./tracegc_sessions.db
```

> **Windows PowerShell users:** quote the delimiter — `claude mcp add tracegc "--" tracegc-mcp --db-path ./tracegc_sessions.db` — otherwise PowerShell swallows the bare `--` and Claude Code will error with "unknown option '--db-path'".

---

## Real Benchmark: Before & After Compaction

In a reproducible test where an agent configures staging cluster parameters and subsequently overrides them with production settings:

| Metric | Raw History (Before) | Compacted (After) | Impact |
| :--- | :--- | :--- | :--- |
| **Trace Events** | 3 events | 2 surviving events | 1 superseded write pruned |
| **Token Count** | **81 tokens** | **53 tokens** | **34.6% reduction** (28 tokens saved) |
| **Compaction Latency** | — | **< 1 ms** | Zero LLM calls |
| **Audit Receipts** | — | **1 receipt** | 100% recoverable |

### Full Receipt Recovery

Pruned parameters remain 100% retrievable through the `get_receipt_tool`:

```python
# Recovers: {"key": "cluster_config", "value": "host=staging...", "pruned": True}
receipt = server.get_receipt(node_id="cfg_v1", context_id=context_id)
```

---

## Available MCP Tools

- **`add_event_tool(event: dict, context_id: str = None)`**: Appends a structured event (`set_var`, `tool_call`, `tool_result`, `decision`, `abandon`) to a context trace.
- **`compact_tool(context_id: str)`**: Runs the deterministic compaction pipeline and returns the compacted prompt with inline receipts.
- **`get_receipt_tool(node_id: str, context_id: str)`**: Recovers the original unpruned event payload for any pruned node ID.
- **`get_trace_tool(context_id: str)`**: Inspects all events recorded in a session.
- **`list_events_tool(context_id: str)`**: Alias for `get_trace_tool`.

---

## How It Compares

| Dimension | Native Client Truncation | Hosted Memory SaaS (MemGPT) | `tracegc-mcp` |
| :--- | :--- | :--- | :--- |
| **Compaction Approach** | FIFO window drop (blind) | OS paging via LLM calls | **Deterministic graph DAG pruning** |
| **Preserves Initial Decisions** | No (drops oldest turns) | Probabilistic | **Yes (retains active root nodes)** |
| **Infrastructure** | None | Hosted vector DB / cloud service | **Local stdio process (zero infra)** |
| **Execution Latency** | 0 ms (lossy) | 2–10+ seconds | **< 2 ms (lossless receipts)** |
| **Cost** | Free (destroys data) | Subscription / token usage | **Free (zero LLM calls)** |

---

## Monorepo Packages

- **[`tracegc`](../)** — Core deterministic context compaction library.
- **[`tracegc-langgraph`](../tracegc-langgraph/)** — 1-line `wrap_graph` for LangGraph `StateGraph` workflows.
- **[`tracegc-crewai`](../tracegc-crewai/)** — Native `step_callback` for CrewAI agents and tasks.
- **[`tracegc-storage`](../tracegc-storage/)** — Canonical storage protocol and SQLite backend.

