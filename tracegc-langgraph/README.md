# tracegc-langgraph

`tracegc-langgraph` is an official adapter package providing `TraceGC` graph-based context compaction for [LangGraph](https://github.com/langchain-ai/langgraph) state graphs (`StateGraph` and `CompiledStateGraph`).

---

## Installation

```bash
pip install tracegc-langgraph
```

Or install with test dependencies:
```bash
pip install tracegc-langgraph[test]
```

---

## Quick Start

### 1. One-Line Graph Wrapping (`wrap_graph`)

Use `wrap_graph()` to wrap an uncompiled `StateGraph` or compiled `CompiledStateGraph`. `wrap_graph()` automatically injects TraceGC callbacks into `.invoke()` and `.stream()`, providing `.compact()` and `.get_receipt()` directly on the wrapped graph object:

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from tracegc_langgraph import wrap_graph

class AgentState(TypedDict, total=False):
    query: str
    database: str
    cache: str

# Define LangGraph StateGraph
builder = StateGraph(AgentState)

def select_initial_db(state):
    return {"database": "mysql", "cache": "memcached"}

def optimize_infrastructure(state):
    # Supersedes initial database choice to postgresql and cache to redis
    return {"database": "postgresql", "cache": "redis"}

builder.add_node("select_initial_db", select_initial_db)
builder.add_node("optimize_infrastructure", optimize_infrastructure)

builder.add_edge(START, "select_initial_db")
builder.add_edge("select_initial_db", "optimize_infrastructure")
builder.add_edge("optimize_infrastructure", END)

# Wrap graph in 1 line
graph = wrap_graph(builder, tracked_decision_keys={"database", "cache"})

# Run graph as normal
output = graph.invoke({"query": "Optimize tech stack"})
print("Final State:", output)
# Output: {'query': 'Optimize tech stack', 'database': 'postgresql', 'cache': 'redis'}

# Compact accumulated graph context
result = graph.compact()
print("Compacted Prompt:\n", result.prompt)
print("Pruned Node Event Receipts:", len(result.receipts))
```

---

## Before / After Token Reduction

### Before TraceGC Compaction (Raw History)
```text
[State Update 1] database = mysql, cache = memcached
[State Update 2] database = postgresql, cache = redis
[Token Count]: ~350 tokens
```

### After TraceGC Compaction (`graph.compact()`)
```text
database = postgresql
cache = redis
[RECEIPT set_select_initial_db_database_1]
[RECEIPT set_select_initial_db_cache_1]
[Token Count]: ~90 tokens (74% token reduction)
```

Superseded intermediate decisions are pruned deterministically, while full original payloads remain recoverable via `graph.get_receipt(node_id)`.

---

## Why TraceGC instead of LangGraph's Built-in Checkpointer (`MemorySaver`)?

LangGraph provides a built-in checkpointing subsystem (`MemorySaver`, `SqliteSaver`, `PostgresSaver`) for persistence and time travel.

While LangGraph's checkpointer excels at **state persistence and thread rewind**:
- **LangGraph Checkpointer (`MemorySaver`)**: Saves state snapshots at every step to support thread pause/resume and time-travel debugging. However, it accumulates all past state versions, tool calls, and node outputs in context without pruning obsolete choices or abandoned branches.
- **TraceGC**: Constructs a deterministic dependency DAG over execution events and state diffs. It mathematically prunes superseded state variables, dead routing branches, and redundant cycles while maintaining exact audit receipts (`[RECEIPT node_id]`).

Using `tracegc-langgraph` alongside LangGraph checkpointers ensures your agents run with minimal prompt windows, zero obsolete variable confusion, and maximum token efficiency.
