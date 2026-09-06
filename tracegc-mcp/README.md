# tracegc-mcp

Model Context Protocol (MCP) server integration for **TraceGC** context compaction. Exposes TraceGC's zero-LLM deterministic compaction engine as MCP tools over stdio transport so any MCP-compatible agent client (e.g. Claude Desktop, Claude Code, Cursor) can manage context traces directly.

---

## Features & Available MCP Tools

- **`add_event_tool(event: dict, context_id: str = None)`**: Appends a structured event (`set_var`, `tool_call`, `tool_result`, `decision`, `abandon`, etc.) to a trace. Auto-generates a unique `context_id` UUID if omitted.
- **`compact_tool(context_id: str)`**: Runs the deterministic compaction pipeline (dead-branch sweeping, override pruning, deduplication, cycle collapse) returning the compacted prompt and metrics.
- **`get_receipt_tool(node_id: str, context_id: str)`**: Recovers the original full unpruned event payload for any pruned node.
- **`get_trace_tool(context_id: str)`**: Inspects all stored events and event counts for an execution context.
- **`list_events_tool(context_id: str)`**: Alias for `get_trace_tool`.

---

## MCP Client Registration

### 1. Claude Desktop Configuration (`claude_desktop_config.json`)

Add `tracegc-mcp` to your Claude Desktop config (located at `%APPDATA%\Claude\claude_desktop_config.json` on Windows or `~/Library/Application Support/Claude/claude_desktop_config.json` on macOS):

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

### 2. Claude Code Registration

Register the MCP server with Claude Code CLI:

```bash
claude mcp add tracegc -- tracegc-mcp --db-path ./tracegc_sessions.db
```

Alternatively, run via Python directly:

```bash
claude mcp add tracegc -- python -m tracegc_mcp.server --db-path ./tracegc_sessions.db
```

---

## Command-Line Options

`tracegc-mcp` supports the following command-line flags:

```bash
tracegc-mcp --help
```

- `--db-path <PATH>`: Optional path to a SQLite database file for persistent context storage across server restarts (backed by `tracegc-storage`). Defaults to in-memory storage (`MemoryStore`).
- `--max-sessions <INT>`: Maximum number of active `TraceGC` session handles to maintain in the in-memory LRU cache (default: `100`).

---

## Python Programmatic Usage Example

```python
from tracegc_mcp import TraceGCMCPServer, add_event, compact, get_receipt, get_trace

# 1. Initialize server with SQLite persistent storage (or default MemoryStore)
server = TraceGCMCPServer(db_path="./tracegc.db", max_sessions=50)

# 2. Add events to an execution context trace
res1 = server.add_event({
    "id": "ev1",
    "type": "set_var",
    "timestamp": 100,
    "key": "database",
    "value": "postgres"
})
context_id = res1["context_id"]

server.add_event({
    "id": "ev2",
    "type": "set_var",
    "timestamp": 200,
    "key": "database",
    "value": "sqlite"
}, context_id=context_id)

# 3. Compact the context trace
result = server.compact(context_id=context_id)
print("Compacted Prompt:", result["prompt"])
# Output: "database = sqlite"
print("Pruned IDs:", result["pruned_ids"])
# Output: ['ev1']

# 4. Retrieve receipt for the pruned node
receipt = server.get_receipt(node_id="ev1", context_id=context_id)
print("Original Pruned Value:", receipt["receipt"]["value"])
# Output: "postgres"
```
