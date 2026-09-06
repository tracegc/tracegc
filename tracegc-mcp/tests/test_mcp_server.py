import concurrent.futures
import pytest

from tracegc_mcp import (
    TraceGCMCPServer,
    add_event,
    compact,
    create_mcp_server,
    get_receipt,
    get_trace,
    list_events,
)


def test_mcp_server_end_to_end_memory_store():
    """Verify add_event -> compact -> get_receipt -> get_trace round-trip with MemoryStore."""
    server = TraceGCMCPServer()

    # 1. Add events (including an overridden set_var)
    res1 = server.add_event(
        {"id": "e1", "type": "set_var", "timestamp": 100, "key": "model", "value": "v1"}
    )
    assert res1["status"] == "ok"
    ctx_id = res1["context_id"]
    assert ctx_id is not None

    res2 = server.add_event(
        {"id": "e2", "type": "set_var", "timestamp": 200, "key": "model", "value": "v2"},
        context_id=ctx_id,
    )
    assert res2["status"] == "ok"
    assert res2["context_id"] == ctx_id

    # 2. Inspect trace before compact
    trace_before = server.get_trace(context_id=ctx_id)
    assert trace_before["status"] == "ok"
    assert trace_before["event_count"] == 2

    # 3. Compact context
    comp_res = server.compact(context_id=ctx_id)
    assert comp_res["status"] == "ok"
    assert comp_res["context_id"] == ctx_id
    assert "e1" in comp_res["pruned_ids"]
    assert "e2" not in comp_res["pruned_ids"]

    # 4. Retrieve receipt for pruned node
    rcpt_res = server.get_receipt(node_id="e1", context_id=ctx_id)
    assert rcpt_res["status"] == "ok"
    assert rcpt_res["context_id"] == ctx_id
    assert rcpt_res["node_id"] == "e1"
    assert rcpt_res["receipt"]["pruned"] is True
    assert rcpt_res["receipt"]["key"] == "model"
    assert rcpt_res["receipt"]["value"] == "v1"


def test_mcp_server_end_to_end_sqlite_store(tmp_path):
    """Verify add_event -> compact -> get_receipt -> get_trace round-trip with SQLiteStore."""
    db_file = str(tmp_path / "test_mcp.db")
    server = TraceGCMCPServer(db_path=db_file)
    ctx_id = "sqlite_context_1"

    # Add events
    res1 = server.add_event(
        {"id": "s1", "type": "set_var", "timestamp": 10, "key": "env", "value": "dev"},
        context_id=ctx_id,
    )
    assert res1["status"] == "ok"

    res2 = server.add_event(
        {"id": "s2", "type": "set_var", "timestamp": 20, "key": "env", "value": "prod"},
        context_id=ctx_id,
    )
    assert res2["status"] == "ok"

    # Compact
    comp_res = server.compact(context_id=ctx_id)
    assert comp_res["status"] == "ok"
    assert "s1" in comp_res["pruned_ids"]

    # Receipt
    rcpt_res = server.get_receipt(node_id="s1", context_id=ctx_id)
    assert rcpt_res["status"] == "ok"
    assert rcpt_res["receipt"]["value"] == "dev"


def test_sqlite_eviction_and_reaccess(tmp_path):
    """Verify that evicting an in-memory session handle for SQLiteStore allows disk re-loading
    and subsequent writes/compaction append seamlessly to the reloaded state without losing continuity."""
    db_file = str(tmp_path / "test_eviction.db")
    server = TraceGCMCPServer(db_path=db_file, max_sessions=2)

    # Populate 3 contexts to force eviction of session 1
    server.add_event({"id": "a1", "type": "set_var", "timestamp": 1, "key": "k", "value": "v1"}, context_id="ctx_1")
    server.add_event({"id": "b1", "type": "set_var", "timestamp": 2, "key": "k", "value": "v2"}, context_id="ctx_2")
    server.add_event({"id": "c1", "type": "set_var", "timestamp": 3, "key": "k", "value": "v3"}, context_id="ctx_3")

    # Confirm cache is capped at max_sessions (2) and ctx_1 handle was evicted from memory map
    assert len(server.sessions) == 2
    assert "ctx_1" not in server.sessions
    assert "ctx_2" in server.sessions
    assert "ctx_3" in server.sessions

    # Re-access evicted context ctx_1: must reload state from SQLite database cleanly
    trace_res = server.get_trace(context_id="ctx_1")
    assert trace_res["status"] == "ok"
    assert trace_res["event_count"] == 1
    assert trace_res["events"][0]["id"] == "a1"

    # Confirm ctx_1 is back in the active in-memory session cache
    assert "ctx_1" in server.sessions

    # Append a new event to ctx_1 post-eviction: must append to existing reloaded state seamlessly
    add_res = server.add_event(
        {"id": "a2", "type": "set_var", "timestamp": 4, "key": "k", "value": "v1_updated", "parent_id": "a1"},
        context_id="ctx_1",
    )
    assert add_res["status"] == "ok"

    # Compact post-eviction: must process full trace (a1 and a2), pruning a1 as superseded by a2
    comp_res = server.compact(context_id="ctx_1")
    assert comp_res["status"] == "ok"
    assert "a1" in comp_res["pruned_ids"]
    assert "a2" not in comp_res["pruned_ids"]

    # Verify receipt recovery for a1 post-eviction
    rcpt_res = server.get_receipt(node_id="a1", context_id="ctx_1")
    assert rcpt_res["status"] == "ok"
    assert rcpt_res["receipt"]["value"] == "v1"
    assert rcpt_res["receipt"]["pruned"] is True

    # Verify total events in ctx_1 trace post-reload and append
    final_trace = server.get_trace(context_id="ctx_1")
    assert final_trace["status"] == "ok"
    assert final_trace["event_count"] == 2



def test_mcp_server_concurrency():
    """Verify thread safety of server under concurrent add_event and compact calls."""
    server = TraceGCMCPServer()
    ctx_id = "concurrent_context"

    # Add initial root node
    server.add_event({"id": "root", "type": "decision", "timestamp": 100, "content": "start"}, context_id=ctx_id)

    def worker(idx: int):
        ev_id = f"ev_{idx}"
        res = server.add_event(
            {
                "id": ev_id,
                "type": "decision",
                "timestamp": 100 + idx,
                "parent_id": "root",
                "content": f"step {idx}",
            },
            context_id=ctx_id,
        )
        assert res["status"] == "ok"
        if idx % 5 == 0:
            comp = server.compact(context_id=ctx_id)
            assert comp["status"] == "ok"

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(worker, i) for i in range(1, 20)]
        concurrent.futures.wait(futures)

    trace = server.get_trace(context_id=ctx_id)
    assert trace["status"] == "ok"
    assert trace["event_count"] == 20


def test_unknown_context_id_errors():
    """Verify compact, get_receipt, and get_trace return structured errors for non-existent contexts."""
    server = TraceGCMCPServer()
    unknown_id = "nonexistent_context_999"

    comp = server.compact(context_id=unknown_id)
    assert comp["status"] == "error"
    assert "Unknown context_id" in comp["error"]

    rcpt = server.get_receipt(node_id="some_node", context_id=unknown_id)
    assert rcpt["status"] == "error"
    assert "Unknown context_id" in rcpt["error"]

    trc = server.get_trace(context_id=unknown_id)
    assert trc["status"] == "error"
    assert "Unknown context_id" in trc["error"]


def test_invalid_event_schema_handling():
    """Verify add_event returns a structured error for invalid event schemas."""
    server = TraceGCMCPServer()

    # Missing required 'type' and 'id'
    res = server.add_event({"invalid": "event_dict"})
    assert res["status"] == "error"
    assert "error" in res

    # Unknown event type
    res2 = server.add_event({"id": "x", "type": "unknown_type", "timestamp": 123})
    assert res2["status"] == "error"
    assert "error" in res2


def test_get_receipt_unpruned_or_missing_node_id():
    """Verify get_receipt handles non-existent or unpruned node IDs with clean error returns."""
    server = TraceGCMCPServer()
    ctx_id = "receipt_test_ctx"

    # Add single surviving node (never pruned)
    server.add_event({"id": "survivor", "type": "decision", "timestamp": 1, "content": "alive"}, context_id=ctx_id)
    server.compact(context_id=ctx_id)

    # Query missing node ID
    rcpt1 = server.get_receipt(node_id="missing_node", context_id=ctx_id)
    assert rcpt1["status"] == "error"
    assert "node_id" in rcpt1

    # Query unpruned node ID
    rcpt2 = server.get_receipt(node_id="survivor", context_id=ctx_id)
    # get_receipt returns node dictionary; pruned flag will not be True or error reported
    assert rcpt2["status"] == "ok"
    assert rcpt2["receipt"].get("pruned") is not True


def test_list_events_alias():
    """Verify list_events is a direct DRY alias for get_trace."""
    server = TraceGCMCPServer()
    res = server.add_event({"id": "n1", "type": "decision", "timestamp": 1, "content": "hi"})
    ctx_id = res["context_id"]

    trc = server.get_trace(context_id=ctx_id)
    lst = server.list_events(context_id=ctx_id)
    assert trc == lst


def test_module_level_tool_wrappers():
    """Verify global tool wrapper helper functions."""
    res = add_event({"id": "m1", "type": "set_var", "timestamp": 1, "key": "a", "value": 1})
    ctx_id = res["context_id"]
    add_event({"id": "m2", "type": "set_var", "timestamp": 2, "key": "a", "value": 2}, context_id=ctx_id)

    comp = compact(context_id=ctx_id)
    assert comp["status"] == "ok"
    assert "m1" in comp["pruned_ids"]

    rcpt = get_receipt(node_id="m1", context_id=ctx_id)
    assert rcpt["status"] == "ok"
    assert rcpt["receipt"]["value"] == 1

    trc = get_trace(context_id=ctx_id)
    assert trc["status"] == "ok"
    assert trc["event_count"] == 2

    lst = list_events(context_id=ctx_id)
    assert lst == trc


def test_create_mcp_server_fastmcp():
    """Verify FastMCP app creation and registered tools."""
    app = create_mcp_server()
    assert app.name == "tracegc"
    tools = [t.name for t in app._tool_manager.list_tools()]
    assert "add_event_tool" in tools
    assert "compact_tool" in tools
    assert "get_receipt_tool" in tools
    assert "get_trace_tool" in tools
    assert "list_events_tool" in tools
