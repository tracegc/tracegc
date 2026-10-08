import os
import sys
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from tracegc_langgraph.adapter import (
    compact_graph_history,
    create_graph_callback,
    TraceGCLangGraphCallback,
    TraceGCLangGraphWrapper,
    wrap_graph,
)


def test_wrap_graph_type_validation():
    """Verify wrap_graph validates inputs and auto-compiles uncompiled StateGraph instances."""
    pytest.importorskip("langgraph")
    from langgraph.graph import StateGraph, START, END

    builder = StateGraph(dict)
    builder.add_node("n1", lambda s: {"x": 1})
    builder.add_edge(START, "n1")
    builder.add_edge("n1", END)

    # 1. Uncompiled StateGraph auto-compiles and wraps cleanly
    wrapped1 = wrap_graph(builder)
    assert isinstance(wrapped1, TraceGCLangGraphWrapper)
    assert hasattr(wrapped1.graph, "invoke")

    # 2. Already-compiled CompiledStateGraph wraps cleanly
    compiled = builder.compile()
    wrapped2 = wrap_graph(compiled)
    assert isinstance(wrapped2, TraceGCLangGraphWrapper)

    # 3. Invalid input type raises TypeError
    with pytest.raises(TypeError, match="wrap_graph requires a LangGraph StateGraph or CompiledStateGraph"):
        wrap_graph("not_a_graph")


def test_real_langgraph_execution_end_to_end():
    """Verify wrap_graph with a real 3-node LangGraph StateGraph end-to-end:
    (a) Output correctness
    (b) TraceGC event generation & state diffing
    (c) Compaction token reduction & pruning
    (d) Receipt recovery for pruned node events
    """
    pytest.importorskip("langgraph")
    from typing import TypedDict
    from langgraph.graph import StateGraph, START, END

    class AgentState(TypedDict, total=False):
        input: str
        database: str
        counter: int

    builder = StateGraph(AgentState)

    def node_alpha(state):
        return {"database": "mysql", "counter": 1}

    def node_beta(state):
        # Supersedes database value to postgresql
        return {"database": "postgresql", "counter": 2}

    def node_gamma(state):
        return {"counter": 3}

    builder.add_node("node_alpha", node_alpha)
    builder.add_node("node_beta", node_beta)
    builder.add_node("node_gamma", node_gamma)

    builder.add_edge(START, "node_alpha")
    builder.add_edge("node_alpha", "node_beta")
    builder.add_edge("node_beta", "node_gamma")
    builder.add_edge("node_gamma", END)

    wrapped_graph = wrap_graph(builder)

    # (a) Verify wrapped graph produces correct final output end-to-end
    output = wrapped_graph.invoke({"input": "start_test"})
    assert output["database"] == "postgresql"
    assert output["counter"] == 3

    # (b) Verify events were captured in callback
    cb = wrapped_graph.callback
    assert len(cb.steps) > 0

    # (c) Compact graph context and verify token/event reduction
    comp_res = wrapped_graph.compact()
    pruned_ids = [r.node_id for r in comp_res.receipts]

    # Verify that the superseded 'mysql' database update from node_alpha was pruned
    mysql_events = [e for e in cb.steps if e.get("type") == "set_var" and e.get("value") == "mysql"]
    assert len(mysql_events) == 1
    mysql_event_id = mysql_events[0]["id"]
    assert mysql_event_id in pruned_ids

    # (d) Recover receipt for the pruned node event
    receipt = wrapped_graph.get_receipt(mysql_event_id)
    assert receipt["key"] == "database"
    assert receipt["value"] == "mysql"
    assert receipt["pruned"] is True


def test_state_diffing_no_duplicate_set_var():
    """Verify that state diffing emits set_var events ONLY for keys that actually changed value."""
    pytest.importorskip("langgraph")
    from langgraph.graph import StateGraph, START, END

    builder = StateGraph(dict)

    # Node 1 sets env=prod and status=active
    builder.add_node("n1", lambda s: {"env": "prod", "status": "active"})
    # Node 2 modifies ONLY status to completed (env is unchanged)
    builder.add_node("n2", lambda s: {"status": "completed"})

    builder.add_edge(START, "n1")
    builder.add_edge("n1", "n2")
    builder.add_edge("n2", END)

    wrapped = wrap_graph(builder)
    wrapped.invoke({})

    set_var_events = [e for e in wrapped.callback.steps if e.get("type") == "set_var"]

    # n1 emits set_var for 'env' and 'status'
    # n2 emits set_var for 'status' ONLY (env is not in n2 outputs or is unchanged)
    keys_emitted = [e["key"] for e in set_var_events]
    assert keys_emitted.count("env") == 1
    assert keys_emitted.count("status") == 2


def test_compact_graph_history_basic():
    """Test compact_graph_history helper with message and state dicts."""
    history = [
        {"id": "e1", "type": "set_var", "timestamp": 100, "key": "model", "value": "gpt3"},
        {"id": "e2", "type": "set_var", "timestamp": 200, "key": "model", "value": "gpt4"},
    ]
    res = compact_graph_history(history)
    pruned_ids = [r.node_id for r in res.receipts]
    assert "e1" in pruned_ids
    assert "e2" not in pruned_ids


def test_create_graph_callback_wrapper():
    """Test create_graph_callback factory and user callback invocation."""
    invoked = []

    def custom_fn(event):
        invoked.append(event)

    cb = create_graph_callback(callback_fn=custom_fn)
    cb.on_chain_start(None, {"x": 1}, run_id="r1", metadata={"langgraph_node": "n1"})
    cb.on_chain_end({"x": 2}, run_id="r1")

    assert len(cb.steps) > 0
    assert len(invoked) > 0


def test_state_key_overwrite_prunes_earlier_set_var():
    """Verify that when a later node overwrites a state key set by an earlier node
    (e.g., node_alpha sets counter=1, node_beta sets counter=2), the override engine
    prunes the earlier set_var as superseded, retains the later one, and get_receipt()
    recovers the original earlier value.
    """
    pytest.importorskip("langgraph")
    from typing import TypedDict
    from langgraph.graph import StateGraph, START, END

    class CounterState(TypedDict, total=False):
        counter: int

    builder = StateGraph(CounterState)

    def node_alpha(state):
        return {"counter": 1}

    def node_beta(state):
        return {"counter": 2}

    builder.add_node("node_alpha", node_alpha)
    builder.add_node("node_beta", node_beta)
    builder.add_edge(START, "node_alpha")
    builder.add_edge("node_alpha", "node_beta")
    builder.add_edge("node_beta", END)

    wrapped = wrap_graph(builder)
    result = wrapped.invoke({"counter": 0})
    assert result["counter"] == 2

    # Find the two set_var events for "counter" emitted by node_alpha and node_beta
    counter_events = [
        e for e in wrapped.callback.steps
        if e.get("type") == "set_var" and e.get("key") == "counter"
    ]
    assert len(counter_events) == 2
    alpha_event = [e for e in counter_events if e.get("value") == 1][0]
    beta_event = [e for e in counter_events if e.get("value") == 2][0]

    # Compact graph history
    comp_res = wrapped.compact()
    pruned_ids = [r.node_id for r in comp_res.receipts]
    receipt_map = {r.node_id: r for r in comp_res.receipts}

    # 1. Earlier event (counter=1) must be pruned as superseded
    assert alpha_event["id"] in pruned_ids
    assert "superseded by" in receipt_map[alpha_event["id"]].reason

    # 2. Later event (counter=2) must survive (not pruned)
    assert beta_event["id"] not in pruned_ids

    # 3. get_receipt() recovers original value and payload with pruned=True
    recovered = wrapped.get_receipt(alpha_event["id"])
    assert recovered["key"] == "counter"
    assert recovered["value"] == 1
    assert recovered["pruned"] is True


def test_tool_call_delay_matching():
    """tool_result.call_id must equal the tool_call id even with a delay between start and end."""
    import time
    cb = TraceGCLangGraphCallback()
    cb.on_tool_start({"name": "search"}, "test query", run_id="tool_run_1")
    time.sleep(0.01)  # 10ms delay ensures timestamps differ
    cb.on_tool_end("search result", run_id="tool_run_1")

    tool_call = next(e for e in cb.steps if e["type"] == "tool_call")
    tool_result = next(e for e in cb.steps if e["type"] == "tool_result")

    assert tool_result["call_id"] == tool_call["id"]


def test_on_chain_error_prunes_node_events():
    """An errored node's emitted events must actually be pruned by compact() via abandon ref_to."""
    cb = TraceGCLangGraphCallback()
    # Node starts
    cb.on_chain_start(None, {"input": "start"}, run_id="node_run_1", metadata={"langgraph_node": "failing_node"})
    # Emits a tool call inside node
    cb.on_tool_start({"name": "fetch"}, "data", run_id="tool_run_1")
    cb.on_tool_end("partial", run_id="tool_run_1")
    # Node raises error
    cb.on_chain_error(RuntimeError("node failure"), run_id="node_run_1")

    comp_res = cb.compact()
    pruned_ids = [r.node_id for r in comp_res.receipts]

    tool_call = next(e for e in cb.steps if e["type"] == "tool_call")
    tool_result = next(e for e in cb.steps if e["type"] == "tool_result")
    abandon_event = next(e for e in cb.steps if e["type"] == "abandon")

    # The abandon event must reference real event ids, not the string node name
    assert "failing_node" not in abandon_event["ref_to"]
    assert tool_call["id"] in abandon_event["ref_to"] or tool_result["id"] in abandon_event["ref_to"]
    # Compacting must actually prune the tool events
    assert tool_call["id"] in pruned_ids
    assert tool_result["id"] in pruned_ids


