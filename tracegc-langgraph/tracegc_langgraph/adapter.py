# tracegc_langgraph/adapter.py
"""TraceGC adapter for LangGraph graphs, nodes, and callbacks.

Provides helper functions and callback handlers to compact LangGraph execution
history, node state updates, and tool calls using TraceGC graph-based compaction.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from tracegc.api import compact, CompactionResult, _get_receipt

# Lazy import base callback handler if available, otherwise fallback to object
try:
    from langchain_core.callbacks.base import BaseCallbackHandler
except (ImportError, ModuleNotFoundError):
    class BaseCallbackHandler:  # type: ignore
        """Fallback base class when langchain_core is not installed."""
        pass


def _normalize_langgraph_step(step: Any) -> dict:
    """Convert a LangGraph node output, state dict, or error into a standard TraceGC message/event dict."""
    if isinstance(step, dict):
        if "type" in step and "id" in step:
            return dict(step)
        return {"role": "assistant", "content": str(step)}

    if isinstance(step, str):
        return {"role": "user", "content": step}

    if hasattr(step, "content"):
        return {"role": "assistant", "content": str(step.content)}

    return {"role": "user", "content": str(step)}


def compact_graph_history(
    history: List[Any],
    **kwargs: Any,
) -> CompactionResult:
    """Compact a history of LangGraph node state outputs or event objects.

    Parameters
    ----------
    history:
        List of LangGraph node output dicts, events, or strings.
    **kwargs:
        Options passed directly to ``tracegc.api.compact()``.

    Returns
    -------
    CompactionResult
        The result containing compacted messages, graph, and pruned receipts.
    """
    normalized = [_normalize_langgraph_step(item) for item in history]
    return compact(normalized, **kwargs)


class TraceGCLangGraphCallback(BaseCallbackHandler):
    """LangGraph callback handler that tracks node executions, state diffs, and tool calls.

    Can be passed in ``config={"callbacks": [callback]}`` to LangGraph ``.invoke()`` or ``.stream()``.
    """

    def __init__(
        self,
        on_step_callback: Optional[Callable[[Any], None]] = None,
        **compact_kwargs: Any,
    ) -> None:
        super().__init__()
        self.steps: List[Dict[str, Any]] = []
        self.active_runs: Dict[str, Dict[str, Any]] = {}
        self.tool_call_ids: Dict[str, str] = {}
        self.prev_state: Dict[str, Any] = {}
        self.on_step_callback = on_step_callback
        self.compact_kwargs = compact_kwargs
        self._seq = 0

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def on_chain_start(
        self, serialized: Optional[Dict[str, Any]], inputs: Dict[str, Any], **kwargs: Any
    ) -> None:
        """Invoked by LangGraph when a chain or node starts execution."""
        run_id = str(kwargs.get("run_id", ""))
        metadata = kwargs.get("metadata", {})
        node_name = metadata.get("langgraph_node")

        if node_name and run_id:
            ts = int(time.time() * 1000) + self._next_seq()
            self.active_runs[run_id] = {
                "node": node_name,
                "inputs": inputs,
                "timestamp": ts,
                "emitted_event_ids": [],
            }

    def on_chain_end(self, outputs: Dict[str, Any], **kwargs: Any) -> None:
        """Invoked by LangGraph when a chain or node completes execution."""
        run_id = str(kwargs.get("run_id", ""))
        if run_id in self.active_runs:
            node_info = self.active_runs.pop(run_id)
            node_name = node_info["node"]
            ts = int(time.time() * 1000) + self._next_seq()

            # State diffing: emit set_var events ONLY for keys that changed value
            if isinstance(outputs, dict):
                for k, v in outputs.items():
                    if k not in self.prev_state or self.prev_state[k] != v:
                        set_var_event = {
                            "id": f"set_{node_name}_{k}_{ts}",
                            "type": "set_var",
                            "timestamp": ts,
                            "key": str(k),
                            "value": v,
                            "node_name": node_name,
                        }
                        self.steps.append(set_var_event)
                        self.prev_state[k] = v
                        if self.on_step_callback:
                            self.on_step_callback(set_var_event)

            # Record node completion decision event
            decision_event = {
                "id": f"node_{node_name}_{ts}",
                "type": "decision",
                "timestamp": ts,
                "content": f"Node '{node_name}' executed with output: {outputs}",
            }
            self.steps.append(decision_event)
            if self.on_step_callback:
                self.on_step_callback(decision_event)

    def on_chain_error(self, error: BaseException, **kwargs: Any) -> None:
        """Invoked by LangGraph when a node execution raises an error."""
        run_id = str(kwargs.get("run_id", ""))
        if run_id in self.active_runs:
            node_info = self.active_runs.pop(run_id)
            node_name = node_info["node"]
            ts = int(time.time() * 1000) + self._next_seq()
            emitted_ids = list(node_info.get("emitted_event_ids", []))

            # Only emit abandon if there are real events from this run to prune
            if emitted_ids:
                abandon_event = {
                    "id": f"abandon_{node_name}_{ts}",
                    "type": "abandon",
                    "timestamp": ts,
                    "ref_to": emitted_ids,
                    "error": str(error),
                }
                self.steps.append(abandon_event)
                if self.on_step_callback:
                    self.on_step_callback(abandon_event)

    def on_tool_start(
        self, serialized: Dict[str, Any], input_str: str, **kwargs: Any
    ) -> None:
        """Invoked when a tool starts inside a node."""
        run_id = str(kwargs.get("run_id", ""))
        tool_name = serialized.get("name", kwargs.get("name", "unknown_tool"))
        ts = int(time.time() * 1000) + self._next_seq()
        event_id = f"tool_call_{run_id}_{ts}"

        if run_id:
            self.tool_call_ids[run_id] = event_id

        # Associate with the active node run if one exists
        parent_run_id = str(kwargs.get("parent_run_id", ""))
        if parent_run_id in self.active_runs:
            self.active_runs[parent_run_id]["emitted_event_ids"].append(event_id)
        elif self.active_runs:
            # Fallback to the latest active run if parent_run_id is not passed
            latest_run = list(self.active_runs.values())[-1]
            latest_run["emitted_event_ids"].append(event_id)

        event = {
            "id": event_id,
            "type": "tool_call",
            "timestamp": ts,
            "tool_name": tool_name,
            "arguments": {"input": input_str},
        }
        self.steps.append(event)
        if self.on_step_callback:
            self.on_step_callback(event)

    def on_tool_end(self, output: str, **kwargs: Any) -> None:
        """Invoked when a tool completes inside a node."""
        run_id = str(kwargs.get("run_id", ""))
        ts = int(time.time() * 1000) + self._next_seq()
        call_id = self.tool_call_ids.pop(run_id, f"tool_call_{run_id}_{ts-1}")
        event_id = f"tool_result_{run_id}_{ts}"

        # Associate with the active node run if one exists
        parent_run_id = str(kwargs.get("parent_run_id", ""))
        if parent_run_id in self.active_runs:
            self.active_runs[parent_run_id]["emitted_event_ids"].append(event_id)
        elif self.active_runs:
            latest_run = list(self.active_runs.values())[-1]
            latest_run["emitted_event_ids"].append(event_id)

        event = {
            "id": event_id,
            "type": "tool_result",
            "timestamp": ts,
            "call_id": call_id,
            "result": output,
        }
        self.steps.append(event)
        if self.on_step_callback:
            self.on_step_callback(event)

    def compact(self) -> CompactionResult:
        """Compact accumulated step events and return CompactionResult."""
        return compact(self.steps, **self.compact_kwargs)

    def get_receipt(self, node_id: str) -> dict:
        """Recover full original event payload for a pruned node ID."""
        comp_res = self.compact()
        return _get_receipt(comp_res._graph, node_id)

    def clear(self) -> None:
        """Clear recorded step events and state memory."""
        self.steps.clear()
        self.active_runs.clear()
        self.tool_call_ids.clear()
        self.prev_state.clear()


def create_graph_callback(
    callback_fn: Optional[Callable[[Any], None]] = None,
    **compact_kwargs: Any,
) -> TraceGCLangGraphCallback:
    """Factory function creating a TraceGCLangGraphCallback instance for LangGraph."""
    return TraceGCLangGraphCallback(on_step_callback=callback_fn, **compact_kwargs)


class TraceGCLangGraphWrapper:
    """Wrapper around a LangGraph StateGraph or CompiledStateGraph that injects TraceGC callbacks."""

    def __init__(self, graph: Any, **compact_kwargs: Any) -> None:
        # Accept uncompiled StateGraph (has .compile but not .invoke)
        if hasattr(graph, "compile") and not hasattr(graph, "invoke"):
            self.graph = graph.compile()
        elif hasattr(graph, "invoke"):
            self.graph = graph
        else:
            raise TypeError("wrap_graph requires a LangGraph StateGraph or CompiledStateGraph")

        self.callback = TraceGCLangGraphCallback(**compact_kwargs)

    def invoke(self, input: Any, config: Optional[Dict[str, Any]] = None, **kwargs: Any) -> Any:
        """Execute the graph with automatically injected TraceGC callback."""
        cfg = dict(config or {})
        callbacks = list(cfg.get("callbacks", []))
        if self.callback not in callbacks:
            callbacks.append(self.callback)
        cfg["callbacks"] = callbacks
        return self.graph.invoke(input, config=cfg, **kwargs)

    def stream(self, input: Any, config: Optional[Dict[str, Any]] = None, **kwargs: Any) -> Any:
        """Stream graph execution with automatically injected TraceGC callback."""
        cfg = dict(config or {})
        callbacks = list(cfg.get("callbacks", []))
        if self.callback not in callbacks:
            callbacks.append(self.callback)
        cfg["callbacks"] = callbacks
        return self.graph.stream(input, config=cfg, **kwargs)

    def compact(self) -> CompactionResult:
        """Compact accumulated graph execution context."""
        return self.callback.compact()

    def get_receipt(self, node_id: str) -> dict:
        """Recover pruned node event receipt."""
        return self.callback.get_receipt(node_id)


def wrap_graph(graph: Any, **compact_kwargs: Any) -> TraceGCLangGraphWrapper:
    """One-line entry point to wrap a LangGraph StateGraph or CompiledStateGraph for TraceGC context compaction."""
    return TraceGCLangGraphWrapper(graph, **compact_kwargs)
