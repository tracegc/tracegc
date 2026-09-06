# tracegc_mcp/server.py
"""Model Context Protocol (MCP) server integration for TraceGC context compaction."""

from __future__ import annotations

import argparse
import collections
import threading
import uuid
from typing import Any, Dict, Optional

from tracegc.api import TraceGC
from tracegc.events import validate_event


class TraceGCMCPServer:
    """Thread-safe MCP server backing TraceGC context compaction with LRU session eviction."""

    def __init__(
        self,
        store: Any = None,
        db_path: Optional[str] = None,
        max_sessions: int = 100,
    ) -> None:
        if store is not None:
            self.store = store
        elif db_path is not None:
            from tracegc_storage import SQLiteStore
            self.store = SQLiteStore(db_path)
        else:
            from tracegc_storage import MemoryStore
            self.store = MemoryStore()

        self.max_sessions = max_sessions
        self.sessions: collections.OrderedDict[str, TraceGC] = collections.OrderedDict()
        self._lock = threading.Lock()

    def _get_session(self, context_id: str, create_if_missing: bool = False) -> Optional[TraceGC]:
        """Lookup or create a TraceGC session instance under the server lock.

        LRU cache policy: Moves accessed sessions to the end of the OrderedDict.
        If cache exceeds max_sessions, evicts the oldest item.
        For persistent stores like SQLiteStore, evicting drops only the in-memory handle;
        subsequent requests for that context_id reload the persisted state from disk.
        """
        with self._lock:
            if context_id in self.sessions:
                self.sessions.move_to_end(context_id)
                return self.sessions[context_id]

            # Check if store already contains this context or if creation is explicitly allowed
            exists_in_store = self.store.exists(context_id)
            if not exists_in_store and not create_if_missing:
                return None

            session = TraceGC(store=self.store, context_id=context_id)
            self.sessions[context_id] = session

            # Evict LRU session if exceeding max_sessions
            if len(self.sessions) > self.max_sessions:
                self.sessions.popitem(last=False)

            return session

    def add_event(
        self,
        event: Dict[str, Any],
        context_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Appends a structured event to a TraceGC execution context.

        Args:
            event: Dict following TraceGC event schema (set_var, tool_call, tool_result, decision, abandon, etc.).
            context_id: The unique context handle. If omitted, a fresh UUID is generated.
            session_id: Alias for context_id (for backward compatibility).

        Returns:
            Dict containing status, context_id, and event_id or error information.
        """
        target_id = context_id or session_id or str(uuid.uuid4())
        try:
            session = self._get_session(target_id, create_if_missing=True)
            assert session is not None
            session.add_event(event)
            return {
                "status": "ok",
                "context_id": target_id,
                "event_id": event.get("id"),
            }
        except Exception as e:
            return {"status": "error", "error": str(e)}

    def compact(
        self,
        context_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Runs the deterministic compaction pipeline against a context trace.

        Args:
            context_id: The execution context handle to compact.
            session_id: Alias for context_id.

        Returns:
            Dict containing prompt, tokens_before, tokens_after, pruned_ids, receipts, compact_events,
            or a structured error if context_id is unknown or missing.
        """
        target_id = context_id or session_id
        if not target_id:
            return {"status": "error", "error": "context_id is required for compact"}

        session = self._get_session(target_id, create_if_missing=False)
        if session is None:
            return {
                "status": "error",
                "error": f"Unknown context_id: '{target_id}' — context does not exist",
            }

        try:
            res = session.compact()
            return {
                "status": "ok",
                "context_id": target_id,
                "prompt": res.get("prompt", ""),
                "tokens_before": res.get("tokens_before", 0),
                "tokens_after": res.get("tokens_after", 0),
                "pruned_ids": res.get("pruned_ids", []),
                "receipts": res.get("receipts", []),
                "compact_events": res.get("compact_events", []),
            }
        except Exception as e:
            return {"status": "error", "error": str(e)}

    def get_receipt(
        self,
        node_id: str,
        context_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Recovers the full original unpruned event payload for a pruned node ID.

        Args:
            node_id: The ID of the pruned node to recover.
            context_id: The execution context handle.
            session_id: Alias for context_id.

        Returns:
            Dict containing node_id, context_id, and the receipt payload, or error details.
        """
        target_id = context_id or session_id
        if not target_id:
            return {"status": "error", "error": "context_id is required for get_receipt"}

        session = self._get_session(target_id, create_if_missing=False)
        if session is None:
            return {
                "status": "error",
                "error": f"Unknown context_id: '{target_id}' — context does not exist",
            }

        try:
            receipt = session.get_receipt(node_id)
            return {
                "status": "ok",
                "context_id": target_id,
                "node_id": node_id,
                "receipt": receipt,
            }
        except (KeyError, ValueError) as e:
            return {
                "status": "error",
                "context_id": target_id,
                "node_id": node_id,
                "error": str(e),
            }

    def get_trace(
        self,
        context_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Inspects and retrieves all stored events for an execution context.

        Args:
            context_id: The execution context handle.
            session_id: Alias for context_id.

        Returns:
            Dict containing context_id, event_count, and events list, or error details.
        """
        target_id = context_id or session_id
        if not target_id:
            return {"status": "error", "error": "context_id is required for get_trace"}

        session = self._get_session(target_id, create_if_missing=False)
        if session is None:
            return {
                "status": "error",
                "error": f"Unknown context_id: '{target_id}' — context does not exist",
            }

        events = session.events
        return {
            "status": "ok",
            "context_id": target_id,
            "event_count": len(events),
            "events": events,
        }

    def list_events(
        self,
        context_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Alias for get_trace: inspects and retrieves all stored events for an execution context."""
        return self.get_trace(context_id=context_id, session_id=session_id)


# Default global server instance for backward-compatible module-level tool helper functions
_default_server = TraceGCMCPServer()


def add_event(
    event: Dict[str, Any],
    context_id: Optional[str] = None,
    session_id: Optional[str] = None,
) -> Dict[str, Any]:
    """MCP tool wrapper: appends an event to a TraceGC context."""
    return _default_server.add_event(event, context_id=context_id, session_id=session_id)


def compact(
    context_id: Optional[str] = None,
    session_id: Optional[str] = None,
) -> Dict[str, Any]:
    """MCP tool wrapper: compacts a TraceGC context."""
    return _default_server.compact(context_id=context_id, session_id=session_id)


def get_receipt(
    node_id: str,
    context_id: Optional[str] = None,
    session_id: Optional[str] = None,
) -> Dict[str, Any]:
    """MCP tool wrapper: retrieves a receipt for a pruned node in a TraceGC context."""
    return _default_server.get_receipt(node_id, context_id=context_id, session_id=session_id)


def get_trace(
    context_id: Optional[str] = None,
    session_id: Optional[str] = None,
) -> Dict[str, Any]:
    """MCP tool wrapper: retrieves all events for a TraceGC context."""
    return _default_server.get_trace(context_id=context_id, session_id=session_id)


def list_events(
    context_id: Optional[str] = None,
    session_id: Optional[str] = None,
) -> Dict[str, Any]:
    """MCP tool wrapper: alias for get_trace."""
    return _default_server.list_events(context_id=context_id, session_id=session_id)


def create_mcp_server(
    store: Any = None,
    db_path: Optional[str] = None,
    max_sessions: int = 100,
) -> Any:
    """Create and configure an MCP server exposing TraceGC compaction tools."""
    try:
        from mcp.server.mcpserver import MCPServer as FastMCP
    except (ImportError, ModuleNotFoundError):
        try:
            from mcp.server.fastmcp import FastMCP
        except (ImportError, ModuleNotFoundError):
            from mcp.server import FastMCP

    server_instance = TraceGCMCPServer(store=store, db_path=db_path, max_sessions=max_sessions)
    mcp_app = FastMCP("tracegc")


    @mcp_app.tool()
    def add_event_tool(
        event: Dict[str, Any],
        context_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Appends a structured trace event (set_var, tool_call, tool_result, decision, abandon, etc.)
        to an execution context.

        Args:
            event: Event dict with 'id', 'type', 'timestamp', and type-specific attributes.
            context_id: Optional execution context handle. Auto-generates a new UUID if omitted.
        """
        return server_instance.add_event(event, context_id=context_id)

    @mcp_app.tool()
    def compact_tool(
        context_id: str,
    ) -> Dict[str, Any]:
        """Runs dead-branch sweeping, override pruning, deduplication, and cycle collapse for a trace.

        Args:
            context_id: The target execution context handle to compact.
        """
        return server_instance.compact(context_id=context_id)

    @mcp_app.tool()
    def get_receipt_tool(
        node_id: str,
        context_id: str,
    ) -> Dict[str, Any]:
        """Recovers the original full unpruned event payload for a pruned node ID in a context.

        Args:
            node_id: Pruned node ID to recover.
            context_id: Execution context handle containing the pruned node.
        """
        return server_instance.get_receipt(node_id=node_id, context_id=context_id)

    @mcp_app.tool()
    def get_trace_tool(
        context_id: str,
    ) -> Dict[str, Any]:
        """Inspects all stored events for an execution context.

        Args:
            context_id: Execution context handle to inspect.
        """
        return server_instance.get_trace(context_id=context_id)

    @mcp_app.tool()
    def list_events_tool(
        context_id: str,
    ) -> Dict[str, Any]:
        """Alias for get_trace: inspects all stored events for an execution context.

        Args:
            context_id: Execution context handle to inspect.
        """
        return server_instance.list_events(context_id=context_id)

    return mcp_app


def main() -> None:
    """CLI entrypoint for running the TraceGC MCP server over stdio transport."""
    parser = argparse.ArgumentParser(description="TraceGC MCP Server")
    parser.add_argument(
        "--db-path",
        type=str,
        default=None,
        help="Optional path to SQLite database file for persistent context storage",
    )
    parser.add_argument(
        "--max-sessions",
        type=int,
        default=100,
        help="Maximum in-memory LRU session cache capacity (default: 100)",
    )
    args = parser.parse_args()

    mcp_app = create_mcp_server(db_path=args.db_path, max_sessions=args.max_sessions)
    mcp_app.run()


if __name__ == "__main__":
    main()
