# tracegc_mcp package init
"""Model Context Protocol adapters for TraceGC."""

from .server import (
    TraceGCMCPServer,
    add_event,
    compact,
    create_mcp_server,
    get_receipt,
    get_trace,
    list_events,
    main,
)

__all__ = [
    "TraceGCMCPServer",
    "create_mcp_server",
    "add_event",
    "compact",
    "get_receipt",
    "get_trace",
    "list_events",
    "main",
]
