# tracegc/topo_sampler.py
"""Topological sampler – collapses strongly connected components (cycles).

Identifies cycles (strongly connected components) via an iterative Tarjan's algorithm and
collects them into a single deterministic cluster receipt node. The iterative implementation
avoids Python recursion limits on large graphs.
"""

from __future__ import annotations

import hashlib
from typing import List, Dict, Set

from .graph import StateGraph
from .retention_policy import is_protected


def _deterministic_cluster_id(member_ids: List[str]) -> str:
    """Return a deterministic cluster ID from sorted member IDs using SHA-256."""
    sorted_ids = sorted(member_ids)
    joined = ",".join(sorted_ids).encode()
    digest = hashlib.sha256(joined).hexdigest()
    return f"cluster_{digest[:12]}"


def collapse_cycles(graph: StateGraph) -> List[str]:
    """Detect cycles via iterative Tarjan's SCC, collapse each into a cluster receipt, and mark members pruned.

    Uses an explicit DFS stack instead of Python recursion so arbitrarily large graphs
    (including linear chains of 100K+ nodes) are handled without stack overflow.
    Output is identical to the former recursive implementation: same SCC groupings,
    same cluster ID derivation via SHA-256 of sorted member IDs.
    """
    seq_children: Dict[str, List[str]] = {
        nid: [dst for dst, typ in graph._forward.get(nid, ()) if typ == "sequence"]
        for nid in graph.nodes
    }

    idx: int = 0
    indices: Dict[str, int] = {}
    lowlink: Dict[str, int] = {}
    tarjan_stack: List[str] = []   # Tarjan's path stack
    on_stack: Set[str] = set()
    sccs: List[Set[str]] = []

    for start in list(graph.nodes):
        if start in indices:
            continue

        # Initialise the start node before entering the DFS loop
        indices[start] = idx
        lowlink[start] = idx
        idx += 1
        tarjan_stack.append(start)
        on_stack.add(start)

        # Each DFS frame: (node_id, children_iterator)
        # Using iter() + next() preserves iterator state across loop iterations.
        dfs_stack: List[list] = [[start, seq_children.get(start, ()), 0]]

        while dfs_stack:
            frame = dfs_stack[-1]
            v, children, pos = frame[0], frame[1], frame[2]
            if pos < len(children):
                w = children[pos]
                frame[2] = pos + 1
                if w not in indices:
                    indices[w] = idx
                    lowlink[w] = idx
                    idx += 1
                    tarjan_stack.append(w)
                    on_stack.add(w)
                    dfs_stack.append([w, seq_children.get(w, ()), 0])
                elif w in on_stack:
                    if indices[w] < lowlink[v]:
                        lowlink[v] = indices[w]
            else:
                dfs_stack.pop()
                if dfs_stack:
                    parent = dfs_stack[-1][0]
                    if lowlink[v] < lowlink[parent]:
                        lowlink[parent] = lowlink[v]
                if lowlink[v] == indices[v]:
                    component: Set[str] = set()
                    while True:
                        w = tarjan_stack.pop()
                        on_stack.remove(w)
                        component.add(w)
                        if w == v:
                            break
                    if len(component) > 1 or (
                        len(component) == 1
                        and v in seq_children.get(v, ())
                    ):
                        sccs.append(component)

    if not sccs:
        return []

    receipt_ids: List[str] = []
    collapsed_node_to_scc: Dict[str, int] = {}
    for scc_idx, component in enumerate(sccs):
        # Check if any member of the cycle is protected
        protected_in_cycle = [
            mid for mid in component
            if is_protected(graph.nodes.get(mid, {}))
        ]
        if protected_in_cycle:
            # Cycles with protected nodes must not be collapsed away (preserves invariant 20)
            for mid in protected_in_cycle:
                graph.protected.add(mid)
                ev = graph.nodes.get(mid, {})
                if ev.get("importance") == "critical":
                    graph.protected_reasons[mid] = "importance=critical"
                elif ev.get("retain_until") in {"task_end", "session_end"}:
                    graph.protected_reasons[mid] = f"retain_until={ev['retain_until']}"
                else:
                    graph.protected_reasons[mid] = "protected from cycle collapse"
            continue

        member_ids = sorted(component)
        receipt_id = _deterministic_cluster_id(member_ids)
        receipt_node = {
            "id": receipt_id,
            "type": "receipt",
            "timestamp": min(graph.nodes[mid]["timestamp"] for mid in member_ids),
            "cluster_members": member_ids,
        }
        graph.add_node(receipt_node)
        receipt_ids.append(receipt_id)
        # Connect receipt to the earliest member (by timestamp) to preserve order
        earliest = min(member_ids, key=lambda mid: graph.nodes[mid]["timestamp"])
        graph.add_edge(receipt_id, earliest, "sequence")
        # Mark all original members as pruned
        for nid in component:
            collapsed_node_to_scc[nid] = scc_idx
            graph.prune_reasons[nid] = "collapsed into cycle cluster"
            graph.mark_pruned(nid)

    # Remove intra-SCC edges and rebuild lookup caches once in O(N + E)
    if collapsed_node_to_scc:
        graph.edges = [
            (src, dst, typ)
            for (src, dst, typ) in graph.edges
            if not (
                src in collapsed_node_to_scc
                and dst in collapsed_node_to_scc
                and collapsed_node_to_scc[src] == collapsed_node_to_scc[dst]
            )
        ]
        graph._rev.clear()
        graph._forward.clear()
        for src, dst, typ in graph.edges:
            graph._rev[dst].append((src, typ))
            graph._forward[src].append((dst, typ))
    return receipt_ids
