"""Sandboxed repository tools and TraceGC event emission for the SWE-bench pilot."""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from tracegc.receipts import get_receipt as tracegc_get_receipt


BASE_TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "name": "list_files",
        "description": "List files in the repository matching a glob pattern.",
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Glob pattern relative to repo root, e.g. '**/*.py'",
                }
            },
            "required": ["pattern"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "read_file",
        "description": "Read a range of lines from a file in the repository.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative path to the file."},
                "start_line": {"type": "integer", "description": "1-based start line."},
                "end_line": {"type": "integer", "description": "1-based inclusive end line."},
            },
            "required": ["path", "start_line", "end_line"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "edit_file",
        "description": "Replace an exact substring in a repository file.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative path to the file."},
                "old_text": {"type": "string", "description": "Exact existing text to replace."},
                "new_text": {"type": "string", "description": "Replacement text."},
            },
            "required": ["path", "old_text", "new_text"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "run_command",
        "description": "Run a shell/test command inside the repository root.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Command to execute."},
            },
            "required": ["command"],
            "additionalProperties": False,
        },
    },
]

RECEIPT_TOOL_SCHEMA: Dict[str, Any] = {
    "type": "function",
    "name": "get_receipt",
    "description": "Recover the full original payload for a pruned TraceGC [RECEIPT <node_id>] stub.",
    "parameters": {
        "type": "object",
        "properties": {
            "node_id": {"type": "string", "description": "The event/node ID from the receipt stub."},
        },
        "required": ["node_id"],
        "additionalProperties": False,
    },
}


def get_tool_schemas(include_receipt_tool: bool = False) -> List[Dict[str, Any]]:
    """Return tool schemas; only tracegc_with_receipts ablation gets get_receipt."""
    schemas = list(BASE_TOOL_SCHEMAS)
    if include_receipt_tool:
        schemas.append(RECEIPT_TOOL_SCHEMA)
    return schemas


class RepoToolset:
    """Executes repository tools inside *repo_dir* and records structured TraceGC events."""

    def __init__(self, repo_dir: str | Path, command_timeout: int = 30) -> None:
        self.repo_dir = Path(repo_dir).resolve()
        self.command_timeout = command_timeout
        self.events: List[Dict[str, Any]] = []
        self.active_graph: Any = None
        self._seq = 0
        self._last_event_id: Optional[str] = None

    def _next_id(self, prefix: str) -> str:
        self._seq += 1
        return f"{prefix}_{self._seq:04d}"

    def _next_ts(self) -> int:
        return int(time.time() * 1000) + self._seq

    def _append_event(self, ev: Dict[str, Any]) -> str:
        if "parent_id" not in ev:
            ev["parent_id"] = self._last_event_id
        self.events.append(ev)
        self._last_event_id = ev["id"]
        return ev["id"]

    def record_initial_requirement(self, prompt: str) -> str:
        return self._append_event(
            {
                "id": self._next_id("req"),
                "type": "requirement",
                "timestamp": self._next_ts(),
                "parent_id": None,
                "content": prompt,
            }
        )

    def _resolve_safe_path(self, rel_path: str) -> Path:
        target = (self.repo_dir / rel_path).resolve()
        if self.repo_dir != target and self.repo_dir not in target.parents:
            raise ValueError(f"Path escapes repository root: {rel_path}")
        return target

    def execute(self, name: str, arguments: Dict[str, Any]) -> str:
        """Execute a named tool and record structured TraceGC events."""
        call_id = self._append_event(
            {
                "id": self._next_id("tc"),
                "type": "tool_call",
                "timestamp": self._next_ts(),
                "tool_name": name,
                "arguments": dict(arguments),
            }
        )

        try:
            if name == "list_files":
                output = self._list_files(arguments["pattern"])
            elif name == "read_file":
                output = self._read_file(
                    arguments["path"],
                    int(arguments["start_line"]),
                    int(arguments["end_line"]),
                    call_id=call_id,
                )
            elif name == "edit_file":
                output = self._edit_file(
                    arguments["path"],
                    arguments["old_text"],
                    arguments["new_text"],
                    call_id=call_id,
                )
            elif name == "run_command":
                output = self._run_command(arguments["command"], call_id=call_id)
            elif name == "get_receipt":
                output = self._get_receipt(arguments["node_id"])
            else:
                output = f"Unknown tool: {name}"
        except Exception as exc:
            output = f"ERROR: {exc}"
            self._append_event(
                {
                    "id": self._next_id("err"),
                    "type": "error",
                    "timestamp": self._next_ts(),
                    "message": str(exc),
                    "related_to": call_id,
                }
            )

        self._append_event(
            {
                "id": self._next_id("tr"),
                "type": "tool_result",
                "timestamp": self._next_ts(),
                "call_id": call_id,
                "result": output[:2000],
            }
        )
        return output

    def _list_files(self, pattern: str) -> str:
        matches = sorted(
            str(p.relative_to(self.repo_dir)).replace("\\", "/")
            for p in self.repo_dir.glob(pattern)
            if p.is_file() and ".git" not in p.parts
        )
        if not matches:
            return "(no matching files)"
        return "\n".join(matches[:200])

    def _read_file(self, rel_path: str, start_line: int, end_line: int, call_id: str) -> str:
        path = self._resolve_safe_path(rel_path)
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {rel_path}")
        lines = path.read_text(encoding="utf-8").splitlines()
        start_idx = max(0, start_line - 1)
        end_idx = min(len(lines), end_line)
        snippet = "\n".join(f"{i + 1}: {lines[i]}" for i in range(start_idx, end_idx))
        self._append_event(
            {
                "id": self._next_id("fr"),
                "type": "file_read",
                "timestamp": self._next_ts(),
                "path": rel_path.replace("\\", "/"),
                "content": f"Read {rel_path}:{start_line}-{end_line}",
            }
        )
        return snippet or "(empty range)"

    def _edit_file(self, rel_path: str, old_text: str, new_text: str, call_id: str) -> str:
        path = self._resolve_safe_path(rel_path)
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {rel_path}")
        original = path.read_text(encoding="utf-8")
        if old_text not in original:
            raise ValueError(f"old_text not found in {rel_path}")
        updated = original.replace(old_text, new_text, 1)
        path.write_text(updated, encoding="utf-8")
        diff_hash = hashlib.sha256(f"{rel_path}:{old_text}->{new_text}".encode()).hexdigest()[:12]
        self._append_event(
            {
                "id": self._next_id("fe"),
                "type": "file_edit",
                "timestamp": self._next_ts(),
                "path": rel_path.replace("\\", "/"),
                "diff_hash": diff_hash,
                "content": f"Edited {rel_path} ({diff_hash})",
            }
        )
        return f"Successfully updated {rel_path} (diff_hash={diff_hash})"

    def _run_command(self, command: str, call_id: str) -> str:
        proc = subprocess.run(
            command,
            cwd=str(self.repo_dir),
            shell=True,
            capture_output=True,
            text=True,
            timeout=self.command_timeout,
        )
        combined = (proc.stdout + "\n" + proc.stderr).strip()
        cmd_id = self._append_event(
            {
                "id": self._next_id("cmd"),
                "type": "command_run",
                "timestamp": self._next_ts(),
                "command": command,
                "exit_code": proc.returncode,
                "content": f"$ {command} -> exit {proc.returncode}",
            }
        )
        if proc.returncode != 0:
            self._append_event(
                {
                    "id": self._next_id("err"),
                    "type": "error",
                    "timestamp": self._next_ts(),
                    "message": combined[-500:] if combined else f"Command failed with exit {proc.returncode}",
                    "related_to": cmd_id,
                }
            )
        return f"exit_code={proc.returncode}\n{combined}" if combined else f"exit_code={proc.returncode}"

    def _get_receipt(self, node_id: str) -> str:
        if self.active_graph is None:
            return f"No active compacted graph available for receipt {node_id}"
        try:
            rec = tracegc_get_receipt(self.active_graph, node_id)
            return json.dumps(rec, default=str)
        except KeyError:
            return f"Receipt not found: {node_id}"

    def extract_git_diff(self) -> str:
        """Return the unified git diff of uncommitted changes in repo_dir."""
        proc = subprocess.run(
            ["git", "diff"],
            cwd=str(self.repo_dir),
            capture_output=True,
            text=True,
            timeout=15,
        )
        return proc.stdout
