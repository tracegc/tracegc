"""Sandboxed repository tools and TraceGC event emission for the SWE-bench pilot."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from tracegc.receipts import get_receipt as tracegc_get_receipt

SandboxMode = Literal["docker", "host_sanitized"]

_SENSITIVE_ENV_FRAGMENTS = ("API_KEY", "SECRET", "TOKEN", "PASSWORD", "CREDENTIALS")


def _sanitized_env() -> Dict[str, str]:
    """Return a copy of os.environ with API keys, tokens, and secrets stripped."""
    return {
        k: v
        for k, v in os.environ.items()
        if not any(frag in k.upper() for frag in _SENSITIVE_ENV_FRAGMENTS)
    }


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
        "description": (
            "Read lines from a file in the repository. "
            "If start_line and end_line are omitted, reads from line 1 up to 200 lines. "
            "Output includes the total line count and whether end-of-file was reached."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative path to the file."},
                "start_line": {
                    "type": "integer",
                    "description": "1-based start line (optional, defaults to 1).",
                },
                "end_line": {
                    "type": "integer",
                    "description": "1-based inclusive end line (optional, defaults to start_line + 199).",
                },
            },
            "required": ["path"],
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


def _default_docker_user(repo_dir: Path, os_name: Optional[str] = None) -> str:
    """Resolve non-root UID:GID for Docker bind-mount ownership on POSIX."""
    if (os_name or os.name) == "posix":
        st = repo_dir.stat()
        if st.st_uid == 0:
            raise RuntimeError(
                "Docker workspace is root-owned. Use a non-root disposable workspace owner."
            )
        return f"{st.st_uid}:{st.st_gid}"
    return "65534:65534"


class RepoToolset:
    """Executes repository tools inside *repo_dir* and records structured TraceGC events."""

    def __init__(
        self,
        repo_dir: str | Path,
        command_timeout: int = 30,
        sandbox_mode: SandboxMode = "host_sanitized",
        docker_image: str = "tracegc-pilot-dev:latest",
        docker_user: Optional[str] = None,
    ) -> None:
        self.repo_dir = Path(repo_dir).resolve()
        if docker_user is None and sandbox_mode == "docker":
            docker_user = _default_docker_user(self.repo_dir)
        self.command_timeout = command_timeout
        self.sandbox_mode: SandboxMode = sandbox_mode
        self.docker_image = docker_image
        self.docker_user = docker_user
        self.events: List[Dict[str, Any]] = []
        self.active_graph: Any = None
        self._seq = 0
        self._last_event_id: Optional[str] = None
        self._container_id: Optional[str] = None
        self.base_sha = self._capture_base_sha()

    def start_sandbox(self) -> None:
        """Start a persistent per-task Docker container when sandbox_mode == 'docker'."""
        if self.sandbox_mode != "docker" or self._container_id is not None:
            return
        cmd = [
            "docker",
            "run",
            "-d",
            "--network",
            "none",
            "--memory",
            "2g",
            "--cpus",
            "2",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
        ]
        if self.docker_user:
            cmd.extend(["--user", self.docker_user])
        cmd.extend([
            "-v",
            f"{self.repo_dir}:/workspace",
            "-w",
            "/workspace",
            self.docker_image,
            "sleep",
            "infinity",
        ])
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Failed to start Docker sandbox container: {proc.stderr.strip()}")
        self._container_id = proc.stdout.strip()

    def close(self) -> None:
        """Remove persistent Docker container if one was started."""
        if self._container_id is not None:
            subprocess.run(
                ["docker", "rm", "-f", self._container_id],
                capture_output=True,
                text=True,
                timeout=15,
            )
            self._container_id = None

    def _capture_base_sha(self) -> Optional[str]:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(self.repo_dir),
            capture_output=True,
            text=True,
            timeout=10,
        )
        return proc.stdout.strip() if proc.returncode == 0 else None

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

    def record_decision(self, content: str) -> str:
        """Record an assistant decision/reasoning narrative event in the trace."""
        return self._append_event(
            {
                "id": self._next_id("dec"),
                "type": "decision",
                "timestamp": self._next_ts(),
                "content": content,
            }
        )

    def _resolve_safe_path(self, rel_path: str) -> Path:
        target = (self.repo_dir / rel_path).resolve()
        if self.repo_dir != target and self.repo_dir not in target.parents:
            raise ValueError(f"Path escapes repository root: {rel_path}")
        return target

    def execute(self, name: str, arguments: Dict[str, Any]) -> str:
        """Execute a named tool and record complete structured TraceGC events."""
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
                raw_start = arguments.get("start_line")
                raw_end = arguments.get("end_line")
                start_line = int(raw_start) if raw_start is not None else 1
                end_line = int(raw_end) if raw_end is not None else (start_line + 199)
                output = self._read_file(
                    arguments["path"],
                    start_line,
                    end_line,
                )
            elif name == "edit_file":
                output = self._edit_file(
                    arguments["path"],
                    arguments["old_text"],
                    arguments["new_text"],
                )
            elif name == "run_command":
                output = self._run_command(arguments["command"])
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
                "result": output,
            }
        )
        return output

    def _list_files(self, pattern: str) -> str:
        pat_path = Path(pattern)
        if (
            pat_path.is_absolute()
            or pattern.startswith(("/", "\\"))
            or (len(pattern) >= 2 and pattern[1] == ":")
            or ".." in pat_path.parts
        ):
            raise ValueError(f"Invalid glob pattern (must stay inside repo root): {pattern}")
        matches = []
        for p in self.repo_dir.glob(pattern):
            resolved = p.resolve()
            if self.repo_dir not in resolved.parents:
                continue
            if resolved.is_file() and ".git" not in resolved.parts:
                matches.append(str(resolved.relative_to(self.repo_dir)).replace("\\", "/"))
        matches = sorted(set(matches))
        if not matches:
            return "(no matching files)"
        return "\n".join(matches[:200])

    def _read_file(self, rel_path: str, start_line: int = 1, end_line: Optional[int] = None) -> str:
        if end_line is None:
            end_line = start_line + 199
        if start_line < 1 or end_line < 1:
            raise ValueError(f"Line numbers must be >= 1 (got start_line={start_line}, end_line={end_line})")
        if end_line < start_line:
            raise ValueError(f"end_line ({end_line}) must be >= start_line ({start_line})")
        path = self._resolve_safe_path(rel_path)
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {rel_path}")
        lines = path.read_text(encoding="utf-8").splitlines()
        total_lines = len(lines)
        if total_lines == 0:
            body = f"[File {rel_path} is empty (0 lines)]"
        elif start_line > total_lines:
            body = (
                f"[End of file: {rel_path} has {total_lines} lines (1-{total_lines}); "
                f"requested {start_line}-{end_line} is past EOF]"
            )
        else:
            start_idx = start_line - 1
            end_idx = min(total_lines, end_line)
            snippet = "\n".join(f"{i + 1}: {lines[i]}" for i in range(start_idx, end_idx))
            if end_idx >= total_lines:
                footer = f"\n[EOF: {rel_path} has {total_lines} total lines]"
            else:
                footer = f"\n[Showing lines {start_line}-{end_idx} of {total_lines} in {rel_path}]"
            body = snippet + footer
        self._append_event(
            {
                "id": self._next_id("fr"),
                "type": "file_read",
                "timestamp": self._next_ts(),
                "path": rel_path.replace("\\", "/"),
                "start_line": start_line,
                "end_line": end_line,
                "content": f"Read {rel_path}:{start_line}-{end_line}\n{body}",
            }
        )
        return body

    def _edit_file(self, rel_path: str, old_text: str, new_text: str) -> str:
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

    def _exec_in_sandbox(self, command: str) -> subprocess.CompletedProcess[str]:
        if self.sandbox_mode == "docker":
            self.start_sandbox()
            assert self._container_id is not None
            return subprocess.run(
                ["docker", "exec", self._container_id, "sh", "-c", command],
                capture_output=True,
                text=True,
                timeout=self.command_timeout,
            )
        return subprocess.run(
            command,
            cwd=str(self.repo_dir),
            shell=True,
            env=_sanitized_env(),
            capture_output=True,
            text=True,
            timeout=self.command_timeout,
        )

    def run_verification(self, command: str) -> bool:
        """Run a post-session verification command inside the exact same sandbox."""
        proc = self._exec_in_sandbox(command)
        return proc.returncode == 0

    def _run_command(self, command: str) -> str:
        proc = self._exec_in_sandbox(command)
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
                    "message": combined if combined else f"Command failed with exit {proc.returncode}",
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
        """Return full unified diff against base_sha, excluding bytecode and test caches."""
        excludes = [
            "--",
            ".",
            ":(exclude,glob)**/__pycache__/**",
            ":(exclude,glob)__pycache__/**",
            ":(exclude,glob)**/*.py[cod]",
            ":(exclude,glob)*.py[cod]",
            ":(exclude,glob)**/.pytest_cache/**",
            ":(exclude,glob).pytest_cache/**",
        ]
        if not self.base_sha:
            proc = subprocess.run(
                ["git", "diff", *excludes],
                cwd=str(self.repo_dir),
                capture_output=True,
                text=True,
                timeout=15,
            )
            return proc.stdout

        fd, tmp_index = tempfile.mkstemp(prefix="tracegc_idx_")
        os.close(fd)
        # Remove the empty 0-byte placeholder so git creates a valid index file
        os.unlink(tmp_index)
        env = dict(os.environ)
        env["GIT_INDEX_FILE"] = tmp_index
        try:
            subprocess.run(
                ["git", "add", "-A"],
                cwd=str(self.repo_dir),
                env=env,
                check=True,
                capture_output=True,
                text=True,
                timeout=15,
            )
            proc = subprocess.run(
                ["git", "diff", "--cached", "--binary", self.base_sha, *excludes],
                cwd=str(self.repo_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            return proc.stdout
        finally:
            if os.path.exists(tmp_index):
                os.unlink(tmp_index)
