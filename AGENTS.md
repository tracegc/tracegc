# TraceGC Agent Developer Guide

This document outlines the developer contracts, build commands, test instructions, and event schema definitions for **TraceGC**.

## Runtime Dependency Contract

* **Zero Required Runtime Dependencies**: The core TraceGC library (`tracegc/`) is fully self-contained and does not require any external runtime libraries (e.g., no packages like `numpy`, `networkx`, `requests`, or LLM client libraries are needed to run compaction).
* **Optional / Test Dependencies**: Testing tools and benchmark runners (such as `pytest`, `hypothesis`, and `google-genai`) are defined under the optional `test` dependency group in `pyproject.toml`.

---

## Build & Test Commands

To install and verify the library locally:

### Installation
For local development, install in editable mode:
```bash
pip install -e .
```

To install test dependencies:
```bash
pip install -e ".[test]"
```

### Running Tests
Run the complete deterministic verification suite (including property-based tests, schema fuzzing, and semantic probes):
```bash
pytest
```

---

## Event Schema Contract

TraceGC expects events to follow a strict validation schema defined in [tracegc/events.py](tracegc/events.py). Every event is a dictionary containing the following core fields:
* `id` (string, required): A unique, non-empty identifier for the event.
* `type` (string, required): One of the 18 structured types recognized by TraceGC.
* `timestamp` (integer, required): Non-negative integer (Unix timestamp in milliseconds or sequential counter; floats and booleans are rejected).
* `parent_id` (string or None, optional): Points to the immediate predecessor event to reconstruct the execution trace path.

### Event Types (18 Total)

#### Core Agent Tracing Types
1. **`set_var`** (State Assignment): State variable update. Superseded variables of the same key are pruned.
   * `key` (string, required), `value` (JSON-serializable, required)
2. **`tool_call`** (Tool Execution Intent): Tool or function invocation.
   * `tool_name` (string, required), `arguments` (JSON-serializable, required)
3. **`tool_result`** (Tool Return Value): Output of a previously executed tool.
   * `call_id` (string, required), `result` (JSON-serializable, required)
4. **`abandon`** (Branch Rollback): Instructs the dead-branch sweeper to prune a failed or aborted branch.
   * `ref_to` (list of strings, required)
5. **`decision`** (Agent Log / Reasoning): Internal reasoning or state transition.
   * `content` (string or None, required)

#### Coding & Developer Agent Types
6. **`file_read`**: File read operation.
   * `path` (non-empty string, required)
7. **`file_edit`**: File edit / patch modification.
   * `path` (non-empty string, required), `diff_hash` (non-empty string, required)
8. **`command_run`**: Shell command execution.
   * `command` (non-empty string, required), `exit_code` (integer, required)
9. **`test_run`**: Test execution run.
   * `test_names` (list of strings, required), `exit_code` (integer, required), `passed_count` (integer, required), `failed_count` (integer, required)
10. **`build_run`**: Build process execution.
    * `exit_code` (integer, required)
11. **`git_diff`**: Working tree or commit diff.
    * `diff_hash` (non-empty string, required), `files_changed` (list of strings, required)
12. **`git_commit`**: VCS commit.
    * `commit_hash` (non-empty string, required), `message` (non-empty string, required)
13. **`error`**: Agent execution error or failure.
    * `message` (non-empty string, required), `related_to` (string or None, optional)
14. **`artifact_created`**: Generated file or artifact.
    * `artifact_type` (non-empty string, required), `path` (non-empty string, required)
15. **`requirement`**: Task requirement specification.
    * `content` (non-empty string, required)
16. **`constraint`**: Execution or safety constraint.
    * `content` (non-empty string, required)
17. **`verification`**: Explicit assertion or verification check.
    * `content` (non-empty string, required), `passed` (bool, required)

#### Text Streaming Types
18. **`text_chunk`**: Raw incoming or streaming message text block.
    * `content` (non-empty string, required)

