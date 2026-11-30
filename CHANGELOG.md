# Changelog

All notable changes to this project will be documented in this file.

## [0.6.2] - 2026-11-30

### Fixed
- **Deep-Copy Receipt Isolation (`get_node_with_status`)**: Used `copy.deepcopy()` instead of shallow `dict()` when returning recoverable nodes/receipts so mutating nested `arguments` or `value` dicts/lists never mutates `graph.nodes`.
- **Single-Node Cycle (Self-Loop) Detection**: Updated `collapse_cycles()` in `topo_sampler.py` to detect and collapse single-node `sequence` self-loops (`u -> u`) into cycle cluster receipts.
- **PyPI Logo & Documentation Links**: Replaced relative image and document links in `README.md` with absolute `raw.githubusercontent.com` / `github.com` URLs so the logo, license badge, and doc links render properly on PyPI as well as GitHub.
- **CI Matrix & Python Support**: Dropped EOL Python 3.9 (unsupported by `ubuntu-latest` runners and `mcp`/`langgraph` dependencies) and aligned `requires-python = ">=3.10"` with the 3.10–3.13 CI matrix on Ubuntu and Windows.

### Performance
- **O(N+E) Cycle-Collapse Edge Rebuild**: Hoisted edge-rebuild lookups in `collapse_cycles()` (`topo_sampler.py`) to run in O(N+E) time instead of repeated per-SCC scans.

### Benchmark Harness (`benchmarks/swebench_pilot`, non-core)
- **`read_file` Defaults, EOF Reporting & Range Validation**: Made `start_line` (default `1`) and `end_line` (default `start_line + 199`) optional in both schema and implementation, added total-line/EOF indicators, and validated invalid line ranges.
- **Execution Trace & Patch Hygiene**: Added atomic, secret-free `trace.json` persistence and excluded `__pycache__/`, `*.py[cod]`, and `.pytest_cache/` from disposable repo commits and `extract_git_diff()`.
- **Local Ollama Backend & Sandbox Hardening**: Added `OllamaResponsesClient` with $0 API-cost accounting, truncated/malformed tool-call guards, strict summarization completion checks, persistent Docker sandboxing, and `dev__ledger-001` task fixture.

## [0.6.1] - 2026-11-28

### Fixed
- **Zero-Dependency Quick Start (`tracegc.store`)**: Moved `MemoryStore`, `ContextStore`, storage errors, and canonical payload hashing directly into core `tracegc/store/` (`tracegc-storage` re-exports them for backward compatibility). `pip install tracegc` and `TraceGC()` now work cleanly in an isolated environment without installing `tracegc-storage`.
- **Cycle Collapse Retention**: Preserved protected events inside strongly connected components (`collapse_cycles`) and retained uncollapsed cycle nodes in topological order.
- **Resolved-Error Pruning Precision**: Tightened Rule 4 in `semantic_engine.py` to require explicit `related_to` / `call_id` links or exact full command/test name matches.
- **LangGraph & CrewAI Adapters**: Tracked `tool_call` IDs by `run_id` across delays and referenced real emitted node IDs in `on_chain_error` (`tracegc-langgraph`); emitted structured `tool_call`/`tool_result` events with stable IDs for `AgentAction` steps (`tracegc-crewai`).
- **Validation & Schema**: Rejected boolean timestamps in `validate_event()`, updated `AGENTS.md` to document all 18 event types and integer timestamps, corrected `DECISIONS.md` test citations, and removed unused `events.pruned` column from `SQLiteStore`.
- **Benchmark & Latency Framing**: Aligned README and writeup latency claims (`~1–3 ms locally`, matching 1.1–2.8 ms benchmark measurements) and clarified that 100% accuracy figures refer to the four semantic evaluation probes in the benchmark suite.

## [0.6.0] - 2026-09-06

### Added
- **LangGraph Adapter (`tracegc-langgraph`)**: Fully implemented adapter package with lazy duck-typed callback integration, state diffing, error abandonment, `wrap_graph()` 1-line wrapper, and comprehensive integration tests.
- **GitHub Actions CI Workflow**: Added `.github/workflows/tests.yml` running the full monorepo test suite (171 tests across core and all adapters) across an OS matrix (Ubuntu and Windows) and Python versions (3.10, 3.11, 3.12).
- **Python Version & Trove Classifiers**: Added explicit `Programming Language :: Python :: 3` (3.9, 3.10, 3.11, 3.12, 3.13) classifiers and metadata to `pyproject.toml` to enable dynamic version badge rendering on PyPI and Shields.io.

### Fixed
- **Packaging Scope & Distribution Fix**: Replaced loose `include = ["tracegc*"]` root glob with explicit `packages = ["tracegc", "tracegc.benchmark", "tracegc.benchmark.fixtures"]`. *Note on v0.5.0:* In `tracegc==0.5.0`, the root-level wildcard bundled sibling monorepo packages (`tracegc-crewai`, `tracegc-langgraph`, `tracegc-mcp`, `tracegc-storage`) and their test suites directly into the core wheel on PyPI. Version 0.5.0 has been yanked, and 0.6.0 wheels strictly contain only the core `tracegc` library and benchmark assets.
- **PyPI Project URLs**: Corrected Web App URL from obsolete `trace-gc-web.vercel.app` (404) to live `tracegc.vercel.app`.
- **Docs & Benchmarks**: Overhauled all four READMEs with accurate, reproducible benchmark figures, verified copy-pasteable snippets, consistent architectural positioning, and live CI status badges.
- **PowerShell MCP Shell Handling**: Documented argument delimiter quoting for `claude mcp add` under Windows PowerShell.

## [0.5.0] - 2026-08-15


### Changed
- **Breaking Monorepo Rename**: Renamed core library package, imports, and CLI executable from `trace-gc` / `trace_gc` to `tracegc` (no hyphen/underscore). Renamed adapter packages to `tracegc-langgraph`, `tracegc-crewai`, `tracegc-mcp`, and `tracegc-storage`. Import paths across all packages now use `tracegc`, `tracegc_langgraph`, `tracegc_crewai`, `tracegc_mcp`, and `tracegc_storage`.
- **CrewAI Adapter (`tracegc-crewai`)**: Added a dedicated CrewAI adapter package providing `TraceGCCrewCallback`, `create_step_callback`, `TraceGCCrewAdapter`, and `compact_messages` for CrewAI step and task context compaction.
- **Benchmark CLI Subcommand (`tracegc benchmark`)**: Added a CLI subcommand to reproduce comparative benchmark token counts and probe results locally against bundled fixtures (`--sample`) or custom trace files (`tracegc benchmark <path>`).
- **README positioning vs. provider-native compaction**: Added a "Provider-Native Compaction vs. TraceGC" section documenting how TraceGC relates to Anthropic's `compact` API, OpenAI's trained-in Codex pruning, and Google ADK's compaction — positioned as a deterministic pre-filter that can run upstream of these, not a replacement for them. Updated "TraceGC's Niche" and the top feature list to match.

## [0.4.0] - 2026-08-13

### Added
- **Incremental Caching**: Added `SemanticCache` with stable content hashing (`get_stable_event_id`) and parser version invalidation to prevent redundant regex parsing.
- **O(N) Compaction Optimizations**: Optimized graph traversal reference lookups in `apply_semantic_pruning` from \(O(N^2)\) to \(O(N)\) by pre-calculating active target targets, yielding a 35x latency reduction for 10K events.
- **Obsolete Reads Compaction (Rule 5C)**: Compacts `file_read` / `view_file` calls when a subsequent write/edit modification occurs on the same file path.
- **Redundant Verifications Compaction (Rule 5F)**: Compacts older successful tests and manual verifications, preserving only the latest success.
- **Information Value Analysis Mode**: Added `analyze_retained_events` to inspect and classify trace compaction rationale, current state, and potential candidates.
- **Ambiguity Fallback**: Prevents false pruning on negated, required, or conditional statements by falling back to standard preservation events.
- **Semantic Equivalence Evaluation**: Refactored the benchmark evaluation to support normalized alternates and graph nodes.

### Changed
- **License**: Changed project license to Apache 2.0, effective from version 0.1.0 onward.

## [0.3.0] - 2026-08-08

### Added
- **Coding Agent Event Schema**: Added 12 new coding-specific event types: `file_read`, `file_edit`, `command_run`, `test_run`, `build_run`, `git_diff`, `git_commit`, `error`, `artifact_created`, `requirement`, `constraint`, and `verification`. Enforced non-empty validations on string fields.
- **Coding Prompt Rendering**: Added human-readable single-line formats for the new event types. Implemented test names list truncation formatting for `test_run` (>3 tests).
- **CLIexplain details**: Extended `explain` subcommand to output the target details of `error` events' `related_to` field, with safe lookup tolerance for missing/pruned IDs.

## [0.2.1] - 2026-08-08

### Changed
- **Benchmark Correction**: Removed synthetic cross-edge injection from the comparative benchmark runner for `trace_gc_pipeline`, scoring all methods on natural traces. Corrected the medium-tier token count average to **299.0** tokens.
- **Cycle Collapse Note**: Added methodology notes indicating cycle collapse is verified separately in unit tests (`tests/test_topo_sampler.py`).
- **Docs**: Changed relative markdown links in `README.md` and `benchmark_report.md` to absolute GitHub paths to prevent broken links when rendered on PyPI.

## [0.2.0] - 2026-08-08

### Added
- **Retention Policy & Safety primitives**:
  - Optional event schema attributes: `importance` (`critical`, `task`, `session`, `temporary`, `debug`), `tags`, and `retain_until` (`task_end`, `session_end`, `None`).
  - Added `is_protected(event)` check inside override, dead-branch sweeper, and deduplication engines to prevent pruning of critical events.
  - Added `protected` tracking inside `StateGraph` along with audit/reason logs for compaction (`prune_reasons`, `protected_reasons`).
- **CLI Management Tool**:
  - `trace-gc compact [--dry-run] <trace>`: Compacts events; dry-run mode displays prune/protect actions and token savings without outputting the prompt.
  - `trace-gc explain <trace> <node_id>`: Displays full event data, status (pruned/protected/kept), and details of what would/did override or abandon the node.
  - `trace-gc restore <trace> <node_id>`: Recovers and prints the original event payload of a pruned node.
  - `trace-gc diff <trace>`: Displays a unified diff showing original vs compacted prompt.

## [0.1.1] - 2026-08-06

### Changed
- **Docs**: Added methodology caveat for the decision probe's exact-substring-matching limitation; corrected average latency figure for `ai_summarize_recursive` on long traces to exclude a rate-limit retry wait.

## [0.1.0] - 2026-07-31

### Added
- **Core Compaction Pipeline (Week 1)**:
  - `StateGraph` core graph model with optimized forward adjacency cache mapping and reverse lookup.
  - **Dead-Branch Sweeper (DFS)**: Prunes unsuccessful branches starting from `abandon` events.
  - **Override Engine**: Prunes overridden variable updates (`set_var` events) among surviving nodes.
  - **Deduplication Engine**: Deduplicates exact-duplicate tool call results.
  - **Topological Sampler**: Detects cycles and strongly connected components (SCCs) via Tarjan's algorithm and collapses them.
  - **Receipts**: Preserves original events of pruned nodes for recovery.
- **Packaging and PEP 621 Standard (Week 2 - In Progress)**:
  - Added `pyproject.toml` using PEP 621 format.
  - Core library remains completely dependency-free, with testing libraries configured as optional dependencies.
  - Added MIT `LICENSE` and initial packaging configurations.
