"""Offline verification tests for the LangGraph + SWE-bench Lite pilot harness."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

from benchmarks.swebench_pilot.llm import (
    LLMResponse,
    OpenAIResponsesClient,
    ToolCallRequest,
    compute_cost_usd,
)
from benchmarks.swebench_pilot.runner import PilotRunner, write_prediction_jsonl
from benchmarks.swebench_pilot.strategies import build_strategy
from benchmarks.swebench_pilot.tools import get_tool_schemas


def _init_buggy_git_repo(repo_dir: Path) -> None:
    """Create a minimal local Python git repository with a failing unit test."""
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "calc.py").write_text(
        "def add(a: int, b: int) -> int:\n"
        "    return a - b  # bug\n",
        encoding="utf-8",
    )
    (repo_dir / "test_calc.py").write_text(
        "from calc import add\n\n"
        "def test_add():\n"
        "    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "add", "."], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "-m", "init buggy repo"], cwd=str(repo_dir), check=True, capture_output=True)


class ScriptedBugFixLLM:
    """Deterministic scripted LLM that executes a 5-step read -> test -> edit -> test -> done loop."""

    def __init__(self) -> None:
        self.turn = 0
        self.seen_tool_names: List[List[str]] = []

    def generate(
        self,
        instructions: str,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        max_output_tokens: Any = None,
    ) -> LLMResponse:
        self.turn += 1
        self.seen_tool_names.append([t["name"] for t in tools])

        if self.turn == 1:
            return LLMResponse(
                tool_calls=[
                    ToolCallRequest(
                        call_id="c1",
                        name="read_file",
                        arguments={"path": "calc.py", "start_line": 1, "end_line": 10},
                    )
                ],
                input_tokens=200,
                output_tokens=30,
            )
        if self.turn == 2:
            return LLMResponse(
                tool_calls=[
                    ToolCallRequest(
                        call_id="c2",
                        name="run_command",
                        arguments={"command": f'"{sys.executable}" -m pytest test_calc.py'},
                    )
                ],
                input_tokens=350,
                output_tokens=25,
            )
        if self.turn == 3:
            return LLMResponse(
                tool_calls=[
                    ToolCallRequest(
                        call_id="c3",
                        name="edit_file",
                        arguments={
                            "path": "calc.py",
                            "old_text": "return a - b  # bug",
                            "new_text": "return a + b",
                        },
                    )
                ],
                input_tokens=500,
                output_tokens=40,
            )
        if self.turn == 4:
            return LLMResponse(
                tool_calls=[
                    ToolCallRequest(
                        call_id="c4",
                        name="run_command",
                        arguments={"command": f'"{sys.executable}" -m pytest test_calc.py'},
                    )
                ],
                input_tokens=400,
                output_tokens=25,
            )
        return LLMResponse(
            text="Fixed add() in calc.py and verified test_calc.py passes.",
            tool_calls=[],
            input_tokens=300,
            output_tokens=20,
        )


def test_equal_tool_capabilities_and_ablation():
    """All 4 primary strategies get identical tools; only tracegc_with_receipts gets get_receipt."""
    primary_names = [
        "full_history",
        "sliding_window",
        "llm_summarization",
        "tracegc_without_receipts",
    ]
    tool_sets = []
    for name in primary_names:
        strat = build_strategy(name, summarizer_fn=lambda t: "summary")
        assert strat.enable_receipt_tool is False
        tool_sets.append([t["name"] for t in get_tool_schemas(strat.enable_receipt_tool)])

    for ts in tool_sets:
        assert ts == tool_sets[0]
        assert "get_receipt" not in ts

    ablation = build_strategy("tracegc_with_receipts")
    assert ablation.enable_receipt_tool is True
    ablation_tools = [t["name"] for t in get_tool_schemas(ablation.enable_receipt_tool)]
    assert "get_receipt" in ablation_tools


def test_responses_api_payload_omits_temperature_and_top_p():
    """Verify GPT-6.2 Sol Responses API call uses reasoning='medium' and omits temperature/top_p."""
    captured_kwargs: Dict[str, Any] = {}

    class FakeResponses:
        def create(self, **kwargs: Any) -> Any:
            captured_kwargs.update(kwargs)
            return SimpleNamespace(
                output=[],
                output_text="done",
                usage=SimpleNamespace(input_tokens=1000, output_tokens=500),
            )

    client = OpenAIResponsesClient.__new__(OpenAIResponsesClient)
    client.model = "gpt-6.2-sol"
    client.reasoning_effort = "medium"
    client.client = SimpleNamespace(responses=FakeResponses())

    resp = client.generate(
        instructions="sys",
        messages=[{"role": "user", "content": "hi"}],
        tools=get_tool_schemas(False),
    )

    assert captured_kwargs["model"] == "gpt-6.2-sol"
    assert captured_kwargs["reasoning"] == {"effort": "medium"}
    assert "temperature" not in captured_kwargs
    assert "top_p" not in captured_kwargs
    assert resp.input_tokens == 1000
    assert resp.output_tokens == 500
    # $2/1M * 1000 + $10/1M * 500 = 0.002 + 0.005 = 0.007
    assert abs(compute_cost_usd(resp.input_tokens, resp.output_tokens) - 0.007) < 1e-9


def test_langgraph_pilot_all_strategies_against_local_repo(tmp_path: Path):
    """End-to-end verification of tool execution, trace capture, compaction, diff, and predictions.jsonl."""
    strategies = [
        build_strategy("full_history"),
        build_strategy("sliding_window", max_recent_messages=2),
        build_strategy("llm_summarization", summarizer_fn=lambda txt: "summary", trigger_messages=2, keep_recent=2),
        build_strategy("tracegc_without_receipts"),
        build_strategy("tracegc_with_receipts"),
    ]

    results = []
    for idx, strat in enumerate(strategies, start=1):
        repo_dir = tmp_path / f"repo_{idx}"
        _init_buggy_git_repo(repo_dir)
        llm = ScriptedBugFixLLM()
        runner = PilotRunner(llm_client=llm, strategy=strat, max_steps=10)
        res = runner.run_task(
            instance_id="local__calc-001",
            problem_statement="Fix add(a, b) in calc.py so test_calc.py passes.",
            repo_dir=repo_dir,
            run_index=1,
        )
        results.append(res)

        assert res.steps == 5
        assert res.failed_compactions == 0
        assert res.incomplete_trace is False
        assert "-    return a - b  # bug" in res.model_patch
        assert "+    return a + b" in res.model_patch
        assert res.total_input_tokens == 1750
        assert res.total_output_tokens == 140
        assert len(res.compaction_steps) == 5
        assert res.median_compaction_ms >= 0.0
        assert res.p95_compaction_ms >= res.median_compaction_ms

    pred_path = write_prediction_jsonl(results, tmp_path / "predictions.jsonl")
    lines = pred_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 5
    first = json.loads(lines[0])
    assert first["instance_id"] == "local__calc-001"
    assert first["model_name_or_path"] == "gpt-6.2-sol__full_history__run1"
    assert "return a + b" in first["model_patch"]


def test_cached_and_cache_write_cost_accounting():
    """Verify $2/1M uncached, $0.10/1M cached, $2.50/1M cache write, and $10/1M output (<= 272K)."""
    # 100,000 total input = 50k uncached + 40k cached + 10k cache_write; 20k output
    cost = compute_cost_usd(
        input_tokens=100_000,
        output_tokens=20_000,
        cached_tokens=40_000,
        cache_write_tokens=10_000,
    )
    # 0.05*2.0 + 0.04*0.10 + 0.01*2.50 + 0.02*10.0 = 0.1 + 0.004 + 0.025 + 0.2 = 0.329
    assert abs(cost - 0.329) < 1e-9


def test_preflight_token_counter_and_summarization_cost(tmp_path: Path):
    """Verify OpenAI token-counter hook and llm_summarization extra cost tracking."""
    from benchmarks.swebench_pilot.llm import SummarizationResult

    repo_dir = tmp_path / "repo_sum"
    _init_buggy_git_repo(repo_dir)

    class TokenCountingMockLLM(ScriptedBugFixLLM):
        def count_input_tokens(self, instructions, messages, tools) -> int:
            return 100 * len(messages)

    llm = TokenCountingMockLLM()
    strat = build_strategy(
        "llm_summarization",
        summarizer_fn=lambda txt: SummarizationResult(
            text="concise summary",
            input_tokens=1000,
            output_tokens=200,
            cached_tokens=500,
            cost_usd=compute_cost_usd(1000, 200, cached_tokens=500),
        ),
        trigger_messages=2,
        keep_recent=2,
    )
    runner = PilotRunner(llm_client=llm, strategy=strat, max_steps=10)
    res = runner.run_task("local__sum-001", "Fix add()", repo_dir=repo_dir)

    assert res.token_counter_source == "openai_api"
    assert res.summarization_cost_usd > 0.0
    assert res.api_cost_usd > res.summarization_cost_usd
    assert res.is_ablation is False


def test_budget_guard_stops_before_overspend(tmp_path: Path):
    """Verify max_cost_usd halts execution cleanly when spend reaches limit."""
    repo_dir = tmp_path / "repo_budget"
    _init_buggy_git_repo(repo_dir)

    class ExpensiveLLM(ScriptedBugFixLLM):
        def generate(self, instructions, messages, tools, max_output_tokens=None):
            resp = super().generate(instructions, messages, tools, max_output_tokens=max_output_tokens)
            resp.input_tokens = 100_000  # $0.20 per step
            resp.output_tokens = 10_000  # $0.10 per step -> $0.30/step
            return resp

    runner = PilotRunner(
        llm_client=ExpensiveLLM(),
        strategy=build_strategy("tracegc"),
        max_steps=10,
        max_cost_usd=0.25,
    )
    res = runner.run_task("local__budget-001", "Fix add()", repo_dir=repo_dir)

    assert res.budget_exceeded is True
    assert res.incomplete_trace is True
    assert res.steps == 1


def test_cli_run_dev_dry_run_and_disposable_worktree(tmp_path: Path):
    """Verify run-dev --dry-run validates config, creates/cleans worktree, and makes zero API calls."""
    from benchmarks.swebench_pilot.cli import main as cli_main

    repo_dir = tmp_path / "src_repo"
    _init_buggy_git_repo(repo_dir)
    task_file = tmp_path / "task.json"
    task_file.write_text(
        json.dumps({"instance_id": "dev-001", "problem_statement": "Fix add()"}),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"

    rc = cli_main([
        "run-dev",
        "--repo", str(repo_dir),
        "--task", str(task_file),
        "--strategy", "tracegc",
        "--max-steps", "10",
        "--max-cost-usd", "1.00",
        "--output-dir", str(out_dir),
        "--sandbox", "host_sanitized",
        "--allow-unsafe-host-exec",
        "--dry-run",
    ])
    assert rc == 0
    summary = json.loads((out_dir / "session_summary.json").read_text(encoding="utf-8"))
    assert summary["dry_run"] is True
    assert summary["strategy"] == "tracegc_without_receipts"
    assert summary["is_ablation"] is False
    assert summary["worktree_verified"] is True
    assert "get_receipt" not in summary["tool_names"]
    # Source repo must remain clean
    status = subprocess.run(["git", "status", "--porcelain"], cwd=str(repo_dir), capture_output=True, text=True)
    assert status.stdout.strip() == ""


def test_patch_extraction_staged_untracked_deleted_committed(tmp_path: Path):
    """Patch extraction must capture staged, untracked, deleted, and committed changes against base_sha."""
    from benchmarks.swebench_pilot.tools import RepoToolset

    repo_dir = tmp_path / "patch_repo"
    repo_dir.mkdir(parents=True)
    (repo_dir / "a.py").write_text("a = 1\n", encoding="utf-8")
    (repo_dir / "b.py").write_text("b = 1\n", encoding="utf-8")
    (repo_dir / "to_delete.py").write_text("gone = True\n", encoding="utf-8")
    subprocess.run(["git", "init"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "add", "."], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "-m", "base"], cwd=str(repo_dir), check=True, capture_output=True)

    toolset = RepoToolset(repo_dir)

    # 1. Committed change during session
    (repo_dir / "a.py").write_text("a = 2\n", encoding="utf-8")
    subprocess.run(["git", "add", "a.py"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "-m", "agent commit"], cwd=str(repo_dir), check=True, capture_output=True)

    # 2. Staged change
    (repo_dir / "b.py").write_text("b = 2\n", encoding="utf-8")
    subprocess.run(["git", "add", "b.py"], cwd=str(repo_dir), check=True)

    # 3. Deleted file
    (repo_dir / "to_delete.py").unlink()

    # 4. Untracked new file
    (repo_dir / "new_file.py").write_text("created = True\n", encoding="utf-8")

    patch = toolset.extract_git_diff()
    assert "a = 2" in patch
    assert "b = 2" in patch
    assert "to_delete.py" in patch
    assert "new_file.py" in patch
    assert "created = True" in patch


def test_budget_guard_reserves_before_request_and_caps_output_tokens(tmp_path: Path):
    """Pre-request reservation must stop before overspending and cap max_output_tokens."""
    repo_dir = tmp_path / "repo_reserve"
    _init_buggy_git_repo(repo_dir)

    # Case 1: Input tokens alone cost more than budget -> 0 API calls made
    class HugeInputTokenCounter(ScriptedBugFixLLM):
        def count_input_tokens(self, instructions, messages, tools) -> int:
            return 200_000  # $0.40 > $0.25 budget

    llm1 = HugeInputTokenCounter()
    runner1 = PilotRunner(
        llm_client=llm1,
        strategy=build_strategy("tracegc"),
        max_steps=10,
        max_cost_usd=0.25,
    )
    res1 = runner1.run_task("local__res-001", "Fix add()", repo_dir=repo_dir)
    assert res1.steps == 0
    assert res1.api_cost_usd == 0.0
    assert res1.budget_exceeded is True
    assert res1.incomplete_trace is True

    # Case 2: Affordable budget caps max_output_tokens passed to generate()
    seen_max_out: List[Any] = []

    class CapturingLLM(ScriptedBugFixLLM):
        def count_input_tokens(self, instructions, messages, tools) -> int:
            return 50_000  # $0.10 input cost

        def generate(self, instructions, messages, tools, max_output_tokens=None):
            seen_max_out.append(max_output_tokens)
            return super().generate(instructions, messages, tools, max_output_tokens=max_output_tokens)

    runner2 = PilotRunner(
        llm_client=CapturingLLM(),
        strategy=build_strategy("tracegc"),
        max_steps=1,
        max_cost_usd=0.145,  # $0.125 worst-case input -> $0.02 remaining -> 2,000 output tokens (< 4096 default)
    )
    runner2.run_task("local__res-002", "Fix add()", repo_dir=repo_dir)
    assert 1999 <= seen_max_out[0] <= 2000


def test_tracegc_preserves_full_payload_over_2000_chars_and_decisions(tmp_path: Path):
    """Tool outputs >2,000 chars and assistant decisions must be fully preserved and recoverable."""
    from tracegc.compactor import compact_events
    from tracegc.receipts import get_receipt
    from benchmarks.swebench_pilot.tools import RepoToolset

    repo_dir = tmp_path / "long_read_repo"
    _init_buggy_git_repo(repo_dir)
    long_body = "\n".join(f"line_{i} = '{'x' * 40}'" for i in range(80))  # > 3,500 chars
    (repo_dir / "big.py").write_text(long_body, encoding="utf-8")

    toolset = RepoToolset(repo_dir)
    toolset.execute("read_file", {"path": "big.py", "start_line": 1, "end_line": 80})
    toolset.record_decision("Decided to inspect big.py before editing.")

    # Verify tool_result and file_read both hold >2000 chars without truncation
    tr_event = next(e for e in toolset.events if e["type"] == "tool_result")
    fr_event = next(e for e in toolset.events if e["type"] == "file_read")
    dec_event = next(e for e in toolset.events if e["type"] == "decision")
    assert len(tr_event["result"]) > 2500
    assert "line_79" in tr_event["result"]
    assert "line_79" in fr_event["content"]
    assert dec_event["content"] == "Decided to inspect big.py before editing."

    # Mark pruned and verify full recovery via get_receipt
    comp = compact_events(toolset.events)
    graph = comp["graph"]
    graph.mark_pruned(tr_event["id"])
    recovered = get_receipt(graph, tr_event["id"])
    assert len(recovered["result"]) > 2500
    assert "line_79" in recovered["result"]


def test_summarization_includes_tool_calls_and_falls_back_safely():
    """Summarizer transcript must include tool_calls and fall back to full history on failure."""
    seen_transcripts: List[str] = []

    def ok_summarizer(txt: str) -> str:
        seen_transcripts.append(txt)
        return "short summary"

    messages = [
        {"role": "user", "content": "Fix bug"},
        {"role": "assistant", "content": "Checking", "tool_calls": [{"call_id": "c1", "name": "read_file", "arguments": {"path": "a.py"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "file body"},
        {"role": "assistant", "content": "Editing"},
    ]

    strat_ok = build_strategy("llm_summarization", summarizer_fn=ok_summarizer, trigger_messages=2, keep_recent=1)
    prep_ok = strat_ok.prepare(messages, [])
    assert prep_ok.metrics.failed is False
    assert "read_file" in seen_transcripts[0]
    assert "a.py" in seen_transcripts[0]

    def failing_summarizer(txt: str) -> str:
        raise RuntimeError("API timeout")

    strat_fail = build_strategy("llm_summarization", summarizer_fn=failing_summarizer, trigger_messages=2, keep_recent=1)
    prep_fail = strat_fail.prepare(messages, [])
    assert prep_fail.metrics.failed is True
    assert "API timeout" in (prep_fail.metrics.error or "")
    # Full original messages preserved on failure
    assert prep_fail.messages == messages


def test_host_sanitized_strips_api_keys_and_cli_requires_opt_in(tmp_path: Path, monkeypatch):
    """Host command runner must strip API keys, and CLI must block host exec without explicit flag."""
    import pytest
    from benchmarks.swebench_pilot.cli import main as cli_main
    from benchmarks.swebench_pilot.tools import RepoToolset

    repo_dir = tmp_path / "env_repo"
    _init_buggy_git_repo(repo_dir)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-not-leak")

    toolset = RepoToolset(repo_dir, sandbox_mode="host_sanitized")
    out = toolset.execute(
        "run_command",
        {"command": f'"{sys.executable}" -c "import os; print(\'LEAK\' if \'OPENAI_API_KEY\' in os.environ else \'CLEAN\')"'},
    )
    assert "CLEAN" in out
    assert "LEAK" not in out

    task_file = tmp_path / "task.json"
    task_file.write_text(json.dumps({"instance_id": "t1", "problem_statement": "Fix"}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="allow-unsafe-host-exec"):
        cli_main([
            "run-dev",
            "--repo", str(repo_dir),
            "--task", str(task_file),
            "--strategy", "tracegc",
            "--output-dir", str(tmp_path / "out"),
            "--sandbox", "host_sanitized",
        ])


def test_long_context_and_cache_write_pricing():
    """Verify >272K long-context (2x input/cache, 1.5x output) and cache-write pricing."""
    # Standard <= 272K: 100k uncached ($2/M) + 100k cache_write ($2.50/M) + 50k cached ($0.10/M) + 10k out ($10/M)
    std = compute_cost_usd(
        input_tokens=250_000,
        output_tokens=10_000,
        cached_tokens=50_000,
        cache_write_tokens=100_000,
    )
    # 0.1*2.0 + 0.05*0.10 + 0.1*2.50 + 0.01*10.0 = 0.2 + 0.005 + 0.25 + 0.1 = 0.555
    assert abs(std - 0.555) < 1e-9

    # Long context > 272K: 300k total (100k uncached, 100k cached, 100k cache_write), 100k out
    # Rates: uncached=$4/M, cached=$0.20/M, cache_write=$5/M, output=$15/M
    lng = compute_cost_usd(
        input_tokens=300_000,
        output_tokens=100_000,
        cached_tokens=100_000,
        cache_write_tokens=100_000,
    )
    # 0.1*4.0 + 0.1*0.20 + 0.1*5.0 + 0.1*15.0 = 0.4 + 0.02 + 0.5 + 1.5 = 2.42
    assert abs(lng - 2.42) < 1e-9


def test_summarization_budget_refusal_and_token_count_failure(tmp_path: Path):
    """Summarizer must be refused before calling API if budget is insufficient; token-count failure must halt under strict budget."""
    repo_dir = tmp_path / "repo_sum_budget"
    _init_buggy_git_repo(repo_dir)

    # 1. Summarizer refused before calling summarizer_fn when budget cannot cover summarization
    called = []
    strat = build_strategy(
        "llm_summarization",
        summarizer_fn=lambda txt, max_output_tokens=None: called.append(txt) or "sum",
        trigger_messages=0,
        keep_recent=0,
    )
    prep = strat.prepare(
        messages=[
            {"role": "user", "content": "Fix bug"},
            {"role": "assistant", "content": "Step 1 " * 200},
            {"role": "assistant", "content": "Step 2 " * 200},
        ],
        events=[],
        budget_remaining_usd=0.0001,
        summarizer_token_counter=lambda txt: 100_000,  # $0.25 worst-case input > $0.0001
    )
    assert called == []
    assert prep.metrics.budget_refused is True
    assert prep.metrics.failed is True

    # 2. Token-count API failure under strict budget halts cleanly before generate()
    class FailingCountLLM(ScriptedBugFixLLM):
        def count_input_tokens(self, instructions, messages, tools) -> int:
            raise RuntimeError("Count endpoint 503")

    llm = FailingCountLLM()
    runner = PilotRunner(
        llm_client=llm,
        strategy=build_strategy("tracegc"),
        max_steps=5,
        max_cost_usd=1.00,
    )
    res = runner.run_task("local__failcount-001", "Fix add()", repo_dir=repo_dir)
    assert res.steps == 0
    assert res.budget_exceeded is True
    assert res.incomplete_trace is True
    assert res.token_counter_source == "api_failed"


def test_list_files_rejects_path_traversal(tmp_path: Path):
    """list_files() must reject '..' and absolute paths."""
    import pytest
    from benchmarks.swebench_pilot.tools import RepoToolset

    repo_dir = tmp_path / "trav_repo"
    _init_buggy_git_repo(repo_dir)
    (tmp_path / "secret.txt").write_text("secret", encoding="utf-8")

    toolset = RepoToolset(repo_dir)
    out1 = toolset.execute("list_files", {"pattern": "../*"})
    assert "ERROR:" in out1
    assert "secret.txt" not in out1

    out2 = toolset.execute("list_files", {"pattern": "/etc/*"})
    assert "ERROR:" in out2


def test_persistent_docker_container_and_preflight(tmp_path: Path, monkeypatch):
    """Verify persistent docker run -d -> docker exec -> docker rm -f lifecycle and preflight."""
    from benchmarks.swebench_pilot.tools import RepoToolset
    from benchmarks.swebench_pilot.cli import verify_docker_preflight

    repo_dir = tmp_path / "docker_repo"
    _init_buggy_git_repo(repo_dir)

    docker_cmds: List[List[str]] = []

    def fake_run(cmd, **kwargs):
        if isinstance(cmd, list) and cmd[0] == "docker":
            docker_cmds.append(cmd)
            if cmd[1] == "run" and "-d" in cmd:
                return SimpleNamespace(returncode=0, stdout="cid_123\n", stderr="")
            return SimpleNamespace(returncode=0, stdout="ok\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="abc123\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    verify_docker_preflight("python:3.12-slim")
    toolset = RepoToolset(repo_dir, sandbox_mode="docker", docker_image="python:3.12-slim")
    toolset.start_sandbox()
    toolset.execute("run_command", {"command": "pytest"})
    assert toolset.run_verification("pytest -q") is True
    toolset.close()

    actions = [c[1] for c in docker_cmds]
    assert "info" in actions
    assert actions.count("run") == 2  # 1 preflight + 1 persistent -d container
    assert actions.count("exec") == 2  # 1 run_command + 1 run_verification
    assert "rm" in actions


def test_docker_user_posix_uid_gid_mapping(tmp_path: Path, monkeypatch):
    """Verify POSIX workspaces map docker_user to repo owner UID:GID and reject root-owned dirs."""
    import pytest
    from benchmarks.swebench_pilot.tools import RepoToolset, _default_docker_user

    repo_dir = tmp_path / "uid_repo"
    _init_buggy_git_repo(repo_dir)

    monkeypatch.setattr(Path, "stat", lambda self: SimpleNamespace(st_uid=1001, st_gid=1001))
    assert _default_docker_user(repo_dir, os_name="posix") == "1001:1001"

    monkeypatch.setattr(Path, "stat", lambda self: SimpleNamespace(st_uid=0, st_gid=0))
    with pytest.raises(RuntimeError, match="root-owned"):
        _default_docker_user(repo_dir, os_name="posix")
    # host_sanitized mode must not invoke POSIX UID check or reject root-owned dirs
    host_ts = RepoToolset(repo_dir, sandbox_mode="host_sanitized")
    assert host_ts.docker_user is None


def test_summarization_token_count_latency_separated():
    """Summarization token-counter latency must be recorded separately from local compaction_latency_ms."""
    import time

    def slow_sum_counter(txt: str) -> int:
        time.sleep(0.05)
        return 100

    strat = build_strategy(
        "llm_summarization",
        summarizer_fn=lambda txt, max_output_tokens=None: "summary",
        trigger_messages=1,
        keep_recent=1,
    )
    prep = strat.prepare(
        messages=[
            {"role": "user", "content": "Fix bug"},
            {"role": "assistant", "content": "Step 1"},
            {"role": "assistant", "content": "Step 2"},
        ],
        events=[],
        budget_remaining_usd=1.0,
        summarizer_token_counter=slow_sum_counter,
    )
    assert prep.metrics.summarization_token_count_latency_ms >= 40.0
    assert prep.metrics.compaction_latency_ms < 25.0


def test_real_docker_sandbox_end_to_end(tmp_path: Path):
    """Real end-to-end Docker smoke test (skipped automatically if Docker daemon is not running)."""
    import pytest
    from benchmarks.swebench_pilot.cli import verify_docker_preflight
    from benchmarks.swebench_pilot.tools import RepoToolset

    info = subprocess.run(
        ["docker", "info", "--format", "{{.OSType}}"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if info.returncode != 0:
        pytest.skip("Docker daemon unavailable")
    if info.stdout.strip().lower() != "linux":
        pytest.skip(
            f"Linux Docker image test requires Linux containers; detected {info.stdout.strip()!r}"
        )

    # Ensure tracegc-pilot-dev:latest is built if not present
    img_check = subprocess.run(
        ["docker", "image", "inspect", "tracegc-pilot-dev:latest"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if img_check.returncode != 0:
        dockerfile = Path(__file__).resolve().parents[1] / "Dockerfile.dev"
        subprocess.run(
            ["docker", "build", "-t", "tracegc-pilot-dev:latest", "-f", str(dockerfile), str(dockerfile.parent)],
            check=True,
            timeout=180,
        )

    verify_docker_preflight("tracegc-pilot-dev:latest")
    repo_dir = tmp_path / "real_docker_repo"
    _init_buggy_git_repo(repo_dir)

    toolset = RepoToolset(repo_dir, sandbox_mode="docker", docker_image="tracegc-pilot-dev:latest")
    try:
        toolset.start_sandbox()
        # Verify unprivileged container can create and delete files inside /workspace
        out_write = toolset.execute(
            "run_command",
            {"command": "python -c \"import pathlib; p=pathlib.Path('/workspace/.write_probe'); p.write_text('ok'); p.unlink(); print('WRITE_OK')\""},
        )
        assert "exit_code=0" in out_write
        assert "WRITE_OK" in out_write
        # Verify failing test inside container, edit file, verify passing test + git diff
        out_fail = toolset.execute("run_command", {"command": "python -m pytest test_calc.py"})
        assert "exit_code=1" in out_fail
        toolset.execute("edit_file", {"path": "calc.py", "old_text": "return a - b  # bug", "new_text": "return a + b"})
        assert toolset.run_verification("python -m pytest test_calc.py") is True
        patch = toolset.extract_git_diff()
        assert "+    return a + b" in patch
    finally:
        toolset.close()


def test_ollama_client_init_and_zero_cost_accounting(tmp_path: Path):
    """Offline tests for OllamaResponsesClient init, tool parsing, tool-result conversion, usage, $0 cost, and local token fallback."""
    from benchmarks.swebench_pilot.llm import (
        OLLAMA_API_KEY,
        OLLAMA_BASE_URL,
        OLLAMA_MODEL_NAME,
        OllamaResponsesClient,
        _messages_to_responses_input,
    )

    # 1. Initialization defaults (no real API key, no count_input_tokens)
    client = OllamaResponsesClient()
    assert client.provider == "ollama"
    assert client.is_local is True
    assert client.model == OLLAMA_MODEL_NAME
    assert client.base_url == OLLAMA_BASE_URL
    assert client.client.api_key == OLLAMA_API_KEY
    assert not hasattr(client, "count_input_tokens")

    # 2. Tool-result conversion preserves call_id
    converted = _messages_to_responses_input([
        {"role": "user", "content": "check"},
        {"role": "assistant", "content": "", "tool_calls": [{"call_id": "call_1", "name": "read_file", "arguments": {"path": "a.py"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
    ])
    assert converted[1]["type"] == "function_call"
    assert converted[1]["call_id"] == "call_1"
    assert converted[2]["type"] == "function_call_output"
    assert converted[2]["call_id"] == "call_1"

    # 3. Structured function-call parsing + usage extraction + incomplete_details
    class FakeOllamaResponses:
        def __init__(self) -> None:
            self.calls = 0

        def create(self, **kwargs: Any) -> Any:
            self.calls += 1
            if self.calls == 1:
                return SimpleNamespace(
                    status="completed",
                    incomplete_details=None,
                    output=[
                        SimpleNamespace(
                            type="function_call",
                            call_id="call_ol_1",
                            name="edit_file",
                            arguments='{"path": "calc.py", "old_text": "return a - b  # bug", "new_text": "return a + b"}',
                        )
                    ],
                    output_text="",
                    usage=SimpleNamespace(input_tokens=400, output_tokens=50),
                )
            return SimpleNamespace(
                status="completed",
                incomplete_details=None,
                output=[],
                output_text="Fixed.",
                usage=SimpleNamespace(input_tokens=500, output_tokens=30),
            )

    fake_client = OllamaResponsesClient.__new__(OllamaResponsesClient)
    fake_client.provider = "ollama"
    fake_client.is_local = True
    fake_client.model = "qwen3.5:4b"
    fake_client.base_url = OLLAMA_BASE_URL
    fake_client.reasoning_effort = None
    fake_client.client = SimpleNamespace(responses=FakeOllamaResponses())

    repo_dir = tmp_path / "ollama_repo"
    _init_buggy_git_repo(repo_dir)
    runner = PilotRunner(
        llm_client=fake_client,
        strategy=build_strategy("tracegc"),
        max_steps=5,
        max_cost_usd=0.0001,  # Must NOT block local inference
    )
    res = runner.run_task("local__ol-001", "Fix add()", repo_dir=repo_dir)
    assert res.provider == "ollama"
    assert res.model == "qwen3.5:4b"
    assert res.api_cost_usd == 0.0
    assert res.summarization_cost_usd == 0.0
    assert res.total_input_tokens == 900
    assert res.total_output_tokens == 80
    assert res.token_counter_source == "tiktoken_conservative"
    assert res.budget_exceeded is False
    assert "+    return a + b" in res.model_patch


def test_cli_provider_selection_and_openai_compat(tmp_path: Path, monkeypatch):
    """CLI defaults to openai (requires OPENAI_API_KEY) while ollama runs dry-run/live without it."""
    import pytest
    from benchmarks.swebench_pilot.cli import main as cli_main

    repo_dir = tmp_path / "cli_prov_repo"
    _init_buggy_git_repo(repo_dir)
    task_file = tmp_path / "task.json"
    task_file.write_text(json.dumps({"instance_id": "t1", "problem_statement": "Fix"}), encoding="utf-8")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    # Default provider=openai requires OPENAI_API_KEY for live run
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        cli_main([
            "run-dev",
            "--repo", str(repo_dir),
            "--task", str(task_file),
            "--strategy", "tracegc",
            "--output-dir", str(tmp_path / "out_openai"),
            "--sandbox", "host_sanitized",
            "--allow-unsafe-host-exec",
        ])

    # provider=ollama dry-run succeeds without OPENAI_API_KEY and records defaults
    out_dir = tmp_path / "out_ollama"
    rc = cli_main([
        "run-dev",
        "--repo", str(repo_dir),
        "--task", str(task_file),
        "--strategy", "tracegc",
        "--provider", "ollama",
        "--output-dir", str(out_dir),
        "--sandbox", "host_sanitized",
        "--allow-unsafe-host-exec",
        "--dry-run",
    ])
    assert rc == 0
    summary = json.loads((out_dir / "session_summary.json").read_text(encoding="utf-8"))
    assert summary["provider"] == "ollama"
    assert summary["model"] == "qwen3.5:4b"
    assert summary["base_url"] == "http://localhost:11434/v1"
    assert summary["budget_guard_active"] is False


def test_ollama_live_roundtrip_optional():
    """Optional live Ollama round-trip test; runs only when TRACEGC_RUN_OLLAMA_LIVE=1."""
    import os
    import pytest
    from benchmarks.swebench_pilot.llm import OllamaResponsesClient

    if os.environ.get("TRACEGC_RUN_OLLAMA_LIVE") != "1":
        pytest.skip("Set TRACEGC_RUN_OLLAMA_LIVE=1 to run live local Ollama integration test")

    client = OllamaResponsesClient()
    tools = [{
        "type": "function",
        "name": "tracegc_probe",
        "description": "A test function for verifying tool calling.",
        "parameters": {
            "type": "object",
            "properties": {"marker": {"type": "string"}},
            "required": ["marker"],
            "additionalProperties": False,
        },
    }]
    r1 = client.generate(
        instructions="You must call tracegc_probe exactly once with marker=TRACEGC_TOOL_TEST_OK.",
        messages=[{"role": "user", "content": "Call tracegc_probe with marker=TRACEGC_TOOL_TEST_OK."}],
        tools=tools,
        max_output_tokens=512,
    )
    assert r1.status == "completed"
    assert r1.incomplete_details is None
    assert len(r1.tool_calls) == 1
    tc = r1.tool_calls[0]

    r2 = client.generate(
        instructions="Summarize the tool result in one short sentence.",
        messages=[
            {"role": "user", "content": "Call tracegc_probe with marker=TRACEGC_TOOL_TEST_OK."},
            {"role": "assistant", "content": "", "tool_calls": [{"call_id": tc.call_id, "name": tc.name, "arguments": tc.arguments}]},
            {"role": "tool", "tool_call_id": tc.call_id, "content": '{"ok": true}'},
        ],
        tools=tools,
        max_output_tokens=512,
    )
    assert r2.status == "completed"
    assert r2.incomplete_details is None
    assert r2.input_tokens > 0
    assert r2.output_tokens > 0
    assert len(r2.text.strip()) > 0


def test_truncated_and_malformed_tool_calls_never_execute(tmp_path: Path):
    """Verify A/B/C/D truncation and malformed-JSON safety across OllamaResponsesClient and PilotRunner."""
    from benchmarks.swebench_pilot.llm import OllamaResponsesClient, OLLAMA_BASE_URL

    def _make_fake_ollama(raw_resp: Any) -> OllamaResponsesClient:
        c = OllamaResponsesClient.__new__(OllamaResponsesClient)
        c.provider = "ollama"
        c.is_local = True
        c.model = "qwen3.5:4b"
        c.base_url = OLLAMA_BASE_URL
        c.reasoning_effort = None
        c.client = SimpleNamespace(
            responses=SimpleNamespace(create=lambda **kwargs: raw_resp)
        )
        return c

    # Case A: Incomplete response with a valid-looking edit_file function call -> never executed
    repo_a = tmp_path / "repo_a"
    _init_buggy_git_repo(repo_a)
    raw_a = SimpleNamespace(
        status="incomplete",
        incomplete_details={"reason": "max_output_tokens"},
        output=[
            SimpleNamespace(
                type="function_call",
                call_id="call_trunc_valid",
                name="edit_file",
                arguments='{"path": "calc.py", "old_text": "return a - b  # bug", "new_text": "return a + b"}',
            )
        ],
        output_text="",
        usage=SimpleNamespace(input_tokens=100, output_tokens=128),
    )
    client_a = _make_fake_ollama(raw_a)
    parsed_a = client_a.generate("sys", [{"role": "user", "content": "fix"}], [])
    assert parsed_a.tool_calls == []
    assert parsed_a.status == "incomplete"
    assert parsed_a.incomplete_details == {"reason": "max_output_tokens"}

    res_a = PilotRunner(
        llm_client=client_a,
        strategy=build_strategy("tracegc"),
        max_steps=5,
    ).run_task("trunc__a", "Fix add()", repo_dir=repo_a)
    assert res_a.incomplete_trace is True
    assert res_a.model_patch == ""
    assert "return a - b  # bug" in (repo_a / "calc.py").read_text(encoding="utf-8")

    # Even if a custom client returns tool_calls alongside status="incomplete", runner must block execution
    class CustomIncompleteRunnerClient:
        provider = "ollama"
        is_local = True
        model = "qwen3.5:4b"
        reasoning_effort = None

        def generate(self, instructions, messages, tools, max_output_tokens=None):
            return LLMResponse(
                text="",
                tool_calls=[
                    ToolCallRequest(
                        call_id="call_bypass_guard",
                        name="edit_file",
                        arguments={"path": "calc.py", "old_text": "return a - b  # bug", "new_text": "return a + b"},
                    )
                ],
                input_tokens=100,
                output_tokens=128,
                status="incomplete",
                incomplete_details={"reason": "max_output_tokens"},
            )

    repo_a2 = tmp_path / "repo_a2"
    _init_buggy_git_repo(repo_a2)
    res_a2 = PilotRunner(
        llm_client=CustomIncompleteRunnerClient(),
        strategy=build_strategy("tracegc"),
        max_steps=5,
    ).run_task("trunc__a2", "Fix add()", repo_dir=repo_a2)
    assert res_a2.incomplete_trace is True
    assert res_a2.model_patch == ""
    assert "return a - b  # bug" in (repo_a2 / "calc.py").read_text(encoding="utf-8")

    # Case B: Incomplete response with malformed, truncated JSON arguments -> no JSONDecodeError, no execution
    repo_b = tmp_path / "repo_b"
    _init_buggy_git_repo(repo_b)
    raw_b = SimpleNamespace(
        status="incomplete",
        incomplete_details={"reason": "max_output_tokens"},
        output=[
            SimpleNamespace(
                type="function_call",
                call_id="call_trunc_badjson",
                name="edit_file",
                arguments='{"path": "calc.py", "old_text": "return a - b',
            )
        ],
        output_text="",
        usage=SimpleNamespace(input_tokens=100, output_tokens=128),
    )
    res_b = PilotRunner(
        llm_client=_make_fake_ollama(raw_b),
        strategy=build_strategy("tracegc"),
        max_steps=5,
    ).run_task("trunc__b", "Fix add()", repo_dir=repo_b)
    assert res_b.incomplete_trace is True
    assert res_b.model_patch == ""
    assert "return a - b  # bug" in (repo_b / "calc.py").read_text(encoding="utf-8")

    # Case C: Completed response with malformed function-call arguments -> safe protocol failure, no execution
    repo_c = tmp_path / "repo_c"
    _init_buggy_git_repo(repo_c)
    raw_c = SimpleNamespace(
        status="completed",
        incomplete_details=None,
        output=[
            SimpleNamespace(
                type="function_call",
                call_id="call_bad_json",
                name="run_command",
                arguments='{"command": "echo oops',
            )
        ],
        output_text="",
        usage=SimpleNamespace(input_tokens=100, output_tokens=20),
    )
    client_c = _make_fake_ollama(raw_c)
    parsed_c = client_c.generate("sys", [{"role": "user", "content": "run"}], [])
    assert parsed_c.tool_calls == []
    assert parsed_c.parse_error is not None
    assert "Malformed function_call arguments" in parsed_c.parse_error

    res_c = PilotRunner(
        llm_client=client_c,
        strategy=build_strategy("tracegc"),
        max_steps=5,
    ).run_task("trunc__c", "Fix add()", repo_dir=repo_c)
    assert res_c.incomplete_trace is True
    assert "Malformed function_call arguments" in (res_c.incomplete_reason or "")
    assert res_c.model_patch == ""

    # Case D: Normal completed function call -> tool execution succeeds
    repo_d = tmp_path / "repo_d"
    _init_buggy_git_repo(repo_d)
    calls_d = {"n": 0}

    def create_d(**kwargs):
        calls_d["n"] += 1
        if calls_d["n"] == 1:
            return SimpleNamespace(
                status="completed",
                incomplete_details=None,
                output=[
                    SimpleNamespace(
                        type="function_call",
                        call_id="call_ok_1",
                        name="edit_file",
                        arguments='{"path": "calc.py", "old_text": "return a - b  # bug", "new_text": "return a + b"}',
                    )
                ],
                output_text="",
                usage=SimpleNamespace(input_tokens=150, output_tokens=40),
            )
        return SimpleNamespace(
            status="completed",
            incomplete_details=None,
            output=[],
            output_text="Done.",
            usage=SimpleNamespace(input_tokens=200, output_tokens=15),
        )

    client_d = _make_fake_ollama(None)
    client_d.client = SimpleNamespace(responses=SimpleNamespace(create=create_d))
    res_d = PilotRunner(
        llm_client=client_d,
        strategy=build_strategy("tracegc"),
        max_steps=5,
    ).run_task("trunc__d", "Fix add()", repo_dir=repo_d)
    assert res_d.incomplete_trace is False
    assert "+    return a + b" in res_d.model_patch


def test_ollama_summarize_rejects_incomplete_and_falls_back():
    """Verify OllamaResponsesClient.summarize() accepts completed, rejects incomplete/truncated, falls back safely, and leaves OpenAI unchanged."""
    import pytest
    from benchmarks.swebench_pilot.llm import (
        OLLAMA_BASE_URL,
        OllamaResponsesClient,
        OpenAIResponsesClient,
    )

    def _make_ollama(raw_resp: Any) -> OllamaResponsesClient:
        c = OllamaResponsesClient.__new__(OllamaResponsesClient)
        c.provider = "ollama"
        c.is_local = True
        c.model = "qwen3.5:4b"
        c.base_url = OLLAMA_BASE_URL
        c.reasoning_effort = None
        c.client = SimpleNamespace(responses=SimpleNamespace(create=lambda **kwargs: raw_resp))
        return c

    # 1. Completed summary is accepted with preserved usage and $0.00 cost
    ok_resp = SimpleNamespace(
        status="completed",
        incomplete_details=None,
        output_text="Concise summary.",
        usage=SimpleNamespace(input_tokens=250, output_tokens=40),
    )
    ok_res = _make_ollama(ok_resp).summarize("step 1\nstep 2")
    assert ok_res.text == "Concise summary."
    assert ok_res.input_tokens == 250
    assert ok_res.output_tokens == 40
    assert ok_res.cost_usd == 0.0

    # 2. Incomplete status is rejected with descriptive error
    inc_resp = SimpleNamespace(
        status="incomplete",
        incomplete_details=None,
        output_text="Partial...",
        usage=SimpleNamespace(input_tokens=250, output_tokens=128),
    )
    with pytest.raises(RuntimeError, match="Ollama summarization incomplete"):
        _make_ollama(inc_resp).summarize("step 1\nstep 2")

    # 3. Truncated summary (incomplete_details != None) is rejected and strategy falls back to original context
    trunc_resp = SimpleNamespace(
        status="completed",
        incomplete_details={"reason": "max_output_tokens"},
        output_text="Truncated...",
        usage=SimpleNamespace(input_tokens=250, output_tokens=128),
    )
    ollama_trunc = _make_ollama(trunc_resp)
    strat = build_strategy(
        "llm_summarization",
        summarizer_fn=ollama_trunc.summarize,
        trigger_messages=1,
        keep_recent=1,
    )
    messages = [
        {"role": "user", "content": "Fix bug"},
        {"role": "assistant", "content": "Read file"},
        {"role": "assistant", "content": "Run test"},
    ]
    prep = strat.prepare(messages, [])
    assert prep.metrics.failed is True
    assert "incomplete" in (prep.metrics.error or "")
    assert prep.messages == messages

    # 3b. Completed but empty/whitespace-only summary is rejected and triggers fallback
    empty_resp = SimpleNamespace(
        status="completed",
        incomplete_details=None,
        output_text="   \n\t ",
        usage=SimpleNamespace(input_tokens=250, output_tokens=0),
    )
    strat_empty = build_strategy(
        "llm_summarization",
        summarizer_fn=_make_ollama(empty_resp).summarize,
        trigger_messages=1,
        keep_recent=1,
    )
    prep_empty = strat_empty.prepare(messages, [])
    assert prep_empty.metrics.failed is True
    assert "empty completed response" in (prep_empty.metrics.error or "")
    assert prep_empty.messages == messages

    # 4. OpenAI summarization behaviour remains unchanged
    oai = OpenAIResponsesClient.__new__(OpenAIResponsesClient)
    oai.provider = "openai"
    oai.is_local = False
    oai.model = "gpt-6.2-sol"
    oai.reasoning_effort = "medium"
    oai.client = SimpleNamespace(
        responses=SimpleNamespace(
            create=lambda **kwargs: SimpleNamespace(
                status="completed",
                incomplete_details=None,
                output_text="OpenAI summary.",
                usage=SimpleNamespace(input_tokens=1000, output_tokens=100),
            )
        )
    )
    oai_res = oai.summarize("step 1")
    assert oai_res.text == "OpenAI summary."
    assert oai_res.cost_usd > 0.0


def test_extract_git_diff_excludes_pyc_and_pytest_cache_and_keeps_py_changes(tmp_path: Path):
    import subprocess
    from benchmarks.swebench_pilot.dev_tasks.create_dev_repo import create_repo
    from benchmarks.swebench_pilot.tools import RepoToolset

    repo = tmp_path / "dev_repo"
    create_repo(repo)
    assert (repo / ".gitignore").exists()
    gitignore_text = (repo / ".gitignore").read_text(encoding="utf-8")
    assert "__pycache__/" in gitignore_text
    assert "*.py[cod]" in gitignore_text
    assert ".pytest_cache/" in gitignore_text

    # Commit an extra .py file so we can test deletion cleanly
    obsolete = repo / "obsolete.py"
    obsolete.write_text("X = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "obsolete.py"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "add obsolete"], cwd=repo, check=True, capture_output=True)

    # Create cache artifacts (both untracked and force-staged to test extract_git_diff directly)
    pycache_dir = repo / "__pycache__"
    pycache_dir.mkdir(parents=True, exist_ok=True)
    (pycache_dir / "mod.cpython-311.pyc").write_bytes(b"\x00\x01\x02pyc")
    pytest_cache_dir = repo / ".pytest_cache"
    pytest_cache_dir.mkdir(parents=True, exist_ok=True)
    (pytest_cache_dir / "README.md").write_text("cache", encoding="utf-8")
    (repo / "stray.pyc").write_bytes(b"pyc")
    subprocess.run(
        ["git", "add", "-f", "__pycache__/mod.cpython-311.pyc", ".pytest_cache/README.md", "stray.pyc"],
        cwd=repo,
        check=True,
        capture_output=True,
    )

    # Real .py changes: modify, create, delete
    target_py = next(p for p in repo.rglob("*.py") if p.name not in {"__init__.py", "obsolete.py"})
    target_py_rel = target_py.relative_to(repo).as_posix()
    target_py.write_text(target_py.read_text(encoding="utf-8") + "\n# modified\n", encoding="utf-8")
    (repo / "new_helper.py").write_text("def helper():\n    return 42\n", encoding="utf-8")
    obsolete.unlink()

    toolset = RepoToolset(repo_dir=repo, sandbox_mode="host_sanitized")
    patch = toolset.extract_git_diff()

    assert target_py_rel in patch
    assert "new_helper.py" in patch
    assert "obsolete.py" in patch
    assert "__pycache__" not in patch
    assert ".pyc" not in patch
    assert ".pytest_cache" not in patch


def test_trace_json_persisted_chronologically_and_without_secrets(tmp_path: Path, monkeypatch):
    from benchmarks.swebench_pilot.dev_tasks.create_dev_repo import create_repo
    from benchmarks.swebench_pilot.llm import LLMResponse, ToolCallRequest
    from benchmarks.swebench_pilot.runner import PilotRunner
    from benchmarks.swebench_pilot.strategies import build_strategy

    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-do-not-leak")
    repo = tmp_path / "dev_repo"
    create_repo(repo)
    target_py_rel = next(p for p in repo.rglob("*.py") if p.name != "__init__.py").relative_to(repo).as_posix()
    trace_path = tmp_path / "out" / "trace.json"

    class _TwoStepClient:
        provider = "ollama"
        model = "qwen3.5:4b"
        reasoning_effort = None
        is_local = True

        def __init__(self):
            self.calls = 0

        def generate(self, instructions, messages, tools, max_output_tokens=4096):
            self.calls += 1
            if self.calls == 1:
                return LLMResponse(
                    text="Let me inspect the file.",
                    tool_calls=[
                        ToolCallRequest(
                            call_id="call_1",
                            name="read_file",
                            arguments={"path": target_py_rel, "start_line": 1, "end_line": 10},
                        )
                    ],
                    input_tokens=100,
                    output_tokens=20,
                    status="completed",
                )
            return LLMResponse(
                text="Inspection complete.",
                tool_calls=[],
                input_tokens=150,
                output_tokens=15,
                status="completed",
            )

    runner = PilotRunner(
        strategy=build_strategy("full_history"),
        llm_client=_TwoStepClient(),
        max_steps=5,
        sandbox_mode="host_sanitized",
    )
    res = runner.run_task(
        instance_id="dev__ledger-001",
        problem_statement="Inspect repo file",
        repo_dir=repo,
        trace_output_path=trace_path,
    )

    assert res.stop_reason == "completed"
    assert trace_path.exists()
    raw = trace_path.read_text(encoding="utf-8")
    assert "sk-secret-do-not-leak" not in raw
    data = json.loads(raw)
    assert data["provider"] == "ollama"
    assert data["model"] == "qwen3.5:4b"
    assert data["stop_reason"] == "completed"
    assert len(data["trace_steps"]) == 2
    assert data["trace_steps"][0]["step"] == 1
    assert data["trace_steps"][0]["assistant_text"] == "Let me inspect the file."
    assert data["trace_steps"][0]["tool_calls"][0]["name"] == "read_file"
    assert len(data["trace_steps"][0]["tool_results"]) == 1
    assert data["trace_steps"][1]["step"] == 2
    assert data["trace_steps"][1]["assistant_text"] == "Inspection complete."
    assert len(data["messages"]) >= 4
    assert len(data["events"]) >= 1


def test_trace_json_written_atomically_on_mid_run_failure(tmp_path: Path):
    import pytest
    from benchmarks.swebench_pilot.dev_tasks.create_dev_repo import create_repo
    from benchmarks.swebench_pilot.llm import LLMResponse, ToolCallRequest
    from benchmarks.swebench_pilot.runner import PilotRunner
    from benchmarks.swebench_pilot.strategies import build_strategy

    repo = tmp_path / "dev_repo"
    create_repo(repo)
    target_py_rel = next(p for p in repo.rglob("*.py") if p.name != "__init__.py").relative_to(repo).as_posix()
    out_dir = tmp_path / "out"
    trace_path = out_dir / "trace.json"

    class _CrashingClient:
        provider = "ollama"
        model = "qwen3.5:4b"
        reasoning_effort = None
        is_local = True

        def __init__(self):
            self.calls = 0

        def generate(self, instructions, messages, tools, max_output_tokens=4096):
            self.calls += 1
            if self.calls == 1:
                return LLMResponse(
                    text="Reading file before crash.",
                    tool_calls=[
                        ToolCallRequest(
                            call_id="call_1",
                            name="read_file",
                            arguments={"path": target_py_rel, "start_line": 1, "end_line": 5},
                        )
                    ],
                    input_tokens=80,
                    output_tokens=15,
                    status="completed",
                )
            raise RuntimeError("simulated mid-run crash")

    runner = PilotRunner(
        strategy=build_strategy("full_history"),
        llm_client=_CrashingClient(),
        max_steps=5,
        sandbox_mode="host_sanitized",
    )
    with pytest.raises(RuntimeError, match="simulated mid-run crash"):
        runner.run_task(
            instance_id="dev__ledger-001",
            problem_statement="Fix bug",
            repo_dir=repo,
            trace_output_path=trace_path,
        )

    assert trace_path.exists()
    assert list(out_dir.glob("*.tmp")) == []
    data = json.loads(trace_path.read_text(encoding="utf-8"))
    assert data["incomplete_trace"] is True
    assert data["stop_reason"] == "error: RuntimeError"
    assert "simulated mid-run crash" in (data["incomplete_reason"] or "")
    assert len(data["trace_steps"]) == 1
    assert data["trace_steps"][0]["tool_calls"][0]["name"] == "read_file"
    assert len(data["trace_steps"][0]["tool_results"]) == 1


def test_read_file_defaults_eof_and_range_validation(tmp_path: Path):
    from benchmarks.swebench_pilot.tools import RepoToolset, get_tool_schemas

    schemas = {s["name"]: s for s in get_tool_schemas()}
    assert schemas["read_file"]["parameters"]["required"] == ["path"]

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "sample.py").write_text("\n".join(f"line_{i}" for i in range(1, 11)), encoding="utf-8")
    (repo / "empty.py").write_text("", encoding="utf-8")
    toolset = RepoToolset(repo_dir=repo, sandbox_mode="host_sanitized")

    # 1. Omitted start_line and end_line -> defaults to 1..200 and reports EOF
    full_out = toolset.execute("read_file", {"path": "sample.py"})
    assert "1: line_1" in full_out
    assert "10: line_10" in full_out
    assert "[EOF: sample.py has 10 total lines]" in full_out

    # 2. Omitted start_line with explicit end_line -> defaults start_line=1
    head_out = toolset.execute("read_file", {"path": "sample.py", "end_line": 3})
    assert "1: line_1" in head_out
    assert "3: line_3" in head_out
    assert "[Showing lines 1-3 of 10 in sample.py]" in head_out

    # 3. Both start_line and end_line supplied
    mid_out = toolset.execute("read_file", {"path": "sample.py", "start_line": 4, "end_line": 6})
    assert "4: line_4" in mid_out
    assert "6: line_6" in mid_out
    assert "[Showing lines 4-6 of 10 in sample.py]" in mid_out

    # 4. Out-of-range request past EOF -> informative message
    eof_out = toolset.execute("read_file", {"path": "sample.py", "start_line": 30, "end_line": 80})
    assert "End of file" in eof_out
    assert "10 lines (1-10)" in eof_out
    assert "past EOF" in eof_out

    # 5. Empty file -> informative message
    empty_out = toolset.execute("read_file", {"path": "empty.py"})
    assert "empty (0 lines)" in empty_out

    # 6. Invalid line ranges -> informative ERROR without crashing
    bad_start = toolset.execute("read_file", {"path": "sample.py", "start_line": 0, "end_line": 5})
    assert bad_start.startswith("ERROR:")
    bad_order = toolset.execute("read_file", {"path": "sample.py", "start_line": 8, "end_line": 3})
    assert bad_order.startswith("ERROR:")
