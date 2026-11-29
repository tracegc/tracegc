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
    """Verify $2/1M uncached, $0.10/1M cached, $2.50/1M cache write, and $10/1M output."""
    # 1,000,000 total input = 500k uncached + 400k cached + 100k cache_write; 200k output
    cost = compute_cost_usd(
        input_tokens=1_000_000,
        output_tokens=200_000,
        cached_tokens=400_000,
        cache_write_tokens=100_000,
    )
    # 0.5*2.0 + 0.4*0.10 + 0.1*2.50 + 0.2*10.0 = 1.0 + 0.04 + 0.25 + 2.0 = 3.29
    assert abs(cost - 3.29) < 1e-9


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
        def generate(self, instructions, messages, tools):
            resp = super().generate(instructions, messages, tools)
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
