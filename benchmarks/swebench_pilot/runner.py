"""LangGraph coding-agent runner and telemetry collector for the SWE-bench pilot."""

from __future__ import annotations

import inspect
import json
import os
import statistics
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from .llm import (
    MODEL_NAME,
    REASONING_EFFORT,
    ResponsesClient,
    compute_cost_usd,
    worst_case_rates,
)
from .strategies import CompactionStepMetrics, ContextStrategy, count_messages_tokens, count_tokens
from .tools import RepoToolset, SandboxMode, get_tool_schemas

PROMPT_VERSION = "v1.0"
DEFAULT_MAX_OUTPUT_TOKENS = 4096
SYSTEM_PROMPT = (
    "You are a Python software engineer fixing a bug in a local repository. "
    "Use the provided tools to list files, run the test suite early to locate failures, "
    "inspect all relevant source and test files (avoid re-reading ranges already shown or past EOF), "
    "apply a minimal fix, and verify all tests pass before finishing."
)


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(ordered) - 1)
    if f == c:
        return ordered[f]
    return ordered[f] + (ordered[c] - ordered[f]) * (k - f)


def _get_repo_head_sha(repo_dir: Path) -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            timeout=5,
        )
        return proc.stdout.strip() if proc.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


class AgentState(TypedDict):
    messages: List[Dict[str, Any]]
    step_count: int
    pending_tool_calls: List[Dict[str, Any]]
    done: bool
    incomplete: bool
    budget_exceeded: bool


@dataclass
class SessionResult:
    instance_id: str
    strategy: str
    is_ablation: bool
    run_index: int
    model_patch: str
    final_response: str
    steps: int
    total_time_s: float
    total_input_tokens: int
    total_output_tokens: int
    total_cached_tokens: int
    total_cache_write_tokens: int
    api_cost_usd: float
    summarization_cost_usd: float
    budget_overrun_usd: float
    failed_compactions: int
    incomplete_trace: bool
    budget_exceeded: bool
    token_counter_source: str
    incomplete_reason: Optional[str] = None
    test_passed: Optional[bool] = None
    sandbox_mode: str = "host_sanitized"
    repo_git_sha: str = "unknown"
    prompt_version: str = PROMPT_VERSION
    provider: str = "openai"
    model: str = MODEL_NAME
    reasoning_effort: Optional[str] = REASONING_EFFORT
    compaction_steps: List[CompactionStepMetrics] = field(default_factory=list)
    stop_reason: str = "completed"
    trace_steps: List[Dict[str, Any]] = field(default_factory=list)
    messages: List[Dict[str, Any]] = field(default_factory=list)
    events: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def median_compaction_ms(self) -> float:
        latencies = [s.compaction_latency_ms for s in self.compaction_steps]
        return statistics.median(latencies) if latencies else 0.0

    @property
    def p95_compaction_ms(self) -> float:
        latencies = [s.compaction_latency_ms for s in self.compaction_steps]
        return _percentile(latencies, 95.0)

    @property
    def median_token_count_ms(self) -> float:
        latencies = [s.token_count_latency_ms for s in self.compaction_steps]
        return statistics.median(latencies) if latencies else 0.0

    @property
    def p95_token_count_ms(self) -> float:
        latencies = [s.token_count_latency_ms for s in self.compaction_steps]
        return _percentile(latencies, 95.0)

    @property
    def median_summarization_ms(self) -> float:
        latencies = [s.summarization_latency_ms for s in self.compaction_steps if s.summarization_latency_ms > 0]
        return statistics.median(latencies) if latencies else 0.0

    @property
    def p95_summarization_ms(self) -> float:
        latencies = [s.summarization_latency_ms for s in self.compaction_steps if s.summarization_latency_ms > 0]
        return _percentile(latencies, 95.0)

    @property
    def median_summarization_token_count_ms(self) -> float:
        latencies = [
            s.summarization_token_count_latency_ms
            for s in self.compaction_steps
            if s.summarization_token_count_latency_ms > 0
        ]
        return statistics.median(latencies) if latencies else 0.0

    @property
    def p95_summarization_token_count_ms(self) -> float:
        latencies = [
            s.summarization_token_count_latency_ms
            for s in self.compaction_steps
            if s.summarization_token_count_latency_ms > 0
        ]
        return _percentile(latencies, 95.0)

    @property
    def avg_reduction_pct(self) -> float:
        if not self.compaction_steps:
            return 0.0
        before = sum(s.tokens_before for s in self.compaction_steps)
        after = sum(s.tokens_after for s in self.compaction_steps)
        if before <= 0:
            return 0.0
        return ((before - after) / before) * 100.0

    def to_prediction_record(self, model_name: Optional[str] = None) -> Dict[str, Any]:
        """Format for official SWE-bench predictions.jsonl evaluation."""
        m = model_name or self.model
        return {
            "instance_id": self.instance_id,
            "model_name_or_path": f"{m}__{self.strategy}__run{self.run_index}",
            "model_patch": self.model_patch,
        }

    def to_telemetry_record(self) -> Dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "strategy": self.strategy,
            "is_ablation": self.is_ablation,
            "run_index": self.run_index,
            "provider": self.provider,
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "cache_retention_policy": "none_local" if self.provider == "ollama" else "provider_default",
            "prompt_version": self.prompt_version,
            "repo_git_sha": self.repo_git_sha,
            "sandbox_mode": self.sandbox_mode,
            "token_counter_source": self.token_counter_source,
            "steps": self.steps,
            "total_time_s": round(self.total_time_s, 4),
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_cached_tokens": self.total_cached_tokens,
            "total_cache_write_tokens": self.total_cache_write_tokens,
            "api_cost_usd": round(self.api_cost_usd, 6),
            "summarization_cost_usd": round(self.summarization_cost_usd, 6),
            "budget_overrun_usd": round(self.budget_overrun_usd, 6),
            "avg_reduction_pct": round(self.avg_reduction_pct, 2),
            "median_compaction_ms": round(self.median_compaction_ms, 4),
            "p95_compaction_ms": round(self.p95_compaction_ms, 4),
            "median_token_count_ms": round(self.median_token_count_ms, 4),
            "p95_token_count_ms": round(self.p95_token_count_ms, 4),
            "median_summarization_ms": round(self.median_summarization_ms, 4),
            "p95_summarization_ms": round(self.p95_summarization_ms, 4),
            "median_summarization_token_count_ms": round(self.median_summarization_token_count_ms, 4),
            "p95_summarization_token_count_ms": round(self.p95_summarization_token_count_ms, 4),
            "failed_compactions": self.failed_compactions,
            "incomplete_trace": self.incomplete_trace,
            "incomplete_reason": self.incomplete_reason,
            "budget_exceeded": self.budget_exceeded,
            "test_passed": self.test_passed,
            "has_patch": bool(self.model_patch.strip()),
        }


def write_prediction_jsonl(results: List[SessionResult], output_path: str | Path) -> Path:
    """Write SWE-bench predictions.jsonl."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for res in results:
            f.write(json.dumps(res.to_prediction_record()) + "\n")
    return out


def write_trace_json(result: SessionResult, output_path: str | Path) -> Path:
    """Atomically write a chronological execution trace JSON file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "instance_id": result.instance_id,
        "strategy": result.strategy,
        "is_ablation": result.is_ablation,
        "run_index": result.run_index,
        "provider": result.provider,
        "model": result.model,
        "reasoning_effort": result.reasoning_effort,
        "sandbox_mode": result.sandbox_mode,
        "repo_git_sha": result.repo_git_sha,
        "prompt_version": result.prompt_version,
        "stop_reason": result.stop_reason,
        "incomplete_trace": result.incomplete_trace,
        "incomplete_reason": result.incomplete_reason,
        "budget_exceeded": result.budget_exceeded,
        "test_passed": result.test_passed,
        "steps": result.steps,
        "total_time_s": round(result.total_time_s, 4),
        "total_input_tokens": result.total_input_tokens,
        "total_output_tokens": result.total_output_tokens,
        "api_cost_usd": round(result.api_cost_usd, 6),
        "final_response": result.final_response,
        "trace_steps": result.trace_steps,
        "messages": result.messages,
        "events": result.events,
    }
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=out.parent,
            prefix=f".{out.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            json.dump(payload, tmp, indent=2, default=str)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, out)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return out


class PilotRunner:
    """Runs a LangGraph ReAct coding agent with a chosen context-management strategy."""

    def __init__(
        self,
        llm_client: ResponsesClient,
        strategy: ContextStrategy,
        max_steps: int = 20,
        max_cost_usd: Optional[float] = None,
        default_max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        command_timeout: int = 30,
        sandbox_mode: SandboxMode = "host_sanitized",
        docker_image: str = "python:3.12-slim",
    ) -> None:
        self.llm_client = llm_client
        self.strategy = strategy
        self.max_steps = max_steps
        self.max_cost_usd = max_cost_usd
        self.default_max_output_tokens = default_max_output_tokens
        self.command_timeout = command_timeout
        self.sandbox_mode: SandboxMode = sandbox_mode
        self.docker_image = docker_image

    def run_task(
        self,
        instance_id: str,
        problem_statement: str,
        repo_dir: str | Path,
        run_index: int = 1,
        verification_command: Optional[str] = None,
        trace_output_path: Optional[str | Path] = None,
    ) -> SessionResult:
        t_start = time.perf_counter()
        repo_path = Path(repo_dir).resolve()
        repo_sha = _get_repo_head_sha(repo_path)
        toolset = RepoToolset(
            repo_dir=repo_path,
            command_timeout=self.command_timeout,
            sandbox_mode=self.sandbox_mode,
            docker_image=self.docker_image,
        )
        toolset.record_initial_requirement(problem_statement)
        tool_schemas = get_tool_schemas(include_receipt_tool=self.strategy.enable_receipt_tool)

        compaction_steps: List[CompactionStepMetrics] = []
        total_in = 0
        total_out = 0
        total_cached = 0
        total_cache_write = 0
        total_cost = 0.0
        summarization_cost = 0.0
        failed_compactions = 0
        final_text = ""
        incomplete_reason: Optional[str] = None
        stop_reason = "completed"
        trace_steps: List[Dict[str, Any]] = []
        latest_messages: List[Dict[str, Any]] = [{"role": "user", "content": problem_statement}]
        latest_step_count = 0
        count_fn = getattr(self.llm_client, "count_input_tokens", None)
        provider = getattr(self.llm_client, "provider", "openai")
        model = getattr(self.llm_client, "model", MODEL_NAME)
        reasoning_effort = getattr(self.llm_client, "reasoning_effort", REASONING_EFFORT)
        is_local = bool(getattr(self.llm_client, "is_local", False))
        effective_max_cost_usd = None if is_local else self.max_cost_usd
        token_counter_source = "openai_api" if callable(count_fn) else "tiktoken_conservative"

        def agent_node(state: AgentState) -> Dict[str, Any]:
            nonlocal total_in, total_out, total_cached, total_cache_write
            nonlocal total_cost, summarization_cost, failed_compactions, final_text
            nonlocal token_counter_source, incomplete_reason, stop_reason
            nonlocal latest_messages, latest_step_count

            latest_messages = list(state["messages"])
            latest_step_count = state["step_count"]

            if state["step_count"] >= self.max_steps:
                stop_reason = "step_limit"
                incomplete_reason = incomplete_reason or "max_steps_reached"
                return {"done": True, "incomplete": True, "pending_tool_calls": []}

            if effective_max_cost_usd is not None and total_cost >= effective_max_cost_usd:
                stop_reason = "budget_exceeded"
                incomplete_reason = incomplete_reason or "budget_exceeded"
                return {
                    "done": True,
                    "incomplete": True,
                    "budget_exceeded": True,
                    "pending_tool_calls": [],
                }

            budget_remaining = (
                (effective_max_cost_usd - total_cost)
                if effective_max_cost_usd is not None
                else None
            )
            sum_counter = getattr(self.llm_client, "count_summarization_tokens", None)
            prep_sig = inspect.signature(self.strategy.prepare)
            if "budget_remaining_usd" in prep_sig.parameters:
                prepared = self.strategy.prepare(
                    state["messages"],
                    toolset.events,
                    budget_remaining_usd=budget_remaining,
                    default_max_output_tokens=min(1024, self.default_max_output_tokens),
                    summarizer_token_counter=sum_counter if callable(sum_counter) else None,
                )
            else:
                prepared = self.strategy.prepare(state["messages"], toolset.events)
            metrics = prepared.metrics

            # Preflight exact token counting via OpenAI Token Counting API (timed separately)
            if callable(count_fn):
                tc_t0 = time.perf_counter()
                try:
                    metrics.tokens_before = int(
                        count_fn(
                            instructions=SYSTEM_PROMPT,
                            messages=state["messages"],
                            tools=tool_schemas,
                        )
                    )
                    metrics.tokens_after = int(
                        count_fn(
                            instructions=SYSTEM_PROMPT,
                            messages=prepared.messages,
                            tools=tool_schemas,
                        )
                    )
                    metrics.token_counter_source = "openai_api"
                    token_counter_source = "openai_api"
                except Exception:
                    metrics.token_counter_source = "api_failed"
                    token_counter_source = "api_failed"
                    metrics.token_count_latency_ms = (time.perf_counter() - tc_t0) * 1000.0
                    compaction_steps.append(metrics)
                    if effective_max_cost_usd is not None:
                        # Refuse request under strict budget when exact preflight count fails
                        return {
                            "done": True,
                            "incomplete": True,
                            "budget_exceeded": True,
                            "pending_tool_calls": [],
                        }
                metrics.token_count_latency_ms = (time.perf_counter() - tc_t0) * 1000.0
            else:
                # Conservative offline fallback including instructions + tool schemas + framing margin
                overhead_tokens = count_tokens(SYSTEM_PROMPT) + count_tokens(json.dumps(tool_schemas))
                metrics.tokens_before = int(
                    (count_messages_tokens(state["messages"]) + overhead_tokens) * 1.25
                ) + 64 * len(state["messages"])
                metrics.tokens_after = int(
                    (count_messages_tokens(prepared.messages) + overhead_tokens) * 1.25
                ) + 64 * len(prepared.messages)
                metrics.token_counter_source = "tiktoken_conservative"
                token_counter_source = "tiktoken_conservative"

            compaction_steps.append(metrics)
            if metrics.failed:
                failed_compactions += 1
            if prepared.graph is not None:
                toolset.active_graph = prepared.graph

            # Include extra summarization call tokens and cost (e.g. llm_summarization)
            if metrics.extra_input_tokens or metrics.extra_output_tokens or metrics.extra_cost_usd:
                total_in += metrics.extra_input_tokens
                total_out += metrics.extra_output_tokens
                total_cached += metrics.extra_cached_tokens
                total_cache_write += metrics.extra_cache_write_tokens
                if not is_local:
                    extra_cost = (
                        metrics.extra_cost_usd
                        if metrics.extra_cost_usd > 0
                        else compute_cost_usd(
                            metrics.extra_input_tokens,
                            metrics.extra_output_tokens,
                            metrics.extra_cached_tokens,
                            metrics.extra_cache_write_tokens,
                        )
                    )
                    summarization_cost += extra_cost
                    total_cost += extra_cost

            if metrics.budget_refused:
                return {
                    "done": True,
                    "incomplete": True,
                    "budget_exceeded": True,
                    "pending_tool_calls": [],
                }

            # Budget reservation before issuing the LLM request (long-context + cache-write aware)
            max_out_tokens: Optional[int] = self.default_max_output_tokens
            if effective_max_cost_usd is not None:
                remaining = effective_max_cost_usd - total_cost
                worst_in_rate, worst_out_rate = worst_case_rates(metrics.tokens_after)
                worst_input_cost = (metrics.tokens_after / 1_000_000.0) * worst_in_rate
                if remaining <= worst_input_cost:
                    return {
                        "done": True,
                        "incomplete": True,
                        "budget_exceeded": True,
                        "pending_tool_calls": [],
                    }
                affordable_out = int(((remaining - worst_input_cost) / worst_out_rate) * 1_000_000)
                if affordable_out < 1:
                    return {
                        "done": True,
                        "incomplete": True,
                        "budget_exceeded": True,
                        "pending_tool_calls": [],
                    }
                max_out_tokens = min(self.default_max_output_tokens, affordable_out)

            resp = self.llm_client.generate(
                instructions=SYSTEM_PROMPT,
                messages=prepared.messages,
                tools=tool_schemas,
                max_output_tokens=max_out_tokens,
            )
            total_in += resp.input_tokens
            total_out += resp.output_tokens
            total_cached += resp.cached_tokens
            total_cache_write += resp.cache_write_tokens
            if not is_local:
                total_cost += compute_cost_usd(
                    resp.input_tokens,
                    resp.output_tokens,
                    resp.cached_tokens,
                    resp.cache_write_tokens,
                )

            # Record assistant narrative/decision in TraceGC event history
            if resp.text and resp.text.strip():
                toolset.record_decision(resp.text)

            resp_status = getattr(resp, "status", "completed")
            resp_incomplete_details = getattr(resp, "incomplete_details", None)
            resp_parse_error = getattr(resp, "parse_error", None)
            resp_truncated = (
                resp_status != "completed"
                or resp_incomplete_details is not None
                or resp_parse_error is not None
            )
            budget_hit = effective_max_cost_usd is not None and total_cost >= effective_max_cost_usd
            stop_turn = budget_hit or resp_truncated

            step_num = state["step_count"] + 1
            step_record: Dict[str, Any] = {
                "step": step_num,
                "timestamp_ms": int(time.time() * 1000),
                "elapsed_s": round(time.perf_counter() - t_start, 4),
                "assistant_text": resp.text,
                "status": resp_status,
                "incomplete_details": resp_incomplete_details,
                "parse_error": resp_parse_error,
                "tool_calls": [
                    {"call_id": tc.call_id, "name": tc.name, "arguments": tc.arguments}
                    for tc in resp.tool_calls
                ],
                "tool_results": [],
                "stopped_before_tools": bool(stop_turn),
            }
            trace_steps.append(step_record)
            latest_step_count = step_num

            if stop_turn:
                if resp_parse_error:
                    incomplete_reason = resp_parse_error
                    stop_reason = "parse_error"
                elif resp_truncated:
                    incomplete_reason = (
                        f"status={resp_status}, incomplete_details={resp_incomplete_details}"
                    )
                    stop_reason = "truncated_response"
                elif budget_hit:
                    incomplete_reason = "budget_exceeded"
                    stop_reason = "budget_exceeded"

                # Do not schedule partial/invalid tool calls or pollute conversation history
                assistant_msg = {
                    "role": "assistant",
                    "content": resp.text,
                }
                new_messages = state["messages"] + [assistant_msg]
                latest_messages = new_messages
                return {
                    "messages": new_messages,
                    "step_count": step_num,
                    "pending_tool_calls": [],
                    "done": True,
                    "incomplete": True,
                    "budget_exceeded": budget_hit,
                }

            pending = [
                {"call_id": tc.call_id, "name": tc.name, "arguments": tc.arguments}
                for tc in resp.tool_calls
            ]
            assistant_msg: Dict[str, Any] = {
                "role": "assistant",
                "content": resp.text,
            }
            if pending:
                assistant_msg["tool_calls"] = pending
            else:
                final_text = resp.text

            new_messages = state["messages"] + [assistant_msg]
            latest_messages = new_messages
            return {
                "messages": new_messages,
                "step_count": step_num,
                "pending_tool_calls": pending,
                "done": not bool(pending),
                "incomplete": False,
                "budget_exceeded": False,
            }

        def tools_node(state: AgentState) -> Dict[str, Any]:
            nonlocal latest_messages
            tool_messages: List[Dict[str, Any]] = []
            for tc in state["pending_tool_calls"]:
                output = toolset.execute(tc["name"], tc["arguments"])
                tool_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["call_id"],
                        "content": output,
                    }
                )
                if trace_steps:
                    trace_steps[-1]["tool_results"].append(
                        {
                            "call_id": tc["call_id"],
                            "name": tc["name"],
                            "arguments": tc["arguments"],
                            "output": output,
                            "timestamp_ms": int(time.time() * 1000),
                        }
                    )
            new_messages = state["messages"] + tool_messages
            latest_messages = new_messages
            return {
                "messages": new_messages,
                "pending_tool_calls": [],
            }

        def route_after_agent(state: AgentState) -> str:
            if state["done"] or not state["pending_tool_calls"]:
                return END
            return "tools"

        graph = StateGraph(AgentState)
        graph.add_node("agent", agent_node)
        graph.add_node("tools", tools_node)
        graph.add_edge(START, "agent")
        graph.add_conditional_edges("agent", route_after_agent, {"tools": "tools", END: END})
        graph.add_edge("tools", "agent")
        compiled = graph.compile()

        initial_state: AgentState = {
            "messages": [{"role": "user", "content": problem_statement}],
            "step_count": 0,
            "pending_tool_calls": [],
            "done": False,
            "incomplete": False,
            "budget_exceeded": False,
        }
        test_passed: Optional[bool] = None
        final_state: Dict[str, Any] = dict(initial_state)
        run_error: Optional[BaseException] = None
        try:
            toolset.start_sandbox()
            final_state = compiled.invoke(
                initial_state,
                config={"recursion_limit": max(50, self.max_steps * 3)},
            )
            if verification_command:
                test_passed = toolset.run_verification(verification_command)
        except Exception as exc:
            run_error = exc
            stop_reason = f"error: {type(exc).__name__}"
            incomplete_reason = f"{type(exc).__name__}: {exc}"
            final_state["incomplete"] = True
            final_state["step_count"] = latest_step_count
            final_state["messages"] = latest_messages
        finally:
            toolset.close()

        total_time = time.perf_counter() - t_start
        try:
            patch = toolset.extract_git_diff()
        except Exception:
            patch = ""
        overrun = (
            max(0.0, total_cost - effective_max_cost_usd)
            if effective_max_cost_usd is not None
            else 0.0
        )

        result = SessionResult(
            instance_id=instance_id,
            strategy=self.strategy.name,
            is_ablation=self.strategy.is_ablation,
            run_index=run_index,
            model_patch=patch,
            final_response=final_text,
            steps=final_state["step_count"],
            total_time_s=total_time,
            total_input_tokens=total_in,
            total_output_tokens=total_out,
            total_cached_tokens=total_cached,
            total_cache_write_tokens=total_cache_write,
            api_cost_usd=0.0 if is_local else total_cost,
            summarization_cost_usd=0.0 if is_local else summarization_cost,
            budget_overrun_usd=overrun,
            failed_compactions=failed_compactions,
            incomplete_trace=bool(final_state.get("incomplete", False)),
            incomplete_reason=incomplete_reason,
            budget_exceeded=bool(final_state.get("budget_exceeded", False)),
            token_counter_source=token_counter_source,
            test_passed=test_passed,
            sandbox_mode=self.sandbox_mode,
            repo_git_sha=repo_sha,
            provider=provider,
            model=model,
            reasoning_effort=reasoning_effort,
            compaction_steps=compaction_steps,
            stop_reason=stop_reason,
            trace_steps=trace_steps,
            messages=list(final_state.get("messages", latest_messages)),
            events=list(toolset.events),
        )
        if trace_output_path is not None:
            write_trace_json(result, trace_output_path)
        if run_error is not None:
            raise run_error
        return result
