"""Context-management strategies for the LangGraph SWE-bench Lite pilot.

Primary strategies (identical tool sets):
  - full_history
  - sliding_window
  - llm_summarization
  - tracegc_without_receipts (aliased as "tracegc")

Separate ablation strategy (adds get_receipt tool):
  - tracegc_with_receipts
"""

from __future__ import annotations

import inspect
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol

import tiktoken

from tracegc.compactor import compact_events
from .llm import SUMMARIZER_INSTRUCTIONS, worst_case_rates

STRATEGIES = (
    "full_history",
    "sliding_window",
    "llm_summarization",
    "tracegc_without_receipts",
    "tracegc_with_receipts",
)

_ENCODING = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Estimate tokens using cl100k_base (fallback when API token counter is absent)."""
    if not text:
        return 0
    return len(_ENCODING.encode(text))


def count_messages_tokens(messages: List[Dict[str, Any]]) -> int:
    """Estimate token count across a list of agent turn/message dicts."""
    total = 0
    for msg in messages:
        content = msg.get("content") or ""
        if isinstance(content, str):
            total += count_tokens(content)
        else:
            total += count_tokens(str(content))
        if msg.get("tool_calls"):
            total += count_tokens(str(msg["tool_calls"]))
    return total


@dataclass
class CompactionStepMetrics:
    strategy: str
    tokens_before: int
    tokens_after: int
    compaction_latency_ms: float
    token_count_latency_ms: float = 0.0
    summarization_latency_ms: float = 0.0
    summarization_token_count_latency_ms: float = 0.0
    token_counter_source: str = "tiktoken_estimate"
    failed: bool = False
    budget_refused: bool = False
    error: Optional[str] = None
    pruned_ids: List[str] = field(default_factory=list)
    extra_input_tokens: int = 0
    extra_output_tokens: int = 0
    extra_cached_tokens: int = 0
    extra_cache_write_tokens: int = 0
    extra_cost_usd: float = 0.0

    @property
    def reduction_pct(self) -> float:
        if self.tokens_before <= 0:
            return 0.0
        return ((self.tokens_before - self.tokens_after) / self.tokens_before) * 100.0


@dataclass
class PreparedContext:
    messages: List[Dict[str, Any]]
    metrics: CompactionStepMetrics
    graph: Any = None


class ContextStrategy(Protocol):
    name: str
    enable_receipt_tool: bool
    is_ablation: bool

    def prepare(
        self,
        messages: List[Dict[str, Any]],
        events: List[Dict[str, Any]],
        budget_remaining_usd: Optional[float] = None,
        default_max_output_tokens: int = 1024,
        summarizer_token_counter: Optional[Callable[[str], int]] = None,
    ) -> PreparedContext:
        ...


class FullHistoryStrategy:
    """Reference baseline: passes full message history unmodified."""

    name = "full_history"
    enable_receipt_tool = False
    is_ablation = False

    def prepare(
        self,
        messages: List[Dict[str, Any]],
        events: List[Dict[str, Any]],
        budget_remaining_usd: Optional[float] = None,
        default_max_output_tokens: int = 1024,
        summarizer_token_counter: Optional[Callable[[str], int]] = None,
    ) -> PreparedContext:
        tokens = count_messages_tokens(messages)
        return PreparedContext(
            messages=list(messages),
            metrics=CompactionStepMetrics(
                strategy=self.name,
                tokens_before=tokens,
                tokens_after=tokens,
                compaction_latency_ms=0.0,
            ),
        )


class SlidingWindowStrategy:
    """Keeps system/task prompt plus the most recent turns within a message/token budget.

    Preserves assistant tool-call + tool-result groups so the API never sees
    an orphaned tool output without its preceding call.
    """

    name = "sliding_window"
    enable_receipt_tool = False
    is_ablation = False

    def __init__(self, max_recent_messages: int = 8, max_tokens: int = 12000) -> None:
        self.max_recent_messages = max_recent_messages
        self.max_tokens = max_tokens

    def prepare(
        self,
        messages: List[Dict[str, Any]],
        events: List[Dict[str, Any]],
        budget_remaining_usd: Optional[float] = None,
        default_max_output_tokens: int = 1024,
        summarizer_token_counter: Optional[Callable[[str], int]] = None,
    ) -> PreparedContext:
        t0 = time.perf_counter()
        tokens_before = count_messages_tokens(messages)

        if len(messages) <= 2 + self.max_recent_messages and tokens_before <= self.max_tokens:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return PreparedContext(
                messages=list(messages),
                metrics=CompactionStepMetrics(
                    strategy=self.name,
                    tokens_before=tokens_before,
                    tokens_after=tokens_before,
                    compaction_latency_ms=dt_ms,
                ),
            )

        head = list(messages[:1])
        tail = list(messages[1:])

        while len(tail) > self.max_recent_messages or (
            len(tail) > 2 and count_messages_tokens(head + tail) > self.max_tokens
        ):
            dropped = tail.pop(0)
            if dropped.get("role") == "assistant" and dropped.get("tool_calls"):
                while tail and tail[0].get("role") == "tool":
                    tail.pop(0)

        while tail and tail[0].get("role") == "tool":
            tail.pop(0)

        compacted = head + tail
        tokens_after = count_messages_tokens(compacted)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        return PreparedContext(
            messages=compacted,
            metrics=CompactionStepMetrics(
                strategy=self.name,
                tokens_before=tokens_before,
                tokens_after=tokens_after,
                compaction_latency_ms=dt_ms,
            ),
        )


class LLMSummarizationStrategy:
    """Semantic compression baseline: summarizes older turns when context exceeds threshold.

    Tracks extra summarization API tokens and cost on CompactionStepMetrics.
    """

    name = "llm_summarization"
    enable_receipt_tool = False
    is_ablation = False

    def __init__(
        self,
        summarizer_fn: Callable[[str], Any],
        trigger_messages: int = 10,
        keep_recent: int = 4,
    ) -> None:
        self.summarizer_fn = summarizer_fn
        self.trigger_messages = trigger_messages
        self.keep_recent = keep_recent

    def prepare(
        self,
        messages: List[Dict[str, Any]],
        events: List[Dict[str, Any]],
        budget_remaining_usd: Optional[float] = None,
        default_max_output_tokens: int = 1024,
        summarizer_token_counter: Optional[Callable[[str], int]] = None,
    ) -> PreparedContext:
        t0 = time.perf_counter()
        tokens_before = count_messages_tokens(messages)

        if len(messages) <= self.trigger_messages:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return PreparedContext(
                messages=list(messages),
                metrics=CompactionStepMetrics(
                    strategy=self.name,
                    tokens_before=tokens_before,
                    tokens_after=tokens_before,
                    compaction_latency_ms=dt_ms,
                ),
            )

        head = list(messages[:1])
        split_idx = max(1, len(messages) - self.keep_recent)
        while split_idx > 1 and split_idx < len(messages) and messages[split_idx].get("role") == "tool":
            split_idx -= 1

        older = messages[1:split_idx]
        recent = list(messages[split_idx:])

        if not older:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return PreparedContext(
                messages=list(messages),
                metrics=CompactionStepMetrics(
                    strategy=self.name,
                    tokens_before=tokens_before,
                    tokens_after=tokens_before,
                    compaction_latency_ms=dt_ms,
                ),
            )

        transcript_lines: List[str] = []
        for m in older:
            role = m.get("role", "unknown")
            parts = [f"[{role}]"]
            if m.get("tool_call_id"):
                parts.append(f"(call_id={m['tool_call_id']})")
            if m.get("content"):
                parts.append(str(m["content"]))
            if m.get("tool_calls"):
                calls_str = "; ".join(
                    f"{tc.get('name')}({tc.get('arguments')}) [id={tc.get('call_id')}]"
                    for tc in m["tool_calls"]
                )
                parts.append(f"tool_calls=[{calls_str}]")
            transcript_lines.append(" ".join(parts))
        transcript = "\n".join(transcript_lines)

        extra_in = 0
        extra_out = 0
        extra_cached = 0
        extra_cache_write = 0
        extra_cost = 0.0
        sum_latency_ms = 0.0
        sum_tc_latency_ms = 0.0
        budget_refused = False

        # Pre-flight budget check BEFORE issuing summarization API call
        sum_max_out: Optional[int] = default_max_output_tokens
        if budget_remaining_usd is not None:
            if callable(summarizer_token_counter):
                tc_t0 = time.perf_counter()
                try:
                    sum_in_tokens = int(summarizer_token_counter(transcript))
                    sum_tc_latency_ms = (time.perf_counter() - tc_t0) * 1000.0
                except Exception:
                    sum_tc_latency_ms = (time.perf_counter() - tc_t0) * 1000.0
                    local_dt = max(0.0, ((time.perf_counter() - t0) * 1000.0) - sum_tc_latency_ms)
                    return PreparedContext(
                        messages=list(messages),
                        metrics=CompactionStepMetrics(
                            strategy=self.name,
                            tokens_before=tokens_before,
                            tokens_after=tokens_before,
                            compaction_latency_ms=local_dt,
                            summarization_token_count_latency_ms=sum_tc_latency_ms,
                            failed=True,
                            budget_refused=True,
                            error="Summarization refused: token counter failed under strict budget",
                        ),
                    )
            else:
                sum_in_tokens = int(
                    count_tokens(SUMMARIZER_INSTRUCTIONS + "\n" + transcript) * 1.25
                ) + 64

            worst_in_rate, worst_out_rate = worst_case_rates(sum_in_tokens)
            worst_in_cost = (sum_in_tokens / 1_000_000.0) * worst_in_rate
            if budget_remaining_usd <= worst_in_cost:
                local_dt = max(0.0, ((time.perf_counter() - t0) * 1000.0) - sum_tc_latency_ms)
                return PreparedContext(
                    messages=list(messages),
                    metrics=CompactionStepMetrics(
                        strategy=self.name,
                        tokens_before=tokens_before,
                        tokens_after=tokens_before,
                        compaction_latency_ms=local_dt,
                        summarization_token_count_latency_ms=sum_tc_latency_ms,
                        failed=True,
                        budget_refused=True,
                        error="Budget insufficient for summarization input",
                    ),
                )
            affordable_out = int(((budget_remaining_usd - worst_in_cost) / worst_out_rate) * 1_000_000)
            if affordable_out < 1:
                local_dt = max(0.0, ((time.perf_counter() - t0) * 1000.0) - sum_tc_latency_ms)
                return PreparedContext(
                    messages=list(messages),
                    metrics=CompactionStepMetrics(
                        strategy=self.name,
                        tokens_before=tokens_before,
                        tokens_after=tokens_before,
                        compaction_latency_ms=local_dt,
                        summarization_token_count_latency_ms=sum_tc_latency_ms,
                        failed=True,
                        budget_refused=True,
                        error="Budget insufficient for summarization output",
                    ),
                )
            sum_max_out = min(default_max_output_tokens, affordable_out)

        local_before_api_ms = (time.perf_counter() - t0) * 1000.0
        api_t0 = time.perf_counter()
        try:
            sig = inspect.signature(self.summarizer_fn)
            if "max_output_tokens" in sig.parameters:
                res = self.summarizer_fn(transcript, max_output_tokens=sum_max_out)
            else:
                res = self.summarizer_fn(transcript)
            sum_latency_ms = (time.perf_counter() - api_t0) * 1000.0

            if isinstance(res, str):
                summary_text = res
            else:
                summary_text = getattr(res, "text", str(res))
                extra_in = int(getattr(res, "input_tokens", 0) or 0)
                extra_out = int(getattr(res, "output_tokens", 0) or 0)
                extra_cached = int(getattr(res, "cached_tokens", 0) or 0)
                extra_cache_write = int(getattr(res, "cache_write_tokens", 0) or 0)
                extra_cost = float(getattr(res, "cost_usd", 0.0) or 0.0)
            compacted = (
                head
                + [{"role": "user", "content": f"Summary of earlier execution:\n{summary_text}"}]
                + recent
            )
            failed = False
            err = None
        except Exception as exc:
            sum_latency_ms = (time.perf_counter() - api_t0) * 1000.0
            # Fail safe: preserve full original history rather than silently dropping older turns
            compacted = list(messages)
            failed = True
            err = str(exc)

        tokens_after = count_messages_tokens(compacted)
        total_ms = (time.perf_counter() - t0) * 1000.0
        local_dt_ms = max(0.0, total_ms - sum_latency_ms - sum_tc_latency_ms)

        return PreparedContext(
            messages=compacted,
            metrics=CompactionStepMetrics(
                strategy=self.name,
                tokens_before=tokens_before,
                tokens_after=tokens_after,
                compaction_latency_ms=local_dt_ms,
                summarization_latency_ms=sum_latency_ms,
                summarization_token_count_latency_ms=sum_tc_latency_ms,
                failed=failed,
                budget_refused=budget_refused,
                error=err,
                extra_input_tokens=extra_in,
                extra_output_tokens=extra_out,
                extra_cached_tokens=extra_cached,
                extra_cache_write_tokens=extra_cache_write,
                extra_cost_usd=extra_cost,
            ),
        )


class TraceGCStrategy:
    """TraceGC deterministic graph compaction over structured execution events."""

    def __init__(self, enable_receipt_tool: bool = False, keep_recent_messages: int = 2) -> None:
        self.enable_receipt_tool = enable_receipt_tool
        self.is_ablation = enable_receipt_tool
        self.name = "tracegc_with_receipts" if enable_receipt_tool else "tracegc_without_receipts"
        self.keep_recent_messages = keep_recent_messages

    def prepare(
        self,
        messages: List[Dict[str, Any]],
        events: List[Dict[str, Any]],
        budget_remaining_usd: Optional[float] = None,
        default_max_output_tokens: int = 1024,
        summarizer_token_counter: Optional[Callable[[str], int]] = None,
    ) -> PreparedContext:
        t0 = time.perf_counter()
        tokens_before = count_messages_tokens(messages)

        if not events:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return PreparedContext(
                messages=list(messages),
                metrics=CompactionStepMetrics(
                    strategy=self.name,
                    tokens_before=tokens_before,
                    tokens_after=tokens_before,
                    compaction_latency_ms=dt_ms,
                ),
            )

        try:
            res = compact_events(events)
            compacted_prompt = res["prompt"]
            pruned_ids = list(res["pruned_ids"])
            graph = res["graph"]

            head = list(messages[:1])
            tail_idx = max(1, len(messages) - self.keep_recent_messages)
            while tail_idx < len(messages) and messages[tail_idx].get("role") == "tool":
                tail_idx += 1

            receipt_note = (
                " Use get_receipt(node_id) if you need the full payload for a [RECEIPT ...] stub."
                if self.enable_receipt_tool and pruned_ids
                else ""
            )
            state_msg = {
                "role": "user",
                "content": (
                    f"Compacted execution trace ({len(pruned_ids)} pruned):{receipt_note}\n"
                    f"{compacted_prompt}"
                ),
            }
            compacted_messages = head + [state_msg] + list(messages[tail_idx:])
            tokens_after = count_messages_tokens(compacted_messages)
            dt_ms = (time.perf_counter() - t0) * 1000.0

            return PreparedContext(
                messages=compacted_messages,
                graph=graph,
                metrics=CompactionStepMetrics(
                    strategy=self.name,
                    tokens_before=tokens_before,
                    tokens_after=tokens_after,
                    compaction_latency_ms=dt_ms,
                    pruned_ids=pruned_ids,
                ),
            )
        except Exception as exc:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return PreparedContext(
                messages=list(messages),
                metrics=CompactionStepMetrics(
                    strategy=self.name,
                    tokens_before=tokens_before,
                    tokens_after=tokens_before,
                    compaction_latency_ms=dt_ms,
                    failed=True,
                    error=str(exc),
                ),
            )


def build_strategy(
    name: str,
    summarizer_fn: Optional[Callable[[str], Any]] = None,
    **kwargs: Any,
) -> ContextStrategy:
    """Factory for the 4 primary strategies + 1 receipt ablation."""
    if name == "full_history":
        return FullHistoryStrategy()
    if name == "sliding_window":
        return SlidingWindowStrategy(**kwargs)
    if name == "llm_summarization":
        if summarizer_fn is None:
            raise ValueError("llm_summarization requires a summarizer_fn")
        return LLMSummarizationStrategy(summarizer_fn=summarizer_fn, **kwargs)
    if name in ("tracegc", "tracegc_without_receipts"):
        return TraceGCStrategy(enable_receipt_tool=False, **kwargs)
    if name == "tracegc_with_receipts":
        return TraceGCStrategy(enable_receipt_tool=True, **kwargs)
    raise ValueError(f"Unknown strategy: {name!r}. Valid options: {STRATEGIES} or 'tracegc'")
