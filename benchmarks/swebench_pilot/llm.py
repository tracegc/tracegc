"""OpenAI Responses API client wrapper for GPT-6.2 Sol.

Pricing (per 1M tokens):
  - Standard uncached input: $2.00
  - Cached input:            $0.10
  - Cache write (if billed): configurable (defaults to $2.50 when reported)
  - Output:                  $10.00
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol

MODEL_NAME = "gpt-6.2-sol"
REASONING_EFFORT = "medium"
INPUT_PRICE_PER_1M = 2.0
CACHED_INPUT_PRICE_PER_1M = 0.10
CACHE_WRITE_PRICE_PER_1M = 2.50
OUTPUT_PRICE_PER_1M = 10.0


def compute_cost_usd(
    input_tokens: int,
    output_tokens: int,
    cached_tokens: int = 0,
    cache_write_tokens: int = 0,
    cache_write_price_per_1m: float = CACHE_WRITE_PRICE_PER_1M,
) -> float:
    """Compute API cost in USD for GPT-6.2 Sol including cached input and cache writes."""
    uncached_input = max(0, input_tokens - cached_tokens - cache_write_tokens)
    return (
        (uncached_input / 1_000_000.0) * INPUT_PRICE_PER_1M
        + (cached_tokens / 1_000_000.0) * CACHED_INPUT_PRICE_PER_1M
        + (cache_write_tokens / 1_000_000.0) * cache_write_price_per_1m
        + (output_tokens / 1_000_000.0) * OUTPUT_PRICE_PER_1M
    )


@dataclass
class ToolCallRequest:
    call_id: str
    name: str
    arguments: Dict[str, Any]


@dataclass
class LLMResponse:
    text: str = ""
    tool_calls: List[ToolCallRequest] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    cache_write_tokens: int = 0
    raw_output: List[Any] = field(default_factory=list)


@dataclass
class SummarizationResult:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0


class ResponsesClient(Protocol):
    def generate(
        self,
        instructions: str,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        max_output_tokens: Optional[int] = None,
    ) -> LLMResponse:
        ...


def _messages_to_responses_input(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert internal turn dicts into OpenAI Responses API input items."""
    items: List[Dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role")
        if role in ("user", "assistant"):
            if msg.get("content"):
                items.append({"role": role, "content": str(msg["content"])})
            for tc in msg.get("tool_calls") or []:
                items.append(
                    {
                        "type": "function_call",
                        "call_id": tc["call_id"],
                        "name": tc["name"],
                        "arguments": json.dumps(tc["arguments"]),
                    }
                )
        elif role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": msg["tool_call_id"],
                    "output": str(msg.get("content", "")),
                }
            )
    return items


def _extract_usage(usage: Any) -> tuple[int, int, int, int]:
    """Return (input_tokens, output_tokens, cached_tokens, cache_write_tokens)."""
    if usage is None:
        return 0, 0, 0, 0
    in_tok = int(getattr(usage, "input_tokens", 0) or 0)
    out_tok = int(getattr(usage, "output_tokens", 0) or 0)
    details = getattr(usage, "input_tokens_details", None)
    cached_tok = int(getattr(details, "cached_tokens", 0) or 0) if details else 0
    cache_write_tok = 0
    if details is not None:
        cache_write_tok = int(
            getattr(details, "cache_write_tokens", 0)
            or getattr(details, "cache_creation_input_tokens", 0)
            or 0
        )
    return in_tok, out_tok, cached_tok, cache_write_tok


class OpenAIResponsesClient:
    """Live OpenAI Responses API wrapper for gpt-6.2-sol with reasoning='medium'.

    Note: GPT-6.2 does not support temperature or top_p in Responses API requests;
    neither parameter is sent.
    """

    def __init__(
        self,
        model: str = MODEL_NAME,
        reasoning_effort: str = REASONING_EFFORT,
        api_key: Optional[str] = None,
    ) -> None:
        from openai import OpenAI

        self.model = model
        self.reasoning_effort = reasoning_effort
        self.client = OpenAI(api_key=api_key) if api_key else OpenAI()

    def count_input_tokens(
        self,
        instructions: str,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
    ) -> int:
        """Count exact Responses API input tokens (including instructions and tool schemas)."""
        resp = self.client.responses.input_tokens.count(
            model=self.model,
            instructions=instructions,
            input=_messages_to_responses_input(messages),
            tools=tools,
            reasoning={"effort": self.reasoning_effort},
        )
        return int(getattr(resp, "input_tokens", 0) or 0)

    def generate(
        self,
        instructions: str,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        max_output_tokens: Optional[int] = None,
    ) -> LLMResponse:
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "instructions": instructions,
            "input": _messages_to_responses_input(messages),
            "tools": tools,
            "reasoning": {"effort": self.reasoning_effort},
        }
        if max_output_tokens is not None:
            kwargs["max_output_tokens"] = max_output_tokens
        resp = self.client.responses.create(**kwargs)
        tool_calls: List[ToolCallRequest] = []
        for item in getattr(resp, "output", []) or []:
            if getattr(item, "type", None) == "function_call":
                raw_args = getattr(item, "arguments", "{}") or "{}"
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                tool_calls.append(
                    ToolCallRequest(
                        call_id=item.call_id,
                        name=item.name,
                        arguments=args,
                    )
                )

        in_tok, out_tok, cached_tok, cache_write_tok = _extract_usage(getattr(resp, "usage", None))

        return LLMResponse(
            text=getattr(resp, "output_text", "") or "",
            tool_calls=tool_calls,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cached_tokens=cached_tok,
            cache_write_tokens=cache_write_tok,
            raw_output=list(getattr(resp, "output", []) or []),
        )

    def summarize(self, transcript: str) -> SummarizationResult:
        """Summarizer callback for llm_summarization baseline, returning usage and cost."""
        resp = self.client.responses.create(
            model=self.model,
            instructions=(
                "Summarize the earlier coding-agent steps concisely, preserving file paths, "
                "errors, test results, and decisions made."
            ),
            input=transcript,
            reasoning={"effort": self.reasoning_effort},
        )
        in_tok, out_tok, cached_tok, cache_write_tok = _extract_usage(getattr(resp, "usage", None))
        return SummarizationResult(
            text=getattr(resp, "output_text", "") or "",
            input_tokens=in_tok,
            output_tokens=out_tok,
            cached_tokens=cached_tok,
            cache_write_tokens=cache_write_tok,
            cost_usd=compute_cost_usd(in_tok, out_tok, cached_tok, cache_write_tok),
        )
