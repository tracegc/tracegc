# TraceGC SWE-bench Pilot Harness

Controlled LangGraph evaluation harness comparing context-management strategies (`full_history`, `sliding_window`, `llm_summarization`, `tracegc_without_receipts`, and `tracegc_with_receipts` ablation) inside an isolated Docker sandbox.

## Supported Providers

### 1. OpenAI (`--provider openai`, default)
* **Default model**: `gpt-6.2-sol` (`reasoning={"effort": "medium"}`)
* **Token counting**: Exact preflight counts via `client.responses.input_tokens.count()` (`token_counter_source: "openai_api"`).
* **Cost & budget guard**: Uses GPT-6.2 Sol pricing (standard `$2/M` uncached, `$0.10/M` cached, `$2.50/M` 30m cache write, `$10/M` output; `2.0x` input/cache and `1.5x` output above `272K` input tokens) with `--max-cost-usd` pre-request reservation.

### 2. Local Ollama (`--provider ollama`)
* **Install Ollama**: Download from [ollama.com](https://ollama.com) and verify `ollama --version`.
* **Start local server & pull model**:
  ```bash
  ollama serve
  ollama pull qwen3.5:4b
  ```
* **Defaults**: `--model qwen3.5:4b`, `--base-url http://localhost:11434/v1` (uses placeholder `api_key="ollama"`; `OPENAI_API_KEY` is not required).
* **Token & cost accounting**:
  * Ollama does not implement OpenAI's `/responses/input_tokens/count` endpoint, so preflight `tokens_before`/`tokens_after` use the conservative local `tiktoken` (`cl100k_base`) estimator and are labeled `token_counter_source: "tiktoken_conservative"`.
  * Actual `input_tokens` and `output_tokens` returned by Ollama's `ResponseUsage` are preserved in telemetry.
  * `api_cost_usd` and `summarization_cost_usd` are always `$0.00` (local inference). `--max-cost-usd` does not bound local compute; use `--max-steps` and output-token limits instead.
* **Limitations of `qwen3.5:4b` on CPU**:
  * Inference latency is substantially higher on CPU (tens of seconds per turn), and a 4B parameter model may make weaker multi-file coding/planning decisions than frontier models. Use local runs to validate tool-calling loops, trace capture, and relative strategy behavior before spending API credits.

## Running a Single Controlled Development Task

```bash
python -m benchmarks.swebench_pilot.cli run-dev \
  --repo ./runs/dev-repo-001 \
  --task ./benchmarks/swebench_pilot/dev_tasks/bug-001.json \
  --strategy tracegc \
  --provider ollama \
  --model qwen3.5:4b \
  --base-url http://localhost:11434/v1 \
  --max-steps 10 \
  --sandbox docker \
  --output-dir ./runs/dev-001-ollama
```

Add `--dry-run` to validate the task, disposable clone, Docker Linux container preflight, and tool schemas without making any model calls.
