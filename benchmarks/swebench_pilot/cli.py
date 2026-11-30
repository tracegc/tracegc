"""Single-run development CLI for the LangGraph + SWE-bench Lite pilot."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

from .llm import (
    MODEL_NAME,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL_NAME,
    REASONING_EFFORT,
    OllamaResponsesClient,
    OpenAIResponsesClient,
)
from .runner import PROMPT_VERSION, PilotRunner, write_prediction_jsonl
from .strategies import STRATEGIES, build_strategy
from .tools import get_tool_schemas

CLI_STRATEGIES = tuple(STRATEGIES) + ("tracegc",)


@contextmanager
def disposable_repo_clone(repo_dir: Path) -> Iterator[Path]:
    """Create a self-contained disposable git clone (with full .git inside) and clean up on exit."""
    repo_dir = repo_dir.resolve()
    clone_root = Path(tempfile.gettempdir()) / f"tracegc_wt_{uuid.uuid4().hex[:10]}"
    proc = subprocess.run(
        ["git", "clone", "--no-hardlinks", str(repo_dir), str(clone_root)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to create disposable git clone: {proc.stderr.strip()}")
    try:
        yield clone_root
    finally:
        if clone_root.exists():
            shutil.rmtree(clone_root, ignore_errors=True)


def verify_docker_preflight(docker_image: str) -> None:
    """Verify Docker daemon is reachable and target image has python, git, and pytest."""
    info = subprocess.run(["docker", "info"], capture_output=True, text=True, timeout=15)
    if info.returncode != 0:
        raise RuntimeError(f"Docker daemon preflight failed: {info.stderr.strip()}")
    probe = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            docker_image,
            "sh",
            "-c",
            "python --version && git --version && python -m pytest --version",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if probe.returncode != 0:
        raise RuntimeError(
            f"Docker container preflight failed for image {docker_image!r} "
            f"(requires python, git, and pytest): {probe.stderr.strip()}"
        )


def load_task_file(task_path: Path) -> Dict[str, Any]:
    """Load and validate a development task JSON file."""
    data = json.loads(task_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Task file must contain a JSON object.")
    instance_id = data.get("instance_id") or data.get("task_id")
    problem = data.get("problem_statement")
    if not instance_id or not isinstance(instance_id, str):
        raise ValueError("Task JSON must contain a non-empty string 'instance_id' (or 'task_id').")
    if not problem or not isinstance(problem, str):
        raise ValueError("Task JSON must contain a non-empty string 'problem_statement'.")
    return {
        "instance_id": instance_id,
        "problem_statement": problem,
        "test_command": data.get("test_command"),
    }


def run_dev(args: argparse.Namespace) -> int:
    repo_dir = Path(args.repo).resolve()
    task_path = Path(args.task).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not (repo_dir / ".git").exists():
        raise ValueError(f"--repo is not a git repository: {repo_dir}")

    sandbox_mode = args.sandbox
    if sandbox_mode == "host_sanitized" and not args.allow_unsafe_host_exec:
        raise RuntimeError(
            "Host command execution requires --allow-unsafe-host-exec; "
            "use --sandbox docker for untrusted SWE-bench repositories."
        )

    task = load_task_file(task_path)

    provider = args.provider
    model = args.model or (OLLAMA_MODEL_NAME if provider == "ollama" else MODEL_NAME)
    base_url = args.base_url or (OLLAMA_BASE_URL if provider == "ollama" else None)
    reasoning_effort = None if provider == "ollama" else REASONING_EFFORT

    # Validate strategy construction (offline-safe summarizer placeholder for dry-run)
    if args.dry_run:
        if sandbox_mode == "docker":
            verify_docker_preflight(args.docker_image)
        strategy = build_strategy(
            args.strategy,
            summarizer_fn=(lambda txt: "") if args.strategy == "llm_summarization" else None,
        )
        with disposable_repo_clone(repo_dir) as wt:
            tools = get_tool_schemas(include_receipt_tool=strategy.enable_receipt_tool)
            summary = {
                "dry_run": True,
                "instance_id": task["instance_id"],
                "strategy": strategy.name,
                "is_ablation": strategy.is_ablation,
                "provider": provider,
                "model": model,
                "base_url": base_url,
                "reasoning_effort": reasoning_effort,
                "sandbox_mode": sandbox_mode,
                "docker_verified": sandbox_mode == "docker",
                "prompt_version": PROMPT_VERSION,
                "max_steps": args.max_steps,
                "max_cost_usd": None if provider == "ollama" else args.max_cost_usd,
                "budget_guard_active": provider != "ollama",
                "worktree_verified": wt.exists(),
                "tool_names": [t["name"] for t in tools],
            }
            (output_dir / "session_summary.json").write_text(
                json.dumps(summary, indent=2), encoding="utf-8"
            )
            print(json.dumps(summary, indent=2))
        return 0

    if provider == "openai":
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY environment variable is required for openai provider.")
        client = OpenAIResponsesClient(model=model)
    else:
        client = OllamaResponsesClient(
            model=model,
            base_url=base_url or OLLAMA_BASE_URL,
        )

    strategy = build_strategy(
        args.strategy,
        summarizer_fn=client.summarize if args.strategy == "llm_summarization" else None,
    )
    runner = PilotRunner(
        llm_client=client,
        strategy=strategy,
        max_steps=args.max_steps,
        max_cost_usd=None if provider == "ollama" else args.max_cost_usd,
        sandbox_mode=sandbox_mode,
        docker_image=args.docker_image,
    )

    with disposable_repo_clone(repo_dir) as wt:
        result = runner.run_task(
            instance_id=task["instance_id"],
            problem_statement=task["problem_statement"],
            repo_dir=wt,
            run_index=args.run_index,
            verification_command=task.get("test_command"),
            trace_output_path=output_dir / "trace.json",
        )

    # Persist artifacts outside the disposable clone
    (output_dir / "final.patch").write_text(result.model_patch, encoding="utf-8")
    write_prediction_jsonl([result], output_dir / "predictions.jsonl")

    telemetry = result.to_telemetry_record()
    with (output_dir / "telemetry.jsonl").open("w", encoding="utf-8") as f:
        f.write(json.dumps(telemetry) + "\n")

    summary = {
        "dry_run": False,
        **telemetry,
        "step_metrics": [
            {
                "strategy": s.strategy,
                "tokens_before": s.tokens_before,
                "tokens_after": s.tokens_after,
                "reduction_pct": round(s.reduction_pct, 2),
                "compaction_latency_ms": round(s.compaction_latency_ms, 4),
                "token_count_latency_ms": round(s.token_count_latency_ms, 4),
                "summarization_latency_ms": round(s.summarization_latency_ms, 4),
                "summarization_token_count_latency_ms": round(
                    s.summarization_token_count_latency_ms, 4
                ),
                "token_counter_source": s.token_counter_source,
                "extra_cost_usd": round(s.extra_cost_usd, 6),
                "failed": s.failed,
            }
            for s in result.compaction_steps
        ],
    }
    (output_dir / "session_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(telemetry, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="benchmarks.swebench_pilot.cli",
        description="LangGraph + SWE-bench Lite development CLI for TraceGC.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    dev_p = sub.add_parser("run-dev", help="Run a single development bug-fixing task.")
    dev_p.add_argument("--repo", required=True, help="Path to local git repository.")
    dev_p.add_argument("--task", required=True, help="Path to task JSON file.")
    dev_p.add_argument("--strategy", required=True, choices=CLI_STRATEGIES)
    dev_p.add_argument("--provider", choices=("openai", "ollama"), default="openai")
    dev_p.add_argument("--model", default=None, help="Model name (defaults: gpt-6.2-sol or qwen3.5:4b).")
    dev_p.add_argument("--base-url", default=None, help="API base URL (ollama default: http://localhost:11434/v1).")
    dev_p.add_argument("--max-steps", type=int, default=10)
    dev_p.add_argument("--max-cost-usd", type=float, default=1.00)
    dev_p.add_argument("--run-index", type=int, default=1)
    dev_p.add_argument("--output-dir", required=True, help="Directory for patch & telemetry output.")
    dev_p.add_argument("--sandbox", choices=("docker", "host_sanitized"), default="docker")
    dev_p.add_argument("--docker-image", default="tracegc-pilot-dev:latest")
    dev_p.add_argument(
        "--allow-unsafe-host-exec",
        action="store_true",
        help="Required to run commands on the host (sanitized env) when --sandbox host_sanitized.",
    )
    dev_p.add_argument("--dry-run", action="store_true", help="Validate config & worktree without API calls.")
    dev_p.set_defaults(func=run_dev)
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
