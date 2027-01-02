"""Command-line interface for indexing trajectories and querying SPECTRA."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .clients import ChatCompletionClient
from .lme_adapter import SpectraMemory


def main() -> None:
    parser = argparse.ArgumentParser(description="SPECTRA: Structured Pinpoint Evidence Compilation CLI")
    parser.add_argument("--trajectories", type=Path, required=True, help="Path to JSONL file of trajectories")
    parser.add_argument("--question", type=str, required=True, help="Natural-language query over trajectories")
    parser.add_argument("--mode", choices=["fast", "balanced", "thorough"], default="fast")
    parser.add_argument("--lexical-only", action="store_true", help="Disable dense embedding server calls")
    parser.add_argument("--embedding-url", type=str, default=None)
    parser.add_argument("--embedding-model", type=str, default="Qwen/Qwen3-Embedding-8B")
    parser.add_argument("--navigator-url", type=str, default=None)
    parser.add_argument("--navigator-model", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--reader-url", type=str, default=None, help="Optional Reader endpoint to generate an answer")
    parser.add_argument("--reader-model", type=str, default="Qwen/Qwen3.5-9B")
    parser.add_argument("--window-radius", type=int, default=0, help="0 for 100-session Small, 1 for 500-session Medium")
    parser.add_argument("--budget-chars", type=int, default=None)
    args = parser.parse_args()

    params = {
        "operating_point": args.mode,
        "use_dense_embeddings": not args.lexical_only,
        "embedding_model": args.embedding_model,
        "navigator_model": args.navigator_model,
        "window_radius": args.window_radius,
    }
    if args.embedding_url:
        params["embedding_url"] = args.embedding_url
    if args.navigator_url:
        params["navigator_url"] = args.navigator_url
    if args.budget_chars is not None:
        params["budget_chars"] = args.budget_chars

    memory = SpectraMemory(params)
    for line in args.trajectories.read_text(encoding="utf-8").splitlines():
        if line.strip():
            memory.insert(json.loads(line))

    context = memory.query(args.question)
    print(json.dumps({"diagnostics": memory.last_diagnostics, "compiled_blocks": len(context)}, indent=2))
    print("\n" + "=" * 72)
    for block in context:
        if block["type"] == "text":
            print(block["value"])

    if args.reader_url:
        reader = ChatCompletionClient(base_url=args.reader_url, model=args.reader_model)
        ans = reader.answer_with_context(args.question, context)
        print("=" * 72)
        print(f"Reader Answer ({args.reader_model}):\n{ans['text']}")


if __name__ == "__main__":
    main()
