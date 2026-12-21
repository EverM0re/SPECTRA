#!/usr/bin/env python3
"""Dual Quality Gate filter for synthesized teacher navigation rollouts:
- Gate A: Deterministic schema, tool grounding, trajectory/step bounds, needle recall, premise gate, and zero-prose check.
- Gate B: Optional frozen Reader entailment check over the compiled verbatim context.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spectra.clients import ChatCompletionClient
from spectra.compiler import assemble_pointer_context, verify_premise_gate
from spectra.navigator import parse_json_object
from spectra.store import TrajectoryStore


def check_gate_a(store: TrajectoryStore, rollout: dict[str, Any]) -> tuple[bool, str]:
    """Run seven deterministic grounding and zero-prose checks on a candidate navigation rollout."""
    turns = rollout.get("turns") or []
    if not turns:
        return False, "empty_turns"

    valid_tools = {"search_manifest", "search_states", "search_transitions_and_notes", "search_events_notes", "inspect_span"}
    final_compile: dict[str, Any] | None = None

    for t in turns:
        parsed = parse_json_object(t.get("raw_reply", ""))
        if parsed is None:
            return False, "invalid_json_schema"
        act = str(parsed.get("action") or "").strip().lower()
        if act == "explore":
            calls = parsed.get("calls")
            if not isinstance(calls, list) or not calls:
                return False, "empty_explore_calls"
            for c in calls:
                if not isinstance(c, dict) or str(c.get("tool") or "") not in valid_tools:
                    return False, "ungrounded_tool_name"
        elif act == "compile":
            final_compile = parsed
        else:
            return False, "unknown_action"

    if final_compile is None:
        return False, "missing_final_compile"

    # Enforce online zero-prose compilation (no free-text summary fields).
    if str(final_compile.get("summary") or final_compile.get("rewritten_prose") or "").strip():
        return False, "contains_summary_prose"

    spans = final_compile.get("anchor_spans")
    if not isinstance(spans, list) or not spans:
        return False, "empty_anchor_spans"

    anchored_pairs: set[tuple[str, int]] = set()
    for sp in spans:
        if not isinstance(sp, dict):
            return False, "malformed_span"
        tid = str(sp.get("trajectory_id") or "")
        if tid not in store.allowed_set:
            return False, "out_of_haystack_trajectory"
        n_states = len(store.trajectories[tid]["states"])
        try:
            s0, s1 = int(sp["start_state"]), int(sp["end_state"])
        except (KeyError, TypeError, ValueError):
            return False, "non_integer_span_bounds"
        if not (0 <= s0 <= s1 < n_states) or (s1 - s0) > 3:
            return False, "out_of_bounds_state_interval"
        for s in range(s0, s1 + 1):
            anchored_pairs.add((tid, s))

    gold_targets = {(g["trajectory_id"], int(g["state_index"])) for g in rollout.get("gold_states", [])}
    if gold_targets and not (gold_targets & anchored_pairs):
        return False, "missed_gold_needle"

    if str(final_compile.get("verdict") or "") == "contradicts_premise":
        passed, _ = verify_premise_gate(store, {"compiled": final_compile, "discovered_states": rollout.get("discovered_states", [])})
        if not passed:
            return False, "unverified_premise_contradiction"

    return True, "passed_gate_a"


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter teacher navigation rollouts with SPECTRA's Dual Quality Gate")
    parser.add_argument("--trajectories", type=Path, required=True, help="Disjoint training trajectories JSONL")
    parser.add_argument("--rollouts-in", type=Path, required=True, help="Raw teacher rollouts JSONL")
    parser.add_argument("--verified-out", type=Path, required=True, help="Output path for Dual-Gate verified rollouts")
    parser.add_argument("--reader-url", type=str, default=None, help="Optional Reader endpoint for Gate B entailment")
    parser.add_argument("--reader-model", type=str, default="Qwen/Qwen3.5-9B")
    args = parser.parse_args()

    store = TrajectoryStore(domain="mixed", embedder=None)
    for line in args.trajectories.read_text(encoding="utf-8").splitlines():
        if line.strip():
            store.insert_trajectory(json.loads(line))
    store.finalize()

    reader = ChatCompletionClient(base_url=args.reader_url, model=args.reader_model) if args.reader_url else None
    raw_rows = [json.loads(l) for l in args.rollouts_in.read_text(encoding="utf-8").splitlines() if l.strip()]

    kept: list[dict[str, Any]] = []
    gate_a_pass = 0
    for row in raw_rows:
        ok_a, reason = check_gate_a(store, row)
        if not ok_a:
            continue
        gate_a_pass += 1
        if reader is not None and row.get("reference_answer"):
            ctx, _ = assemble_pointer_context(store, row["question"], operating_point="thorough", nav_result=row)
            ans = reader.answer_with_context(row["question"], ctx)["text"]
            if str(row["reference_answer"]).casefold() not in ans.casefold():
                continue
        kept.append(row)

    args.verified_out.parent.mkdir(parents=True, exist_ok=True)
    with args.verified_out.open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Gate A passed: {gate_a_pass}/{len(raw_rows)} | Final kept: {len(kept)}/{len(raw_rows)}")


if __name__ == "__main__":
    main()
