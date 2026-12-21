#!/usr/bin/env python3
"""Self-contained quickstart demo of SPECTRA over sample Web & Enterprise trajectories.

Runs offline out-of-the-box (no GPU or server required), or connects to a live
OpenAI-compatible / vLLM navigator endpoint when `--navigator-url` is provided.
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

from spectra import ChatCompletionClient, TrajectoryStore, assemble_pointer_context, run_pointer_navigation


class DemoMockNavigatorClient:
    """Deterministic offline mock navigator illustrating SPECTRA's 2-turn JSON pointer protocol."""

    def chat(self, messages: list[dict[str, Any]], **_: Any) -> dict[str, Any]:
        turn_user_msgs = [m for m in messages if m.get("role") == "user"]
        first_payload = json.loads(turn_user_msgs[0]["content"])
        question = first_payload["question"].lower()

        # Turn 0: Zoom into the target trajectory span to inspect the raw DOM & UI control inventory.
        if len(turn_user_msgs) == 1:
            if "approval history" in question or "req0013560" in question:
                reply = {
                    "action": "explore",
                    "thought": "Inspect confirmation screen inventory on ent_order_2083b6e5 to verify fieldset premise.",
                    "calls": [
                        {
                            "tool": "inspect_span",
                            "trajectory_id": "ent_order_2083b6e5",
                            "start_state": 0,
                            "end_state": 1,
                            "focus_query": "approval history Stage columns fieldset",
                        }
                    ],
                }
            else:
                reply = {
                    "action": "explore",
                    "thought": "Inspect Orders grid transition before and after removing Sarah Miller filter.",
                    "calls": [
                        {
                            "tool": "inspect_span",
                            "trajectory_id": "web_orders_885bd79a",
                            "start_state": 1,
                            "end_state": 2,
                            "focus_query": "Remove filter Bill-to Name Sarah Miller records found",
                        }
                    ],
                }
            return {"text": json.dumps(reply), "usage": {"prompt_tokens": 620, "completion_tokens": 64}, "seconds": 0.01}

        # Turn 1: Emit zero-prose pointer anchors and premise verdict.
        if "approval history" in question or "req0013560" in question:
            compile_obj = {
                "action": "compile",
                "verdict": "contradicts_premise",
                "anchor_spans": [
                    {
                        "trajectory_id": "ent_order_2083b6e5",
                        "start_state": 1,
                        "end_state": 1,
                        "role": "premise_check",
                        "focus": "Order Status REQ0013560 columns Stage",
                    }
                ],
                "selected_note_ids": ["ent_order_2083b6e5:note:procedure"],
                "selected_event_ids": ["ent_order_2083b6e5:ev:0->1"],
                "preferred_screenshots": [],
            }
        else:
            compile_obj = {
                "action": "compile",
                "verdict": "supported",
                "anchor_spans": [
                    {
                        "trajectory_id": "web_orders_885bd79a",
                        "start_state": 1,
                        "end_state": 2,
                        "role": "primary_support",
                        "focus": "Remove filter Sarah Miller 7 records 147 records",
                    }
                ],
                "selected_note_ids": ["web_orders_885bd79a:note:procedure"],
                "selected_event_ids": ["web_orders_885bd79a:ev:1->2"],
                "preferred_screenshots": [],
            }
        return {"text": json.dumps(compile_obj), "usage": {"prompt_tokens": 980, "completion_tokens": 92}, "seconds": 0.01}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SPECTRA quickstart demo")
    parser.add_argument(
        "--trajectories",
        type=Path,
        default=ROOT / "examples" / "sample_trajectories.jsonl",
        help="Sample trajectories JSONL",
    )
    parser.add_argument("--navigator-url", type=str, default=None, help="Optional live vLLM navigator base URL")
    parser.add_argument("--navigator-model", type=str, default="Qwen/Qwen3.5-4B")
    args = parser.parse_args()

    store = TrajectoryStore(domain="mixed", embedder=None)
    for line in args.trajectories.read_text(encoding="utf-8").splitlines():
        if line.strip():
            store.insert_trajectory(json.loads(line))
    store.finalize()
    print(f"[1] Indexed {len(store.trajectory_ids)} trajectories into L0/L1/L2 store "
          f"({len(store.raw_entries)} states, {len(store.event_entries)} symbolic diffs, {len(store.note_entries)} notes).")

    # Demo A: Zero-controller SPECTRA-Fast retrieval on a state-transition query.
    q_transition = "On the Orders grid in Magento Admin, what filter did the agent remove and how did the record count change?"
    fast_ctx, fast_diag = assemble_pointer_context(store, q_transition, operating_point="fast", budget_chars=12000)
    print(f"\n[2] SPECTRA-Fast (0-Controller) compiled {fast_diag['total_chars']} chars across states {fast_diag['retained_states']}.")

    # Demo B: Multi-turn pointer navigation + completeness-constrained premise gate on a flawed-premise query.
    q_flawed = (
        "After submitting hardware order REQ0013560 for developer laptops, what value is shown inside the "
        "'Approval History' fieldset on the confirmation screen?"
    )
    nav_client: Any = (
        ChatCompletionClient(base_url=args.navigator_url, model=args.navigator_model)
        if args.navigator_url
        else DemoMockNavigatorClient()
    )
    nav_res = run_pointer_navigation(store, q_flawed, nav_client, mode="thorough")
    ctx, diag = assemble_pointer_context(store, q_flawed, operating_point="thorough", nav_result=nav_res, budget_chars=12000)

    print(f"\n[3] SPECTRA-Thorough completed {nav_res['turn_count']} turns | Gate status: {diag['gate_status']}")
    print("-" * 72)
    print(ctx[0]["value"].strip())
    print("-" * 72)


if __name__ == "__main__":
    main()
