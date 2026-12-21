"""Budget-conditioned multi-step pointer navigator over the Three-Layer Store."""
from __future__ import annotations

import json
from pathlib import Path
import re
import time
from typing import Any

from .clients import ChatCompletionClient, encode_image_part
from .store import TrajectoryStore

NAVIGATOR_SYSTEM_PROMPT = """You are SPECTRA's Pointer Navigator over recorded agent interaction trajectories.
Locate complete, verifiable evidence for the user question from the permitted trajectory haystack, check whether any UI premise is contradicted by a complete observed container inventory, and output ranked trajectory pointers for zero-prose compilation.

Available exploration tools (when emitting {"action":"explore", ...}):
1. {"tool":"search_states","query":"...","top_k":8,"outcome_filter":"any|success|failure","exclude_trajectories":[]}
2. {"tool":"search_transitions_and_notes","query":"...","top_k_events":5,"top_k_notes":4}
3. {"tool":"search_manifest","query":"...","outcome_filter":"any|success|failure","top_k":6}
4. {"tool":"inspect_span","trajectory_id":"...","start_state":2,"end_state":3,"focus_query":"..."}

Navigation rules:
- Multi-entity comparison: verify every compared page, form, or record with its own trajectory state.
- Dynamic transition / workflow: inspect [state-1, state+1] around the action so pre-state, action, and post-state delta are observed.
- Troubleshooting / gotchas: search failed runs (`outcome_filter="failure"`) and L2 transition/gotcha notes.
- Premise verification: missing search hits NEVER prove absence. Emit `verdict="contradicts_premise"` ONLY when the target page/container is directly observed with a non-empty `closed_set_inventory` lacking the assumed control.
- Span bounds: `0 <= start_state <= end_state < state_count` and `(end_state - start_state) <= 3`.
- Output ONLY a single valid JSON object per turn (zero free-text prose):

Explore turn:
{"action":"explore","thought":"brief gap check","calls":[{"tool":"inspect_span","trajectory_id":"...","start_state":1,"end_state":2,"focus_query":"..."}]}

Compile turn:
{"action":"compile","verdict":"supported|contradicts_premise|partial_or_uncertain","anchor_spans":[{"trajectory_id":"...","start_state":2,"end_state":3,"role":"primary_support","focus":"key controls/rows"}],"selected_note_ids":["..."],"selected_event_ids":["..."],"preferred_screenshots":["tid:state_index"]}"""


def parse_json_object(raw_text: str) -> dict[str, Any] | None:
    """Extract a JSON dictionary from model output, tolerating Markdown code fences."""
    if not isinstance(raw_text, str):
        return None
    text = raw_text.strip()
    fenced = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, flags=re.S | re.I)
    if fenced:
        text = fenced.group(1).strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except ValueError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        pos = end
        while True:
            pos = text.rfind("{", 0, pos)
            if pos < 0:
                break
            try:
                obj = json.loads(text[pos : end + 1])
                if isinstance(obj, dict):
                    return obj
            except ValueError:
                continue
    return None


def build_hybrid_seed_pack(store: TrajectoryStore, question: str) -> dict[str, Any]:
    """Build deterministic Turn-0 hybrid seed S_0(q) with a reserved failure-gotcha slot."""
    manifests = store.search_manifest(question, top_k=5)
    states = store.search_states(question, top_k=8)
    seen_pairs = {(h["trajectory_id"], int(h["state_index"])) for h in states}
    failure_states = [
        h
        for h in store.search_states(question, top_k=3, outcome_filter="failure")
        if (h["trajectory_id"], int(h["state_index"])) not in seen_pairs
    ][:2]
    trans_notes = store.search_transitions_and_notes(question, top_k_events=6, top_k_notes=4)

    auto_inspected: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int]] = set()
    for hit in states[:2]:
        key = (hit["trajectory_id"], int(hit["state_index"]))
        if key in seen_keys:
            continue
        seen_keys.add(key)
        s0 = max(
            0,
            hit["state_index"]
            - (1 if re.search(r"\b(after|before|step|workflow|click|next)\b", question, re.I) else 0),
        )
        s1 = min(
            hit["total_states"] - 1,
            hit["state_index"]
            + (
                1
                if s0 == hit["state_index"]
                and hit["total_states"] > hit["state_index"] + 1
                and re.search(r"\b(after|appear|result|banner|dropdown|filter|error|alert)\b", question, re.I)
                else 0
            ),
        )
        auto_inspected.append(store.inspect_span(hit["trajectory_id"], s0, s1, focus_query=question))

    return {
        "manifest_hits": manifests,
        "state_hits": states,
        "failure_state_hits": failure_states,
        "event_hits": trans_notes["events"],
        "note_hits": trans_notes["notes"],
        "auto_inspected": auto_inspected,
    }


def _shrink_largest_observation(messages: list[dict[str, Any]], factor: float = 0.5) -> None:
    candidates = [
        (len(m["content"]), i)
        for i, m in enumerate(messages)
        if m.get("role") == "user" and isinstance(m.get("content"), str) and i > 0
    ]
    if not candidates:
        return
    size, idx = max(candidates)
    keep = max(1500, int(size * factor))
    messages[idx] = {
        "role": "user",
        "content": messages[idx]["content"][:keep] + "\n...[observation trimmed to fit context window]",
    }


def run_pointer_navigation(
    store: TrajectoryStore,
    question: str,
    navigator_client: ChatCompletionClient,
    *,
    mode: str = "balanced",
    query_image: str | None = None,
    max_explore_rounds: int | None = None,
    seed: int = 17,
) -> dict[str, Any]:
    """Execute budget-conditioned multi-step pointer navigation (`balanced` K<=2, `thorough` K<=3)."""
    if max_explore_rounds is None:
        max_explore_rounds = 1 if mode == "balanced" else 2

    t0 = time.perf_counter()
    seed_pack = build_hybrid_seed_pack(store, question)
    discovered_states: dict[tuple[str, int], float] = {}
    inspected_states: set[tuple[str, int]] = set()
    discovered_notes: dict[str, float] = {}
    discovered_events: dict[str, float] = {}

    for rk, h in enumerate(seed_pack["state_hits"]):
        discovered_states[(h["trajectory_id"], int(h["state_index"]))] = 10.0 - 0.5 * rk
    for rk, h in enumerate(seed_pack.get("failure_state_hits", [])):
        discovered_states.setdefault((h["trajectory_id"], int(h["state_index"])), 7.2 - 0.4 * rk)
    for ins in seed_pack["auto_inspected"]:
        for st in ins.get("states", []):
            inspected_states.add((ins["trajectory_id"], int(st["state_index"])))
            discovered_states.setdefault((ins["trajectory_id"], int(st["state_index"])), 8.5)
    for rk, n in enumerate(seed_pack["note_hits"]):
        discovered_notes[n["entry_id"]] = 5.0 - 0.5 * rk
    for rk, e in enumerate(seed_pack["event_hits"]):
        discovered_events[e["entry_id"]] = 5.0 - 0.5 * rk

    user_payload = {
        "navigation_mode": mode,
        "question": question,
        "domain": store.domain,
        "permitted_trajectories": len(store.trajectory_ids),
        "initial_hybrid_snapshot": seed_pack,
    }
    first_content: Any = json.dumps(user_payload, ensure_ascii=False)
    if query_image and Path(query_image).exists():
        first_content = [
            {"type": "text", "text": first_content},
            encode_image_part(query_image),
        ]

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": NAVIGATOR_SYSTEM_PROMPT},
        {"role": "user", "content": first_content},
    ]

    turns_log: list[dict[str, Any]] = []
    compiled: dict[str, Any] | None = None

    for turn_idx in range(max_explore_rounds + 1):
        force_compile = turn_idx == max_explore_rounds
        if force_compile:
            force_msg = (
                'Exploration budget reached. Emit ONLY the final JSON with "action":"compile" '
                "grounded strictly in the trajectories and states observed above."
            )
            if messages and messages[-1].get("role") == "user" and isinstance(messages[-1].get("content"), str):
                messages[-1]["content"] += f"\n\n{force_msg}"
            else:
                messages.append({"role": "user", "content": force_msg})

        resp = None
        for attempt in range(4):
            try:
                resp = navigator_client.chat(messages, max_tokens=1024, seed=seed + turn_idx)
                break
            except RuntimeError as exc:
                if "context length" not in str(exc).lower() or attempt == 3:
                    raise
                _shrink_largest_observation(messages, factor=0.5)

        raw_reply = resp["text"]
        parsed = parse_json_object(raw_reply)
        turns_log.append(
            {
                "turn": turn_idx,
                "raw_reply": raw_reply,
                "parsed_valid": parsed is not None,
                "seconds": resp["seconds"],
                "usage": resp.get("usage", {}),
            }
        )

        if parsed is None:
            if force_compile:
                break
            messages.append({"role": "assistant", "content": raw_reply})
            messages.append(
                {
                    "role": "user",
                    "content": 'Invalid JSON. Return ONLY one JSON object with "action":"explore" or "action":"compile".',
                }
            )
            continue

        action = str(parsed.get("action", "")).strip().lower()
        if action == "compile" or (force_compile and "anchor_spans" in parsed):
            compiled = parsed
            break

        if action == "explore" and not force_compile:
            calls = parsed.get("calls") if isinstance(parsed.get("calls"), list) else []
            tool_outputs: list[dict[str, Any]] = []
            for call in calls[:2]:
                if not isinstance(call, dict):
                    continue
                tool_name = str(call.get("tool", "")).strip()
                try:
                    if tool_name == "search_states":
                        q_str = str(call.get("query") or question).strip()
                        hits = store.search_states(
                            q_str,
                            top_k=int(call.get("top_k", 6)),
                            outcome_filter=str(call.get("outcome_filter", "any")),
                            exclude_trajectories=call.get("exclude_trajectories")
                            if isinstance(call.get("exclude_trajectories"), list)
                            else None,
                        )
                        for rk, h in enumerate(hits):
                            key = (h["trajectory_id"], int(h["state_index"]))
                            discovered_states[key] = max(discovered_states.get(key, 0.0), 9.5 - 0.5 * rk)
                        tool_outputs.append({"tool": tool_name, "query": q_str, "results": hits})
                    elif tool_name in {"search_transitions_and_notes", "search_events_notes"}:
                        q_str = str(call.get("query") or question).strip()
                        res = store.search_transitions_and_notes(
                            q_str,
                            top_k_events=int(call.get("top_k_events", 5)),
                            top_k_notes=int(call.get("top_k_notes", 4)),
                        )
                        for rk, n in enumerate(res["notes"]):
                            discovered_notes[n["entry_id"]] = max(discovered_notes.get(n["entry_id"], 0.0), 6.0 - 0.5 * rk)
                        for rk, e in enumerate(res["events"]):
                            discovered_events[e["entry_id"]] = max(discovered_events.get(e["entry_id"], 0.0), 6.0 - 0.5 * rk)
                        tool_outputs.append({"tool": tool_name, "query": q_str, "results": res})
                    elif tool_name == "search_manifest":
                        q_str = str(call.get("query") or question).strip()
                        hits = store.search_manifest(
                            q_str,
                            outcome_filter=str(call.get("outcome_filter", "any")),
                            top_k=int(call.get("top_k", 6)),
                        )
                        tool_outputs.append({"tool": tool_name, "query": q_str, "results": hits})
                    elif tool_name == "inspect_span":
                        tid = str(call.get("trajectory_id", "")).strip()
                        s0 = int(call.get("start_state", 0))
                        s1 = int(call.get("end_state", s0))
                        fq = str(call.get("focus_query") or question).strip()
                        ins = store.inspect_span(tid, s0, s1, focus_query=fq)
                        for st in ins.get("states", []):
                            key = (tid, int(st["state_index"]))
                            inspected_states.add(key)
                            discovered_states[key] = max(discovered_states.get(key, 0.0), 11.0)
                        tool_outputs.append({"tool": tool_name, "results": ins})
                    else:
                        tool_outputs.append({"tool": tool_name, "error": "Unknown tool"})
                except Exception as exc:
                    tool_outputs.append({"tool": tool_name, "error": str(exc)[:200]})
            messages.append({"role": "assistant", "content": raw_reply})
            messages.append(
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "tool_results": tool_outputs,
                            "remaining_explore_rounds": max_explore_rounds - 1 - turn_idx,
                        },
                        ensure_ascii=False,
                    ),
                }
            )
        else:
            if "anchor_spans" in parsed:
                compiled = parsed
            break

    if compiled is None:
        compiled = {
            "action": "compile",
            "verdict": "partial_or_uncertain",
            "anchor_spans": [
                {
                    "trajectory_id": tid,
                    "start_state": st,
                    "end_state": st,
                    "role": "fallback_seed",
                    "focus": question,
                }
                for (tid, st), _ in sorted(discovered_states.items(), key=lambda kv: -kv[1])[:4]
            ],
            "selected_note_ids": [k for k, _ in sorted(discovered_notes.items(), key=lambda kv: -kv[1])[:2]],
            "selected_event_ids": [k for k, _ in sorted(discovered_events.items(), key=lambda kv: -kv[1])[:2]],
            "preferred_screenshots": [],
        }

    return {
        "mode": mode,
        "question": question,
        "seed_pack": seed_pack,
        "turns": turns_log,
        "turn_count": len(turns_log),
        "compiled": compiled,
        "discovered_states": [
            {"trajectory_id": tid, "state_index": st, "priority": sc, "inspected": (tid, st) in inspected_states}
            for (tid, st), sc in sorted(discovered_states.items(), key=lambda kv: -kv[1])
        ],
        "discovered_notes": [k for k, _ in sorted(discovered_notes.items(), key=lambda kv: -kv[1])],
        "discovered_events": [k for k, _ in sorted(discovered_events.items(), key=lambda kv: -kv[1])],
        "navigation_seconds": time.perf_counter() - t0,
    }
