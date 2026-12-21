"""Online zero-prose pointer compilation and completeness-constrained premise gate."""
from __future__ import annotations

from collections import Counter, defaultdict
import re
from typing import Any

from .dom_parser import clean_preview, extract_quoted_terms, unit_signature
from .navigator import build_hybrid_seed_pack
from .store import TrajectoryStore, score_units_for_query

TROUBLESHOOT_CUE_RE = re.compile(
    r"\b(error|errors|fail|failed|failing|failure|gotcha|issue|bug|warning|alert|exception|"
    r"unable|blocked|rejected|denied|prevent|troubleshoot|why\s+did|why\s+does|what\s+went\s+wrong)\b",
    flags=re.I,
)

_IGNORED_QUOTED = frozenset(
    {"a", "b", "c", "d", "e", "f", "g", "h", "unknown", "none", "null", "true", "false", "zero", "one", "two"}
)


def verify_premise_gate(store: TrajectoryStore, nav_result: dict[str, Any]) -> tuple[bool, list[str]]:
    """Verify whether `contradicts_premise` is backed by a complete, expanded observed UI inventory."""
    comp = nav_result.get("compiled") if isinstance(nav_result, dict) else None
    if not isinstance(comp, dict) or str(comp.get("verdict") or "").strip() != "contradicts_premise":
        return False, []

    inspected_set = {
        (d["trajectory_id"], int(d["state_index"]))
        for d in nav_result.get("discovered_states", [])
        if d.get("inspected")
    }
    verified_labels: list[str] = []
    for sp in comp.get("anchor_spans") or []:
        if not isinstance(sp, dict):
            continue
        tid = str(sp.get("trajectory_id") or "").strip()
        if tid not in store.allowed_set:
            continue
        n_st = len(store.trajectories[tid]["states"])
        try:
            s0 = max(0, min(n_st - 1, int(sp.get("start_state", 0))))
            s1 = max(s0, min(n_st - 1, int(sp.get("end_state", s0))))
        except (TypeError, ValueError):
            continue
        for s_idx in range(s0, min(s0 + 3, s1 + 1)):
            if (tid, s_idx) not in inspected_set:
                continue
            art = store.get_state_artifacts(tid, s_idx)
            inv = art["inventory"]
            child_count = len(inv["table_columns"]) + len(inv["form_fields"]) + len(inv["tabs_and_menus"])
            if child_count >= 4 and not art.get("has_pagination", False):
                verified_labels.append(f"{tid}:{s_idx}")
    return len(verified_labels) > 0, verified_labels


def build_completeness_premise_header(
    store: TrajectoryStore,
    question: str,
    *,
    query_image: str | None,
    nav_result: dict[str, Any] | None,
    anchor_groups: list[tuple[list[tuple[str, int]], str]],
    retained_states: list[tuple[str, int]],
) -> tuple[str, str]:
    """Evaluate the bidirectional completeness-constrained premise gate over all retained states."""
    passed_gate, gate_labels = (verify_premise_gate(store, nav_result) if nav_result else (False, []))

    anchored_states: list[tuple[str, int]] = []
    for states_in_span, _ in anchor_groups[:8]:
        for pair in states_in_span:
            if pair[0] in store.allowed_set and pair not in anchored_states:
                anchored_states.append(pair)

    all_states = list(anchored_states)
    for pair in retained_states:
        if pair[0] in store.allowed_set and pair not in all_states:
            all_states.append(pair)

    rich_inventories: list[tuple[str, dict[str, list[str]], str]] = []
    for tid, s_idx in anchored_states[:10]:
        art = store.get_state_artifacts(tid, s_idx)
        inv = art["inventory"]
        ctrl_cnt = len(inv["table_columns"]) + len(inv["form_fields"]) + len(inv["tabs_and_menus"])
        if (ctrl_cnt >= 3 or len(inv["buttons_and_links"]) >= 6) and not art.get("has_pagination", False):
            title_lbl = art["page_title"] or art["page_heading"] or "Observed View"
            rich_inventories.append((f"{tid}:{s_idx}", inv, clean_preview(title_lbl, 90)))

    retained_corpus = "\n".join(
        str(store.trajectories[tid]["states"][s_idx].get("text") or "").casefold()
        for tid, s_idx in all_states
        if 0 <= s_idx < len(store.trajectories[tid]["states"])
    )

    quoted_terms = [
        t
        for t in extract_quoted_terms(question)
        if 3 <= len(t) <= 64 and t.casefold() not in _IGNORED_QUOTED and not t.startswith("--")
    ]

    is_troubleshoot = bool(TROUBLESHOOT_CUE_RE.search(question or "")) or (query_image is not None)
    absent_quoted: list[str] = []
    if rich_inventories and quoted_terms and not is_troubleshoot:
        for term in quoted_terms:
            norm_t = re.sub(r"\s+", " ", term.casefold()).strip()
            if norm_t and norm_t not in retained_corpus:
                absent_quoted.append(term)

    if not passed_gate and not absent_quoted:
        return "supported_or_uncertain", ""
    if passed_gate and is_troubleshoot and not absent_quoted and query_image is not None:
        return "supported_or_uncertain", ""

    lines = ["## Closed-Set UI Premise & Control Inventory Audit"]
    if gate_labels:
        lines.append(f"- Verified closed-set UI control inventory inspected at state(s): {', '.join(gate_labels[:4])}.")
    if absent_quoted:
        lines.append(
            "- Queried UI identifier(s) NOT found in the anchored page observations below: "
            + ", ".join(f"`{x}`" for x in absent_quoted[:4])
            + "."
        )
    for st_label, inv, title_lbl in rich_inventories[:3]:
        parts = []
        if inv["table_columns"]:
            parts.append("columns=" + str(inv["table_columns"][:18]))
        if inv["form_fields"]:
            parts.append("fields=" + str(inv["form_fields"][:16]))
        if inv["tabs_and_menus"]:
            parts.append("tabs/menus=" + str(inv["tabs_and_menus"][:14]))
        if not parts and inv["buttons_and_links"]:
            parts.append("controls=" + str(inv["buttons_and_links"][:16]))
        if parts:
            lines.append(f"- Observed inventory at `{st_label}` ({title_lbl}): {'; '.join(parts)}")
    lines.append(
        "- Verification rule: Check every column, field, tab, option, or workflow assumption in the question against "
        "ALL verbatim observations below. Only if the target page IS observed below and its complete inventory "
        "genuinely lacks what the question assumes, explain the specific false premise inside \\boxed{}. "
        "If another observation below contains it, answer normally."
    )
    return "contradicts_premise", "\n".join(lines) + "\n\n"


def assemble_pointer_context(
    store: TrajectoryStore,
    question: str,
    *,
    operating_point: str = "balanced",
    nav_result: dict[str, Any] | None = None,
    query_image: str | None = None,
    budget_chars: int = 28000,
    exception_budget_chars: int = 48000,
    max_images: int = 4,
    enable_dual_budget: bool = True,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Compile verbatim L1/L2 spans without query-time controller prose under strict character budgets."""
    store.finalize()
    note_by_id = {n["entry_id"]: n for n in store.note_entries}
    event_by_id = {e["entry_id"]: e for e in store.event_entries}

    is_troubleshoot = bool(TROUBLESHOOT_CUE_RE.search(question or "")) or (query_image is not None)
    effective_budget = budget_chars
    effective_max_images = max_images
    max_units_per_state = 5
    max_span_len = 3

    if operating_point == "thorough" and enable_dual_budget and is_troubleshoot and exception_budget_chars > budget_chars:
        effective_budget = exception_budget_chars
        effective_max_images = max(max_images, 6)
        max_units_per_state = 8
        max_span_len = 4
    elif effective_budget >= 80000:
        effective_max_images = max(max_images, 6)
        max_units_per_state = 12
        max_span_len = 4

    seed_pack = (
        nav_result["seed_pack"]
        if (nav_result and "seed_pack" in nav_result)
        else build_hybrid_seed_pack(store, question)
    )

    if operating_point == "fast" or nav_result is None:
        seed_states = list(seed_pack["state_hits"][:6]) + list(seed_pack.get("failure_state_hits", [])[:1])
        anchor_groups: list[tuple[list[tuple[str, int]], str]] = [
            ([(h["trajectory_id"], int(h["state_index"]))], question) for h in seed_states
        ]
        candidate_states = [
            (h["trajectory_id"], int(h["state_index"]))
            for h in (list(seed_pack["state_hits"]) + list(seed_pack.get("failure_state_hits", [])))
        ]
        note_ids = [n["entry_id"] for n in seed_pack["note_hits"][:4]]
        event_ids = [e["entry_id"] for e in seed_pack["event_hits"][:4]]
        preferred_shots: list[tuple[str, int]] = []
    else:
        comp = nav_result["compiled"]
        anchor_groups = []
        raw_spans = comp.get("anchor_spans") if isinstance(comp.get("anchor_spans"), list) else []
        for sp in raw_spans[:8]:
            if not isinstance(sp, dict):
                continue
            tid = str(sp.get("trajectory_id") or "").strip()
            if tid not in store.allowed_set:
                continue
            n_st = len(store.trajectories[tid]["states"])
            try:
                s0 = max(0, min(n_st - 1, int(sp.get("start_state", 0))))
                s1 = max(s0, min(n_st - 1, int(sp.get("end_state", s0))))
            except (TypeError, ValueError):
                continue
            s1 = min(s1, s0 + max_span_len)
            focus = str(sp.get("focus") or question).strip()
            anchor_groups.append(([(tid, s) for s in range(s0, s1 + 1)], f"{question} {focus}"))

        candidate_states = []
        if is_troubleshoot and operating_point == "thorough":
            for fh in seed_pack.get("failure_state_hits", [])[:2]:
                tid = fh["trajectory_id"]
                if tid in store.allowed_set:
                    sf = int(fh["state_index"])
                    n_st = len(store.trajectories[tid]["states"])
                    for s_cand in (sf, min(n_st - 1, sf + 1), max(0, sf - 1)):
                        if (tid, s_cand) not in candidate_states:
                            candidate_states.append((tid, s_cand))
        for sh in seed_pack.get("state_hits", [])[:3]:
            pair = (sh["trajectory_id"], int(sh["state_index"]))
            if pair[0] in store.allowed_set and pair not in candidate_states:
                candidate_states.append(pair)
        for d in nav_result.get("discovered_states", []):
            pair = (d["trajectory_id"], int(d["state_index"]))
            if pair[0] in store.allowed_set and pair not in candidate_states:
                candidate_states.append(pair)
        if len(candidate_states) < 6:
            for h in store.search_states(question, top_k=8):
                pair = (h["trajectory_id"], int(h["state_index"]))
                if pair not in candidate_states:
                    candidate_states.append(pair)

        raw_note_ids = comp.get("selected_note_ids") if isinstance(comp.get("selected_note_ids"), list) else []
        note_ids = [str(x) for x in raw_note_ids if str(x) in note_by_id]
        for nid in nav_result.get("discovered_notes", []):
            if nid in note_by_id and nid not in note_ids and len(note_ids) < 4:
                note_ids.append(nid)

        if is_troubleshoot:
            anchor_tids = [tid for grp, _ in anchor_groups for tid, _ in grp]
            for nt in store.note_entries:
                if nt.get("trajectory_id") in anchor_tids and nt.get("note_type") == "hint":
                    if nt["entry_id"] not in note_ids and len(note_ids) < 5:
                        note_ids.append(nt["entry_id"])

        raw_event_ids = comp.get("selected_event_ids") if isinstance(comp.get("selected_event_ids"), list) else []
        event_ids = [str(x) for x in raw_event_ids if str(x) in event_by_id]
        for eid in nav_result.get("discovered_events", []):
            if eid in event_by_id and eid not in event_ids and len(event_ids) < 4:
                event_ids.append(eid)

        preferred_shots = []
        for item in comp.get("preferred_screenshots") or []:
            m = re.match(r"^(?:tid:)?([A-Za-z0-9_-]+)[:/](?:state[_:]?)?(\d+)$", str(item).strip())
            if m and m.group(1) in store.allowed_set:
                tid, st = m.group(1), int(m.group(2))
                if 0 <= st < len(store.trajectories[tid]["states"]):
                    preferred_shots.append((tid, st))

    audit_headroom = 2600 if operating_point != "fast" else 0
    working_budget = max(4000, effective_budget - audit_headroom)

    aux_cap = min(5600 if working_budget >= 40000 else 4000, int(working_budget * 0.22))
    aux_chunks: list[str] = []
    aux_used = 0
    for nid in note_ids[:5]:
        nt = note_by_id[nid]
        chunk = (
            f"[Learned {str(nt.get('note_type', 'note')).title()} Note | Trajectory {nt['trajectory_id']} | "
            f"{nt.get('title', '')}]\n{nt.get('content', '').strip()}\n"
        )
        if aux_used + len(chunk) <= aux_cap:
            aux_chunks.append(chunk)
            aux_used += len(chunk)
    for eid in event_ids[:4]:
        ev = event_by_id[eid]
        chunk = (
            f"[Observed Transition Diff | Trajectory {ev['trajectory_id']} | "
            f"State {ev.get('pre_state_index')} -> {ev.get('post_state_index')} | "
            f"Action: {clean_preview(ev.get('local_action', ''), 120)}]\n"
            f"{ev.get('description', '').strip()}\n"
        )
        if aux_used + len(chunk) <= aux_cap:
            aux_chunks.append(chunk)
            aux_used += len(chunk)

    aux_block = ("## Retrieved Workflow Notes & Symbolic State Diffs\n" + "\n".join(aux_chunks) + "\n") if aux_chunks else ""
    raw_header = "## Verbatim Structured Trajectory Observations\n"
    raw_budget = max(0, working_budget - len(aux_block) - len(raw_header))

    selected_units: list[dict[str, Any]] = []
    seen_unit_ids: set[str] = set()
    seen_sigs: set[str] = set()
    retained_states_order: list[tuple[str, int]] = []
    per_state_chars: Counter[tuple[str, int]] = Counter()
    per_state_units: Counter[tuple[str, int]] = Counter()
    max_chars_per_state = max(4000, int(raw_budget * 0.45))
    raw_used = 0

    def add_unit(unit: dict[str, Any], cap_limit: int) -> bool:
        nonlocal raw_used
        if unit["unit_id"] in seen_unit_ids or unit["signature"] in seen_sigs:
            return False
        st_key = (unit["trajectory_id"], int(unit["state_index"]))
        if per_state_units[st_key] >= max_units_per_state:
            return False
        if per_state_units[st_key] > 0 and per_state_chars[st_key] + unit["chars"] > max_chars_per_state:
            return False
        sep_cost = 1 if selected_units else 0
        if raw_used + sep_cost + unit["chars"] > cap_limit:
            return False
        seen_unit_ids.add(unit["unit_id"])
        seen_sigs.add(unit["signature"])
        selected_units.append(unit)
        raw_used += sep_cost + unit["chars"]
        per_state_chars[st_key] += unit["chars"]
        per_state_units[st_key] += 1
        if st_key not in retained_states_order:
            retained_states_order.append(st_key)
        return True

    def build_inventory_unit(tid: str, s_idx: int) -> dict[str, Any] | None:
        art = store.get_state_artifacts(tid, s_idx)
        inv = art["inventory"]
        parts = []
        if inv["table_columns"]:
            parts.append("Observed table columns: " + " | ".join(inv["table_columns"]))
        if inv["tabs_and_menus"]:
            parts.append("Observed tabs/menus: " + " | ".join(inv["tabs_and_menus"][:16]))
        if inv["form_fields"]:
            parts.append("Observed form controls: " + "; ".join(inv["form_fields"][:18]))
        if inv["alerts_and_banners"]:
            parts.append("Observed alerts/banners: " + "; ".join(inv["alerts_and_banners"][:4]))
        if not parts:
            return None
        body = "\n".join(parts)
        rendered = (
            f"[Trajectory {tid} | State {s_idx} Surface Control Summary | "
            f"Title: {art['page_title']} | Heading: {art['page_heading']}]\n{body}\n"
        )
        return {
            "unit_id": f"{tid}:s{s_idx}:inventory",
            "trajectory_id": tid,
            "state_index": s_idx,
            "kind": "surface_inventory",
            "text": body,
            "rendered": rendered,
            "chars": len(rendered),
            "signature": unit_signature(rendered),
        }

    if anchor_groups:
        quota = max(1600, raw_budget // max(1, len(anchor_groups)))
        for states_in_span, focus_q in anchor_groups:
            group_limit = min(raw_budget, raw_used + quota)
            for tid, s_idx in states_in_span:
                inv_u = build_inventory_unit(tid, s_idx)
                if inv_u is not None and inv_u["chars"] <= 1100:
                    add_unit(inv_u, group_limit)
                for _, u in score_units_for_query(focus_q, store.get_state_artifacts(tid, s_idx)["units"]):
                    add_unit(u, group_limit)

    for states_in_span, focus_q in anchor_groups:
        for tid, s_idx in states_in_span:
            for _, u in score_units_for_query(focus_q, store.get_state_artifacts(tid, s_idx)["units"]):
                add_unit(u, raw_budget)

    anchor_unit_count = len(selected_units)

    for tid, s_idx in candidate_states:
        if raw_used >= raw_budget - 250:
            break
        inv_u = build_inventory_unit(tid, s_idx)
        if inv_u is not None and inv_u["chars"] <= 900:
            add_unit(inv_u, raw_budget)
        for _, u in score_units_for_query(question, store.get_state_artifacts(tid, s_idx)["units"])[:5]:
            add_unit(u, raw_budget)

    traj_rank = {tid: idx for idx, (tid, _) in enumerate(retained_states_order)}
    selected_units.sort(
        key=lambda u: (
            traj_rank.get(u["trajectory_id"], 999),
            int(u["state_index"]),
            0 if u["kind"] == "surface_inventory" else (1 if u["kind"] == "action_transition" else 2),
            u["unit_id"],
        )
    )

    grouped_text: dict[tuple[str, int], list[str]] = defaultdict(list)
    ordered_states: list[tuple[str, int]] = []
    for u in selected_units:
        key = (u["trajectory_id"], int(u["state_index"]))
        if key not in grouped_text:
            ordered_states.append(key)
        grouped_text[key].append(u["rendered"])

    gate_status, audit_header = ("fast_unverified", "")
    if operating_point != "fast":
        gate_status, audit_header = build_completeness_premise_header(
            store,
            question,
            query_image=query_image,
            nav_result=nav_result,
            anchor_groups=anchor_groups,
            retained_states=ordered_states,
        )
        if len(audit_header) > audit_headroom:
            audit_header = audit_header[:audit_headroom]

    chosen_images: dict[tuple[str, int], str] = {}
    for tid, s_idx in list(preferred_shots) + list(ordered_states):
        if len(chosen_images) >= effective_max_images:
            break
        if (tid, s_idx) not in grouped_text:
            continue
        shot = store.get_state_artifacts(tid, s_idx)["screenshot"]
        if shot and shot not in chosen_images.values():
            chosen_images[(tid, s_idx)] = shot

    context: list[dict[str, str]] = []
    if audit_header:
        context.append({"type": "text", "value": audit_header})
    if aux_block:
        context.append({"type": "text", "value": aux_block})

    for idx, key in enumerate(ordered_states):
        prefix = raw_header if idx == 0 else ""
        context.append({"type": "text", "value": prefix + "\n".join(grouped_text[key])})
        if key in chosen_images:
            context.append({"type": "image", "value": chosen_images[key]})

    total_chars = sum(len(x["value"]) for x in context if x["type"] == "text")
    diagnostics = {
        "operating_point": operating_point,
        "gate_status": gate_status,
        "budget_chars": effective_budget,
        "total_chars": total_chars,
        "anchor_units": anchor_unit_count,
        "total_units": len(selected_units),
        "retained_states": [{"trajectory_id": t, "state_index": s} for t, s in ordered_states],
        "attached_images": len(chosen_images),
    }
    return context, diagnostics
