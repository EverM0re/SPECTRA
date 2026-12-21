"""DOM accessibility-tree parser for L1 structural units, UI inventories, and L2 state diffs."""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
from typing import Any

MAX_ATOMIC_CHARS = 7000
SOURCE_GAP = "\n[... source gap ...]\n"

STOPWORDS = frozenset(
    "a an the i am our my we you your is are was were be been being in on at of for to and or "
    "with from by as that this these those it its what which how when where who why do does did "
    "can could would should have has had me please answer final boxed wrap using based website "
    "portal dashboard system names name provide exact list following called question".split()
)

_WORD_RE = re.compile(r"[a-z0-9]+")
_ROLE_RE = re.compile(r"^\s*(?:\[[^\]]+\]\s+)?([A-Za-z][\w-]*)\b")
_QUOTED_RE = re.compile(r"`([^`]{2,80})`|\"([^\"]{2,80})\"|'([^']{2,80})'")
_ROOT_TITLE_RE = re.compile(r"RootWebArea\s+(['\"])(.*?)\1")
_HEADING_RE = re.compile(r"\bheading\s+(['\"])(.*?)\1")
_NODE_LABEL_RE = re.compile(r"^\s*(?:\[(\d+)\]\s+)?([A-Za-z][\w-]*)\s+(['\"])(.*?)\3(.*)$")
_ACTION_BID_RE = re.compile(r"\b(click|dblclick|fill|select_option|press|hover|focus|clear)\(\s*['\"](\d+)['\"]")
_TRUNCATION_CUE_RE = re.compile(r"\b(showing\s+\d+\s+to\s+\d+\s+of\s+\d+|next\s+page|load\s+more)\b", flags=re.I)


def tokenize(text: str) -> set[str]:
    return set(_WORD_RE.findall((text or "").casefold())) - STOPWORDS


def extract_quoted_terms(text: str) -> list[str]:
    out: list[str] = []
    for a, b, c in _QUOTED_RE.findall(text or ""):
        term = (a or b or c).strip()
        if len(term) >= 2 and term not in out:
            out.append(term)
    return out


def clean_preview(text: str, limit: int = 240) -> str:
    compact = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(compact) <= limit:
        return compact
    half = max(20, (limit - 5) // 2)
    return f"{compact[:half]} ... {compact[-half:]}"


def unit_signature(text: str) -> str:
    norm = re.sub(r"\[\d+\]\s*", "", (text or "").casefold())
    norm = re.sub(r"\s+", " ", norm).strip()
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()[:16]


def normalize_trajectory(raw_traj: dict[str, Any]) -> dict[str, Any]:
    """Normalize raw trajectory dictionaries into a uniform `states[i]['text']` schema."""
    traj = dict(raw_traj)
    states_out: list[dict[str, Any]] = []
    actions = list(traj.get("actions") or [])
    for idx, st in enumerate(raw_traj.get("states") or []):
        st_copy = dict(st)
        if not st_copy.get("text") and st_copy.get("accessibility_tree"):
            st_copy["text"] = st_copy["accessibility_tree"]
        st_copy["state_index"] = int(st_copy.get("state_index", idx))
        states_out.append(st_copy)
        if not raw_traj.get("actions") and st_copy.get("action"):
            actions.append(str(st_copy["action"]))
    traj["states"] = states_out
    traj["actions"] = actions
    return traj


def _parse_tree_lines(text: str) -> list[dict[str, Any]]:
    nodes: list[dict[str, Any]] = []
    pos = 0
    for line in text.splitlines(keepends=True):
        m = _ROLE_RE.match(line)
        nodes.append(
            {
                "start": pos,
                "end": pos + len(line),
                "raw": line,
                "depth": len(line) - len(line.lstrip(" \t")),
                "role": m.group(1).casefold() if m else "",
                "parent": None,
                "stop": len(line),
            }
        )
        pos += len(line)
    stack: list[int] = []
    for i, node in enumerate(nodes):
        while stack and nodes[stack[-1]]["depth"] >= node["depth"]:
            nodes[stack.pop()]["stop"] = i
        node["parent"] = stack[-1] if stack else None
        stack.append(i)
    for i in stack:
        nodes[i]["stop"] = len(nodes)
    return nodes


def _ancestors(nodes: list[dict[str, Any]], idx: int):
    cur = nodes[idx]["parent"]
    while cur is not None:
        yield cur
        cur = nodes[cur]["parent"]


def _subtree_span(nodes: list[dict[str, Any]], idx: int) -> tuple[int, int]:
    return nodes[idx]["start"], nodes[nodes[idx]["stop"] - 1]["end"]


def _merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(set(spans)):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def compute_symbolic_diff(prev_art: dict[str, Any], curr_art: dict[str, Any]) -> str:
    """Compute a concise deterministic L2 state-transition delta between consecutive states."""
    p_inv, c_inv = prev_art["inventory"], curr_art["inventory"]
    deltas: list[str] = []
    prev_surf = prev_art["page_title"] or prev_art["page_heading"] or "prior view"
    curr_surf = curr_art["page_title"] or curr_art["page_heading"] or "current view"
    deltas.append(f"From '{prev_surf}' performed `{curr_art['incoming_action']}` -> '{curr_surf}'")

    added_alerts = [a for a in c_inv["alerts_and_banners"] if a not in p_inv["alerts_and_banners"]]
    if added_alerts:
        deltas.append("New alerts/status: " + " | ".join(added_alerts[:3]))

    added_fields = [f for f in c_inv["form_fields"] if f not in p_inv["form_fields"]]
    if added_fields:
        deltas.append("Updated controls: " + "; ".join(added_fields[:5]))

    added_cols = [c for c in c_inv["table_columns"] if c not in p_inv["table_columns"]]
    if added_cols:
        deltas.append("Revealed table columns: " + ", ".join(added_cols[:6]))

    return " | ".join(deltas)


def extract_state_artifacts(
    trajectory: dict[str, Any],
    state_index: int,
    trajectories_root: Path | None = None,
) -> dict[str, Any]:
    """Parse one trajectory state into header-bound L1 units and observed UI control inventory."""
    states = trajectory["states"]
    state = states[state_index]
    ax_text = str(state.get("text") or "")
    tid = str(trajectory["id"])
    url = str(state.get("url") or "")
    incoming_action = str(state.get("action") or "")
    next_action = str(states[state_index + 1].get("action") or "") if state_index + 1 < len(states) else ""

    resolved_incoming = incoming_action
    prev_title = ""
    if state_index > 0 and incoming_action and incoming_action.lower() not in {"none", "<none>", "null"}:
        prev_text = str(states[state_index - 1].get("text") or "")
        m_prev = _ROOT_TITLE_RE.search(prev_text)
        prev_title = m_prev.group(2).strip() if m_prev else ""
        m_bid = _ACTION_BID_RE.search(incoming_action)
        if m_bid:
            bid = m_bid.group(2)
            for line in prev_text.splitlines():
                stripped = line.strip()
                if stripped.startswith(f"[{bid}] "):
                    resolved_incoming = f"{incoming_action}  # target: {clean_preview(stripped, 140)}"
                    break

    screenshot_path: str | None = None
    screenshot_rel = state.get("screenshot")
    if screenshot_rel:
        cand = Path(screenshot_rel)
        if not cand.is_absolute() and trajectories_root is not None:
            cand = (trajectories_root / screenshot_rel).resolve()
        if cand.exists():
            screenshot_path = str(cand)

    nodes = _parse_tree_lines(ax_text) if ax_text else []
    root_ids = [i for i, n in enumerate(nodes) if n["role"] == "rootwebarea"]
    root_idx = root_ids[-1] if root_ids else None
    page_title = ""
    if root_idx is not None:
        m_t = _ROOT_TITLE_RE.search(nodes[root_idx]["raw"])
        page_title = m_t.group(2).strip() if m_t else clean_preview(nodes[root_idx]["raw"], 120)

    heading_ids = [i for i, n in enumerate(nodes) if n["role"] == "heading" and (root_idx is None or i > root_idx)]
    page_heading = ""
    if heading_ids:
        m_h = _HEADING_RE.search(nodes[heading_ids[0]]["raw"])
        page_heading = m_h.group(2).strip() if m_h else clean_preview(nodes[heading_ids[0]]["raw"], 120)

    tabs_menus: list[str] = []
    form_fields: list[str] = []
    table_columns: list[str] = []
    buttons_links: list[str] = []
    alerts_banners: list[str] = []
    has_collapsed_containers = False

    for n in nodes:
        raw_line = n["raw"].strip()
        m_node = _NODE_LABEL_RE.match(raw_line)
        role = n["role"]
        label = m_node.group(4).strip() if m_node else ""
        attrs = m_node.group(5).strip() if m_node else ""
        if "expanded=false" in attrs.lower():
            has_collapsed_containers = True
        if role in {"alert", "status", "dialog"} and (label or raw_line):
            alerts_banners.append(clean_preview(raw_line, 120))
        if not label:
            continue
        clean_label = re.sub(r"[\ue000-\uf8ff]", "", label).strip()
        if not clean_label:
            continue
        if role in {"tab", "menuitem"} and clean_label not in tabs_menus and len(tabs_menus) < 20:
            tabs_menus.append(clean_label)
        elif role == "columnheader" and clean_label not in table_columns and len(table_columns) < 24:
            table_columns.append(clean_label)
        elif role in {"textbox", "searchbox", "combobox", "listbox", "checkbox", "radio", "spinbutton", "labeltext"}:
            flags = [
                flg
                for flg in ("required", "disabled", "readonly", "checked=True", "checked=False", "expanded=True")
                if flg.lower() in attrs.lower()
            ]
            val_m = re.search(r"value=(['\"])(.*?)\1", attrs)
            if val_m and val_m.group(2):
                flags.append(f"value='{clean_preview(val_m.group(2), 40)}'")
            desc = f"{role} '{clean_label}'" + (f" ({', '.join(flags)})" if flags else "")
            if desc not in form_fields and len(form_fields) < 28:
                form_fields.append(desc)
        elif role in {"button", "link"} and len(clean_label) <= 60:
            if clean_label.lower() not in {"image", "skip to content"} and len(buttons_links) < 24:
                entry = f"{role} '{clean_label}'"
                if entry not in buttons_links:
                    buttons_links.append(entry)

    has_pagination = bool(_TRUNCATION_CUE_RE.search(ax_text))

    header_prefix = f"[Trajectory {tid} | State {state_index} | URL: {url}"
    if page_title:
        header_prefix += f" | Title: {page_title}"
    if page_heading and page_heading != page_title:
        header_prefix += f" | Heading: {page_heading}"
    header_prefix += "]"
    if resolved_incoming and resolved_incoming.lower() not in {"none", "<none>", "null"}:
        header_prefix += f"\n- Action reaching State {state_index}: {resolved_incoming}"

    units: list[dict[str, Any]] = []
    if not nodes:
        if ax_text.strip():
            body = ax_text.strip()[:MAX_ATOMIC_CHARS]
            rendered = f"{header_prefix}\n{body}\n"
            units.append(
                {
                    "unit_id": f"{tid}:s{state_index}:u0",
                    "trajectory_id": tid,
                    "state_index": state_index,
                    "kind": "paragraph",
                    "page_title": page_title,
                    "page_heading": page_heading,
                    "text": body,
                    "rendered": rendered,
                    "chars": len(rendered),
                    "signature": unit_signature(body),
                }
            )
    else:
        title_spans = [(nodes[root_idx]["start"], nodes[root_idx]["end"])] if root_idx is not None else []
        if heading_ids:
            title_spans.append((nodes[heading_ids[0]]["start"], nodes[heading_ids[0]]["end"]))
        proposals: list[tuple[list[tuple[int, int]], str]] = []

        def propose(indices: list[int], kind: str) -> None:
            if not indices:
                return
            spans = list(title_spans) + [_subtree_span(nodes, i) for i in indices]
            first = min(indices)
            enclosing = next(
                (j for j in _ancestors(nodes, first) if nodes[j]["role"] in {"group", "fieldset", "region", "main"}),
                None,
            )
            if enclosing is not None:
                local_h = next((j for j in range(enclosing + 1, first) if nodes[j]["role"] == "heading"), None)
                if local_h is not None:
                    spans.append((nodes[local_h]["start"], nodes[local_h]["end"]))
            merged = _merge_spans(spans)
            if sum(b - a for a, b in merged) <= MAX_ATOMIC_CHARS:
                proposals.append((merged, kind))

        control_roles = {"textbox", "searchbox", "combobox", "listbox", "checkbox", "radio", "spinbutton"}
        for i, n in enumerate(nodes):
            role = n["role"]
            desc = nodes[i : n["stop"]]
            if role in {"listbox", "combobox", "tablist", "list"}:
                if any(d["role"] in {"option", "tab", "listitem"} for d in desc[1:]):
                    propose([i], "choice_group" if role in {"listbox", "combobox"} else "ordered_list")
            elif role in {"group", "fieldset"}:
                if any(d["role"] in {"checkbox", "radio"} for d in desc):
                    propose([i], "choice_group")

        # Bind table column headers to every extracted data row.
        for i, n in enumerate(nodes):
            if n["role"] != "row":
                continue
            desc = nodes[i : n["stop"]]
            if any(d["role"] == "row" for d in desc[1:]):
                continue
            if any(d["role"] in control_roles for d in desc):
                propose([i], "field_group")
                continue
            table = next((j for j in _ancestors(nodes, i) if nodes[j]["role"] in {"table", "grid", "layouttable"}), None)
            if table is None:
                continue
            headers = [
                j
                for j in range(table + 1, nodes[table]["stop"])
                if nodes[j]["role"] == "row" and any(x["role"] == "columnheader" for x in nodes[j : nodes[j]["stop"]])
            ]
            if headers and not any(d["role"] == "columnheader" for d in desc):
                propose(headers + [i], "table_row")
            elif any(d["role"] == "columnheader" for d in desc):
                propose([i], "table_header")

        for i, n in enumerate(nodes):
            if n["role"] not in control_roles | {"button", "link", "heading", "note", "alert", "status"}:
                continue
            protected = next(
                (
                    j
                    for j in _ancestors(nodes, i)
                    if nodes[j]["role"] in {"listbox", "combobox", "tablist", "list", "group", "fieldset", "row"}
                    and (_subtree_span(nodes, j)[1] - _subtree_span(nodes, j)[0]) <= MAX_ATOMIC_CHARS - 400
                ),
                None,
            )
            if protected is not None:
                p_role = nodes[protected]["role"]
                p_kind = (
                    "choice_group"
                    if p_role in {"listbox", "combobox", "group", "fieldset"}
                    else "ordered_list"
                    if p_role in {"list", "tablist"}
                    else "field_group"
                )
                propose([protected], p_kind)
                continue
            idxs = [i]
            if i > 0 and nodes[i - 1]["role"] in {"statictext", "labeltext", "heading", "legend"}:
                idxs.insert(0, i - 1)
            propose(idxs, "field_group" if n["role"] in control_roles else "paragraph")

        seen_spans: set[tuple[tuple[int, int], ...]] = set()
        for spans, kind in proposals:
            key = tuple(spans)
            if key in seen_spans:
                continue
            seen_spans.add(key)
            body = SOURCE_GAP.join(ax_text[a:b].rstrip("\n") for a, b in spans)
            rendered = f"{header_prefix}\n{body}\n"
            units.append(
                {
                    "unit_id": f"{tid}:s{state_index}:u{len(units)}",
                    "trajectory_id": tid,
                    "state_index": state_index,
                    "kind": kind,
                    "page_title": page_title,
                    "page_heading": page_heading,
                    "text": body,
                    "rendered": rendered,
                    "chars": len(rendered),
                    "signature": unit_signature(body),
                }
            )
        if not units and ax_text.strip():
            body = ax_text.strip()[:MAX_ATOMIC_CHARS]
            rendered = f"{header_prefix}\n{body}\n"
            units.append(
                {
                    "unit_id": f"{tid}:s{state_index}:u0",
                    "trajectory_id": tid,
                    "state_index": state_index,
                    "kind": "paragraph",
                    "page_title": page_title,
                    "page_heading": page_heading,
                    "text": body,
                    "rendered": rendered,
                    "chars": len(rendered),
                    "signature": unit_signature(body),
                }
            )

    if state_index > 0 and resolved_incoming and resolved_incoming.lower() not in {"none", "<none>", "null"}:
        trans_body = (
            f"Observed Transition: State {state_index - 1} ({prev_title or 'prior view'}) "
            f"--> Action: {resolved_incoming} "
            f"--> State {state_index} ({page_title or 'current view'}"
            + (f" / {page_heading}" if page_heading and page_heading != page_title else "")
            + f", URL: {url})"
        )
        rendered_t = f"[Trajectory {tid} | Transition {state_index - 1}->{state_index}]\n{trans_body}\n"
        units.append(
            {
                "unit_id": f"{tid}:s{state_index}:transition",
                "trajectory_id": tid,
                "state_index": state_index,
                "kind": "action_transition",
                "page_title": page_title,
                "page_heading": page_heading,
                "text": trans_body,
                "rendered": rendered_t,
                "chars": len(rendered_t),
                "signature": unit_signature(trans_body),
            }
        )

    return {
        "trajectory_id": tid,
        "state_index": state_index,
        "url": url,
        "page_title": page_title,
        "page_heading": page_heading,
        "incoming_action": resolved_incoming,
        "next_action": next_action,
        "screenshot": screenshot_path,
        "has_pagination": has_pagination,
        "has_collapsed_containers": has_collapsed_containers,
        "inventory": {
            "table_columns": table_columns,
            "form_fields": form_fields,
            "tabs_and_menus": tabs_menus,
            "buttons_and_links": buttons_links,
            "alerts_and_banners": alerts_banners,
        },
        "units": units,
    }
