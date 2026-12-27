"""SPECTRA: Self-Contained Official LongMemEval-V2 Memory Module (`small` & `medium` tiers).

Paper: SPECTRA: Structured Pointer Evidence Compilation over Trajectories for Long-Horizon Agentic Memory
Repository: https://github.com/EverM0re/SPECTRA

Supports all six official leaderboard operating configurations out-of-the-box:
  - `small` (`window_radius=0`):
      * `fast`: 0-controller hybrid L0/L1/L2 seed retrieval + 28K verbatim packing
      * `balanced`: K<=2 budget-conditioned 4B pointer navigation + 28K completeness-gated packing
      * `thorough`: K<=3 budget-conditioned 4B pointer navigation + 28K/48K exception-aware dual-budget packing
  - `medium` (`window_radius=1`, 3-step transition-window indexing):
      * `fast`: 0-controller hybrid L0/L1/L2 seed retrieval + 88K verbatim packing
      * `balanced`: K<=2 dual-disjoint 4B pointer navigation + 88K completeness-gated packing
      * `thorough`: K<=3 dual-disjoint 4B pointer navigation + 88K completeness-gated packing
"""
from __future__ import annotations

import base64
from collections import Counter, defaultdict
import hashlib
import json
import math
import mimetypes
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import uuid

import numpy as np


# ============================================================================
# Bundled from spectra/clients.py
# ============================================================================
EMBEDDING_QUERY_INSTRUCTION = (
    "Given a question about past agent trajectories, retrieve relevant memory entries that help answer it."
)

READER_SYSTEM_PROMPT = (
    "You are an experienced operator analyzing historical web and enterprise workflow logs. "
    "Answer strictly from the supplied trajectory evidence without executing actions. "
    "Place the final answer inside \\boxed{}. If the evidence is insufficient, output \\boxed{UNKNOWN}. "
    "If the question presupposes a false UI premise, explain the specific false premise inside \\boxed{}."
)


def encode_image_part(image_path: str | Path) -> dict[str, Any]:
    """Encode a local image file as an OpenAI vision content block."""
    path = Path(image_path)
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}


class EmbeddingClient:
    """Thread-safe /v1/embeddings client with L2 normalization and query caching."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str = "Qwen/Qwen3-Embedding-8B",
        api_key: str | None = None,
        timeout: int = 120,
    ) -> None:
        self.base_url = (base_url or os.environ.get("SPECTRA_EMBEDDING_URL", "http://127.0.0.1:8001/v1")).rstrip("/")
        self.model = model
        self.api_key = api_key or os.environ.get("SPECTRA_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
        self.timeout = timeout
        self._cache: dict[str, np.ndarray] = {}
        self._lock = threading.Lock()

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def embed_documents(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        chunks: list[np.ndarray] = []
        url = f"{self.base_url}/embeddings"
        for start in range(0, len(texts), batch_size):
            batch = [t[:14000] if len(t) > 14000 else (t or " ") for t in texts[start : start + batch_size]]
            payload = json.dumps({"model": self.model, "input": batch}).encode("utf-8")
            req = Request(url, payload, self._headers())
            with urlopen(req, timeout=self.timeout) as resp:
                data = json.load(resp)
            rows = sorted(data["data"], key=lambda x: x["index"])
            arr = np.asarray([r["embedding"] for r in rows], dtype=np.float32)
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms = np.where(norms > 0, norms, 1.0)
            chunks.append(arr / norms)
        return np.concatenate(chunks, axis=0).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        formatted = f"Instruct: {EMBEDDING_QUERY_INSTRUCTION}\nQuery:{query.strip()}"[:12000]
        with self._lock:
            if formatted in self._cache:
                return self._cache[formatted]
        vec = self.embed_documents([formatted], batch_size=1)[0]
        with self._lock:
            self._cache[formatted] = vec
        return vec


class ChatCompletionClient:
    """Minimal OpenAI-compatible /v1/chat/completions client."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str = "Qwen/Qwen3.5-4B",
        api_key: str | None = None,
        timeout: int = 300,
    ) -> None:
        self.base_url = (base_url or os.environ.get("SPECTRA_NAVIGATOR_URL", "http://127.0.0.1:8002/v1")).rstrip("/")
        self.model = model
        self.api_key = api_key or os.environ.get("SPECTRA_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
        self.timeout = timeout

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        seed: int = 17,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "seed": seed,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if extra:
            payload.update(extra)
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        started = time.perf_counter()
        url = f"{self.base_url}/chat/completions"
        for attempt in range(3):
            try:
                req = Request(url, json.dumps(payload).encode("utf-8"), headers)
                with urlopen(req, timeout=self.timeout) as resp:
                    data = json.load(resp)
                break
            except HTTPError as exc:
                detail = exc.read().decode(errors="replace")[:1000]
                if exc.code < 500 or attempt == 2:
                    raise RuntimeError(f"Chat endpoint HTTP {exc.code}: {detail}") from exc
                time.sleep(attempt + 1)

        msg = data["choices"][0]["message"]
        return {
            "text": msg.get("content") or "",
            "usage": data.get("usage") or {},
            "seconds": time.perf_counter() - started,
            "finish_reason": data["choices"][0].get("finish_reason"),
        }

    def answer_with_context(
        self,
        question: str,
        context_items: list[dict[str, str]],
        *,
        query_image: str | None = None,
        max_tokens: int = 2048,
        seed: int = 17,
    ) -> dict[str, Any]:
        parts: list[dict[str, Any]] = []
        for item in context_items:
            if item["type"] == "text":
                parts.append({"type": "text", "text": item["value"]})
            elif Path(item["value"]).exists():
                parts.append(encode_image_part(item["value"]))
        parts.append({"type": "text", "text": f"Question:\n{question}"})
        if query_image and Path(query_image).exists():
            parts.append(encode_image_part(query_image))
        messages = [
            {"role": "system", "content": READER_SYSTEM_PROMPT},
            {"role": "user", "content": parts},
        ]
        return self.chat(messages, max_tokens=max_tokens, seed=seed)


# ============================================================================
# Bundled from spectra/dom_parser.py
# ============================================================================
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


# ============================================================================
# Bundled from spectra/store.py
# ============================================================================
def score_units_for_query(query: str, units: list[dict[str, Any]]) -> list[tuple[float, dict[str, Any]]]:
    """Rank structural units within a state by lexical IDF, exact phrases, and UI role cues."""
    if not units:
        return []
    q_words = tokenize(query)
    q_low = (query or "").casefold()
    phrases = [p.casefold() for p in extract_quoted_terms(query)]
    sets = [tokenize(u["text"]) for u in units]
    df = Counter(t for ws in sets for t in sorted(q_words & ws))
    scored: list[tuple[float, int, dict[str, Any]]] = []

    for idx, (u, ws) in enumerate(zip(units, sets)):
        score = math.fsum(1.0 + math.log((len(units) + 1.0) / (df[t] + 1.0)) for t in sorted(q_words & ws))
        title_toks = tokenize(f"{u.get('page_title', '')} {u.get('page_heading', '')}")
        score += 0.4 * len(q_words & title_toks)
        u_low = u["text"].casefold()
        for ph in phrases:
            if ph in u_low:
                score += 2.5
        kind = u["kind"]
        if re.search(r"\b(option|checkbox|radio|dropdown|select|filter)\b", q_low) and kind == "choice_group":
            score += 1.5
        if re.search(r"\b(tab|menu|order|list|item|link)\b", q_low) and kind == "ordered_list":
            score += 1.5
        if re.search(r"\b(column|row|table|header|cell)\b", q_low) and kind in {"table_row", "table_header"}:
            score += 1.5
        if re.search(r"\b(click|step|workflow|action|after|before|submit)\b", q_low) and kind == "action_transition":
            score += 1.5
        if re.search(r"\b(field|input|form|value|default|mandatory|required)\b", q_low) and kind == "field_group":
            score += 1.5
        scored.append((score, -idx, u))

    scored.sort(key=lambda item: (-item[0], -item[1]))
    return [(s, u) for s, _, u in scored]


class TrajectoryStore:
    """Offline three-layer trajectory index with hybrid dense + sparse retrieval."""

    def __init__(
        self,
        *,
        domain: str = "web",
        trajectories_root: str | Path | None = None,
        embedder: EmbeddingClient | None = None,
        cache_dir: str | Path | None = None,
        window_radius: int = 0,
        hybrid_alpha: float = 0.65,
    ) -> None:
        self.domain = domain
        self.trajectories_root = Path(trajectories_root) if trajectories_root else None
        self.embedder = embedder
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.window_radius = max(0, int(window_radius))
        self.hybrid_alpha = float(hybrid_alpha)

        self.trajectory_ids: list[str] = []
        self.allowed_set: set[str] = set()
        self.trajectories: dict[str, dict[str, Any]] = {}
        self._state_cache: dict[tuple[str, int], dict[str, Any]] = {}

        self.manifests: list[dict[str, Any]] = []
        self.manifest_tokens: list[set[str]] = []
        self.raw_entries: list[dict[str, Any]] = []
        self.raw_tokens: list[set[str]] = []
        self.raw_titles: list[str] = []
        self.event_entries: list[dict[str, Any]] = []
        self.event_tokens: list[set[str]] = []
        self.note_entries: list[dict[str, Any]] = []
        self.note_tokens: list[set[str]] = []

        self._raw_vec_chunks: list[np.ndarray] = []
        self._event_vec_chunks: list[np.ndarray] = []
        self._note_vec_chunks: list[np.ndarray] = []

        self.raw_embeddings = np.zeros((0, 1), dtype=np.float32)
        self.event_embeddings = np.zeros((0, 1), dtype=np.float32)
        self.note_embeddings = np.zeros((0, 1), dtype=np.float32)
        self._raw_df: Counter[str] = Counter()
        self._event_df: Counter[str] = Counter()
        self._note_df: Counter[str] = Counter()
        self._manifest_df: Counter[str] = Counter()
        self._finalized = False

    def get_state_artifacts(self, trajectory_id: str, state_index: int) -> dict[str, Any]:
        if trajectory_id not in self.allowed_set:
            raise KeyError(f"Trajectory '{trajectory_id}' is outside the permitted haystack.")
        traj = self.trajectories[trajectory_id]
        if not 0 <= state_index < len(traj["states"]):
            raise IndexError(f"State {state_index} out of bounds for trajectory '{trajectory_id}'.")
        key = (trajectory_id, state_index)
        if key not in self._state_cache:
            self._state_cache[key] = extract_state_artifacts(traj, state_index, self.trajectories_root)
        return self._state_cache[key]

    def _window_observation_text(self, traj: dict[str, Any], center_idx: int) -> str:
        states = traj["states"]
        if self.window_radius <= 0:
            return str(states[center_idx].get("text") or "")[:6000]
        s0 = max(0, center_idx - self.window_radius)
        s1 = min(len(states), center_idx + self.window_radius + 1)
        parts = [f"State {si}\n{str(states[si].get('text') or '')[:3500]}" for si in range(s0, s1)]
        return "\n\n".join(parts)[:10000]

    def _embed_or_load(self, tid: str, kind: str, texts: list[str]) -> np.ndarray | None:
        if self.embedder is None or not texts:
            return None
        if self.cache_dir is not None:
            slug = self.embedder.model.replace("/", "__")
            npy_path = self.cache_dir / slug / f"r{self.window_radius}" / tid / f"{kind}.npy"
            if npy_path.exists():
                arr = np.load(npy_path)
                if len(arr) == len(texts):
                    return arr
            vecs = self.embedder.embed_documents(texts)
            npy_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(npy_path, vecs)
            return vecs
        return self.embedder.embed_documents(texts)

    def insert_trajectory(
        self,
        raw_traj: dict[str, Any],
        *,
        static_notes: list[dict[str, Any]] | None = None,
    ) -> None:
        """Index a single trajectory into L0 manifests, L1 structural states, and L2 symbolic diffs."""
        traj = normalize_trajectory(raw_traj)
        tid = str(traj["id"])
        if tid in self.allowed_set:
            return
        self._finalized = False
        self.trajectory_ids.append(tid)
        self.allowed_set.add(tid)
        self.trajectories[tid] = traj

        visited_surfaces: list[str] = []
        collected_alerts: list[str] = []
        key_actions: list[str] = []
        rich_controls: list[str] = []
        raw_texts_for_emb: list[str] = []
        traj_events: list[dict[str, Any]] = []

        for idx, st in enumerate(traj["states"]):
            art = self.get_state_artifacts(tid, idx)
            title_str = f"{art['page_title']} {art['page_heading']}".strip()
            for surf in (art["page_title"], art["page_heading"]):
                if surf and surf not in visited_surfaces:
                    visited_surfaces.append(surf)

            inv = art["inventory"]
            for al in inv["alerts_and_banners"]:
                al_c = clean_preview(al, 140)
                if al_c and al_c not in collected_alerts:
                    collected_alerts.append(al_c)
            for col in inv["table_columns"][:6]:
                tag = f"col:{col}"
                if tag not in rich_controls and len(rich_controls) < 12:
                    rich_controls.append(tag)
            for fld in inv["form_fields"][:6]:
                tag = f"field:{fld}"
                if tag not in rich_controls and len(rich_controls) < 12:
                    rich_controls.append(tag)

            act = str(st.get("action") or "")
            obs_text = self._window_observation_text(traj, idx)
            row = {
                "trajectory_id": tid,
                "center_state_index": idx,
                "goal": str(traj.get("goal") or ""),
                "slice_action_sequence": act,
            }
            self.raw_entries.append(row)
            self.raw_titles.append(title_str)
            self.raw_tokens.append(tokenize(f"{row['goal']} {title_str} {act} {obs_text}"))
            raw_texts_for_emb.append(
                f"Goal: {row['goal']}\nSurface: {title_str}\nAction: {act}\nObservation:\n{obs_text}"
            )

            if idx > 0 and art["incoming_action"] and art["incoming_action"].lower() not in {"none", "<none>", "null"}:
                prev_art = self.get_state_artifacts(tid, idx - 1)
                if len(key_actions) < 8:
                    key_actions.append(clean_preview(art["incoming_action"], 110))
                traj_events.append(
                    {
                        "entry_id": f"{tid}:ev:{idx - 1}->{idx}",
                        "trajectory_id": tid,
                        "pre_state_index": idx - 1,
                        "post_state_index": idx,
                        "outcome": str(traj.get("outcome") or "unknown"),
                        "goal": str(traj.get("goal") or ""),
                        "local_action": art["incoming_action"],
                        "description": compute_symbolic_diff(prev_art, art),
                    }
                )

        manifest_row = {
            "trajectory_id": tid,
            "goal": str(traj.get("goal") or ""),
            "outcome": str(traj.get("outcome") or "unknown"),
            "start_url": str(traj.get("start_url") or ""),
            "state_count": len(traj["states"]),
            "visited_surfaces": visited_surfaces[:10],
            "actions_preview": key_actions[:8],
        }
        self.manifests.append(manifest_row)
        self.manifest_tokens.append(
            tokenize(f"{manifest_row['goal']} {' '.join(visited_surfaces[:10])} {' '.join(key_actions[:8])}")
        )

        traj_notes = list(static_notes or [])
        if not traj_notes:
            outcome_str = str(traj.get("outcome") or "unknown").lower()
            traj_notes.append(
                {
                    "entry_id": f"{tid}:note:procedure",
                    "trajectory_id": tid,
                    "note_type": "procedure",
                    "title": clean_preview(traj.get("goal") or f"Workflow {tid}", 120),
                    "content": (
                        f"Goal: {clean_preview(traj.get('goal') or '', 180)} | Outcome: {outcome_str}\n"
                        f"Visited UI surfaces: {' -> '.join(visited_surfaces[:8])}\n"
                        f"Key actions: {' ; '.join(key_actions[:6])}\n"
                        f"Observed UI controls: {', '.join(rich_controls[:10])}"
                    ).strip(),
                }
            )
            if outcome_str == "failure" or collected_alerts:
                traj_notes.append(
                    {
                        "entry_id": f"{tid}:note:hint",
                        "trajectory_id": tid,
                        "note_type": "hint",
                        "title": f"Troubleshooting / Gotcha Note: {clean_preview(traj.get('goal') or tid, 100)}",
                        "content": (
                            f"Task outcome: {outcome_str} on goal '{clean_preview(traj.get('goal') or '', 150)}'. "
                            f"Final surface: '{visited_surfaces[-1] if visited_surfaces else 'unknown'}'. "
                            + (f"Observed alerts: {' | '.join(collected_alerts[:4])}. " if collected_alerts else "")
                            + f"Last actions: {' -> '.join(key_actions[-3:])}"
                        ).strip(),
                    }
                )

        event_texts = []
        for ev in traj_events:
            self.event_entries.append(ev)
            txt_ev = f"{ev.get('goal', '')} {ev.get('local_action', '')} {ev.get('description', '')}"
            self.event_tokens.append(tokenize(txt_ev))
            event_texts.append(txt_ev)

        note_texts = []
        for nt in traj_notes:
            self.note_entries.append(nt)
            txt_nt = nt.get("note_text") or f"{nt.get('title', '')}\n{nt.get('content', '')}"
            self.note_tokens.append(tokenize(txt_nt))
            note_texts.append(txt_nt)

        r_vecs = self._embed_or_load(tid, "raw", raw_texts_for_emb)
        if r_vecs is not None:
            self._raw_vec_chunks.append(r_vecs)
        e_vecs = self._embed_or_load(tid, "events", event_texts)
        if e_vecs is not None:
            self._event_vec_chunks.append(e_vecs)
        n_vecs = self._embed_or_load(tid, "notes", note_texts)
        if n_vecs is not None:
            self._note_vec_chunks.append(n_vecs)

    @staticmethod
    def _build_df(doc_sets: list[set[str]]) -> Counter[str]:
        df: Counter[str] = Counter()
        for ws in doc_sets:
            for tok in ws:
                df[tok] += 1
        return df

    def finalize(self) -> None:
        if self._finalized:
            return
        if self._raw_vec_chunks:
            dim = self._raw_vec_chunks[0].shape[1]
            self.raw_embeddings = np.concatenate(self._raw_vec_chunks, axis=0).astype(np.float32)
            self.event_embeddings = (
                np.concatenate(self._event_vec_chunks, axis=0).astype(np.float32)
                if self._event_vec_chunks
                else np.zeros((0, dim), dtype=np.float32)
            )
            self.note_embeddings = (
                np.concatenate(self._note_vec_chunks, axis=0).astype(np.float32)
                if self._note_vec_chunks
                else np.zeros((0, dim), dtype=np.float32)
            )
        self._raw_df = self._build_df(self.raw_tokens)
        self._event_df = self._build_df(self.event_tokens)
        self._note_df = self._build_df(self.note_tokens)
        self._manifest_df = self._build_df(self.manifest_tokens)
        self._finalized = True

    @staticmethod
    def _lexical_rank(
        query: str,
        doc_tokens: list[set[str]],
        df: Counter[str],
        extra_texts: list[str] | None = None,
    ) -> np.ndarray:
        q_words = tokenize(query)
        phrases = [p.casefold() for p in extract_quoted_terms(query)]
        n_docs = max(1, len(doc_tokens))
        scores = np.zeros(len(doc_tokens), dtype=np.float32)
        for i, ws in enumerate(doc_tokens):
            overlap = q_words & ws
            s = math.fsum(1.0 + math.log((n_docs + 1.0) / (df[t] + 1.0)) for t in sorted(overlap))
            if extra_texts:
                ext_low = extra_texts[i].casefold()
                s += 0.45 * len(q_words & tokenize(extra_texts[i]))
                for ph in phrases:
                    if ph in ext_low:
                        s += 3.0
            scores[i] = s
        return scores

    def _hybrid_scores(
        self,
        query: str,
        embeddings: np.ndarray,
        doc_tokens: list[set[str]],
        df: Counter[str],
        extra_texts: list[str] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.finalize()
        lex = self._lexical_rank(query, doc_tokens, df, extra_texts=extra_texts)
        if not len(lex):
            empty = np.zeros(0, dtype=np.float32)
            return empty, empty, empty
        lex_order = np.argsort(-lex, kind="mergesort")
        lex_ranks = np.empty(len(lex), dtype=np.int32)
        lex_ranks[lex_order] = np.arange(len(lex), dtype=np.int32)

        if self.embedder is not None and len(embeddings) == len(doc_tokens):
            q_vec = self.embedder.embed_query(query)
            dense = embeddings @ q_vec
            dense_order = np.argsort(-dense, kind="mergesort")
            dense_ranks = np.empty(len(dense), dtype=np.int32)
            dense_ranks[dense_order] = np.arange(len(dense), dtype=np.int32)
            a = self.hybrid_alpha
            fused = a / (20.0 + dense_ranks) + (1.0 - a) / (20.0 + lex_ranks)
            max_lex = float(np.max(lex)) if np.max(lex) > 0 else 1.0
            fused = fused + 0.005 * (lex / max_lex) + 0.005 * np.maximum(0.0, dense)
        else:
            max_lex = float(np.max(lex)) if np.max(lex) > 0 else 1.0
            dense = np.zeros(len(lex), dtype=np.float32)
            fused = 1.0 / (20.0 + lex_ranks) + 0.01 * (lex / max_lex)
        return fused, dense, lex

    def search_manifest(self, query: str, outcome_filter: str = "any", top_k: int = 6) -> list[dict[str, Any]]:
        """Search L0 session manifests by task goal, visited UI surfaces, and outcome."""
        self.finalize()
        top_k = max(1, min(12, int(top_k)))
        extra = [f"{m['goal']} {' '.join(m['visited_surfaces'])}" for m in self.manifests]
        lex = self._lexical_rank(query, self.manifest_tokens, self._manifest_df, extra_texts=extra)

        traj_dense: dict[str, float] = defaultdict(lambda: 0.0)
        if self.embedder is not None and len(self.raw_embeddings) == len(self.raw_entries):
            q_vec = self.embedder.embed_query(query)
            sims = self.raw_embeddings @ q_vec
            for entry, sim in zip(self.raw_entries, sims):
                tid = entry["trajectory_id"]
                if float(sim) > traj_dense[tid]:
                    traj_dense[tid] = float(sim)

        max_lex = float(np.max(lex)) if len(lex) and np.max(lex) > 0 else 1.0
        scored: list[tuple[float, int]] = []
        for i, m in enumerate(self.manifests):
            if outcome_filter in {"success", "failure"} and m["outcome"] != outcome_filter:
                continue
            d_score = traj_dense[m["trajectory_id"]]
            combined = (0.55 * d_score + 0.45 * (float(lex[i]) / max_lex)) if self.embedder else (float(lex[i]) / max_lex)
            scored.append((combined, i))

        scored.sort(key=lambda x: (-x[0], self.manifests[x[1]]["trajectory_id"]))
        return [
            {
                "trajectory_id": self.manifests[idx]["trajectory_id"],
                "score": round(float(sc), 4),
                "outcome": self.manifests[idx]["outcome"],
                "state_count": self.manifests[idx]["state_count"],
                "goal": clean_preview(self.manifests[idx]["goal"], 200),
                "visited_surfaces": self.manifests[idx]["visited_surfaces"][:8],
                "actions_preview": self.manifests[idx]["actions_preview"][:5],
            }
            for sc, idx in scored[:top_k]
        ]

    def search_states(
        self,
        query: str,
        top_k: int = 8,
        outcome_filter: str = "any",
        exclude_trajectories: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Search L1 header-bound structural state units and control inventories."""
        self.finalize()
        top_k = max(1, min(14, int(top_k)))
        excluded = set(exclude_trajectories or [])
        fused, dense, lex = self._hybrid_scores(
            query, self.raw_embeddings, self.raw_tokens, self._raw_df, extra_texts=self.raw_titles
        )
        results: list[dict[str, Any]] = []
        seen_surfaces: Counter[tuple[str, str, str]] = Counter()
        for idx in np.argsort(-fused, kind="mergesort"):
            entry = self.raw_entries[int(idx)]
            tid = entry["trajectory_id"]
            if tid in excluded:
                continue
            outcome = self.trajectories[tid].get("outcome", "unknown")
            if outcome_filter in {"success", "failure"} and outcome != outcome_filter:
                continue
            s_idx = int(entry["center_state_index"])
            art = self.get_state_artifacts(tid, s_idx)
            surf_key = (art["page_title"], art["page_heading"], art["url"])
            if seen_surfaces[surf_key] >= 2:
                continue
            seen_surfaces[surf_key] += 1

            ranked_units = score_units_for_query(query, art["units"])
            results.append(
                {
                    "trajectory_id": tid,
                    "state_index": s_idx,
                    "total_states": len(self.trajectories[tid]["states"]),
                    "outcome": outcome,
                    "hybrid_score": round(float(fused[idx]), 5),
                    "dense_sim": round(float(dense[idx]), 4),
                    "lexical_score": round(float(lex[idx]), 2),
                    "goal": clean_preview(entry.get("goal", ""), 160),
                    "url": clean_preview(art["url"], 140),
                    "page_title": art["page_title"],
                    "page_heading": art["page_heading"],
                    "incoming_action": clean_preview(art["incoming_action"], 130),
                    "has_screenshot": bool(art["screenshot"]),
                    "top_units_preview": [f"[{u['kind']}] {clean_preview(u['text'], 180)}" for _, u in ranked_units[:3]],
                }
            )
            if len(results) >= top_k:
                break
        return results

    def search_transitions_and_notes(
        self,
        query: str,
        top_k_events: int = 5,
        top_k_notes: int = 4,
    ) -> dict[str, list[dict[str, Any]]]:
        """Search L2 symbolic state-transition diffs and source-linked workflow/gotcha notes."""
        self.finalize()
        top_k_events = max(0, min(10, int(top_k_events)))
        top_k_notes = max(0, min(8, int(top_k_notes)))

        events_out: list[dict[str, Any]] = []
        if top_k_events and self.event_entries:
            e_fused, e_dense, _ = self._hybrid_scores(
                query, self.event_embeddings, self.event_tokens, self._event_df
            )
            for idx in np.argsort(-e_fused, kind="mergesort")[:top_k_events]:
                ev = self.event_entries[int(idx)]
                events_out.append(
                    {
                        "entry_id": ev["entry_id"],
                        "trajectory_id": ev["trajectory_id"],
                        "pre_state": ev.get("pre_state_index"),
                        "post_state": ev.get("post_state_index"),
                        "outcome": ev.get("outcome", "unknown"),
                        "score": round(float(e_fused[idx]), 5),
                        "dense_sim": round(float(e_dense[idx]), 4),
                        "action": clean_preview(ev.get("local_action", ""), 150),
                        "description": clean_preview(ev.get("description", ""), 360),
                    }
                )

        notes_out: list[dict[str, Any]] = []
        if top_k_notes and self.note_entries:
            n_extra = [f"{n.get('title', '')} {n.get('description', '')}" for n in self.note_entries]
            n_fused, n_dense, _ = self._hybrid_scores(
                query, self.note_embeddings, self.note_tokens, self._note_df, extra_texts=n_extra
            )
            for idx in np.argsort(-n_fused, kind="mergesort")[:top_k_notes]:
                nt = self.note_entries[int(idx)]
                notes_out.append(
                    {
                        "entry_id": nt["entry_id"],
                        "trajectory_id": nt["trajectory_id"],
                        "note_type": nt.get("note_type"),
                        "score": round(float(n_fused[idx]), 5),
                        "dense_sim": round(float(n_dense[idx]), 4),
                        "title": clean_preview(nt.get("title", ""), 140),
                        "content": clean_preview(nt.get("content", ""), 420),
                    }
                )
        return {"events": events_out, "notes": notes_out}

    def inspect_span(
        self,
        trajectory_id: str,
        start_state: int,
        end_state: int | None = None,
        focus_query: str = "",
    ) -> dict[str, Any]:
        """Zoom into 1..3 contiguous states with observed UI control inventories and structural units."""
        self.finalize()
        if trajectory_id not in self.allowed_set:
            return {"error": f"Unknown or unpermitted trajectory_id: {trajectory_id}"}
        traj = self.trajectories[trajectory_id]
        n_states = len(traj["states"])
        s0 = max(0, min(n_states - 1, int(start_state)))
        s1 = s0 if end_state is None else max(s0, min(n_states - 1, int(end_state)))
        if s1 - s0 > 2:
            s1 = s0 + 2

        inspected_states: list[dict[str, Any]] = []
        for s in range(s0, s1 + 1):
            art = self.get_state_artifacts(trajectory_id, s)
            ranked = score_units_for_query(focus_query, art["units"]) if focus_query else [(1.0, u) for u in art["units"]]
            excerpts: list[dict[str, str]] = []
            used_chars = 0
            for _, u in ranked:
                if len(excerpts) >= 6 or used_chars + len(u["text"]) > 3400:
                    continue
                excerpts.append({"unit_id": u["unit_id"], "kind": u["kind"], "text": u["text"][:1400]})
                used_chars += len(u["text"])
            inspected_states.append(
                {
                    "state_index": s,
                    "url": art["url"],
                    "page_title": art["page_title"],
                    "page_heading": art["page_heading"],
                    "incoming_action": art["incoming_action"],
                    "next_action": art["next_action"],
                    "has_screenshot": bool(art["screenshot"]),
                    "closed_set_inventory": art["inventory"],
                    "structural_units": excerpts,
                }
            )
        return {
            "trajectory_id": trajectory_id,
            "goal": clean_preview(traj.get("goal", ""), 200),
            "outcome": traj.get("outcome", "unknown"),
            "total_states": n_states,
            "inspected_range": [s0, s1],
            "states": inspected_states,
        }

    def save(self, directory: str | Path) -> None:
        """Persist trajectories and cached dense embeddings to disk."""
        self.finalize()
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        with (out / "trajectories.jsonl").open("w", encoding="utf-8") as f:
            for tid in self.trajectory_ids:
                f.write(json.dumps(self.trajectories[tid], ensure_ascii=False) + "\n")
        meta = {
            "domain": self.domain,
            "window_radius": self.window_radius,
            "hybrid_alpha": self.hybrid_alpha,
        }
        (out / "store_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(
        cls,
        directory: str | Path,
        *,
        embedder: EmbeddingClient | None = None,
        trajectories_root: str | Path | None = None,
        cache_dir: str | Path | None = None,
    ) -> "TrajectoryStore":
        src = Path(directory)
        meta = json.loads((src / "store_meta.json").read_text(encoding="utf-8"))
        store = cls(
            domain=meta.get("domain", "web"),
            trajectories_root=trajectories_root,
            embedder=embedder,
            cache_dir=cache_dir,
            window_radius=int(meta.get("window_radius", 0)),
            hybrid_alpha=float(meta.get("hybrid_alpha", 0.65)),
        )
        for line in (src / "trajectories.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                store.insert_trajectory(json.loads(line))
        store.finalize()
        return store


# ============================================================================
# Bundled from spectra/navigator.py
# ============================================================================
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


# ============================================================================
# Bundled from spectra/compiler.py
# ============================================================================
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


# ============================================================================
# Bundled from spectra/lme_adapter.py
# ============================================================================
class SpectraMemory:
    """Drop-in episodic memory module implementing `insert`, `query`, `save_memory`, and `load_memory`."""

    memory_type = "spectra"

    def __init__(self, memory_params: dict[str, Any] | None = None) -> None:
        raw = dict(memory_params or {})
        params = dict(raw.get("memory_params", {})) if isinstance(raw.get("memory_params"), dict) else {}
        for k, v in raw.items():
            if k != "memory_params" and k not in params:
                params[k] = v
        self.domain = str(params.get("domain", "web"))
        self.operating_point = str(params.get("operating_point", "balanced")).lower()
        if self.operating_point not in {"fast", "balanced", "thorough"}:
            raise ValueError(f"Unsupported operating_point '{self.operating_point}'. Choose fast, balanced, or thorough.")

        self.use_dense_embeddings = bool(params.get("use_dense_embeddings", True))
        self.embedding_url = str(
            params.get("embedding_url") or os.environ.get("SPECTRA_EMBEDDING_URL", "http://127.0.0.1:8001/v1")
        )
        self.embedding_model = str(params.get("embedding_model", "Qwen/Qwen3-Embedding-8B"))
        self.navigator_url = str(
            params.get("navigator_url") or os.environ.get("SPECTRA_NAVIGATOR_URL", "http://127.0.0.1:8002/v1")
        )
        self.navigator_model = str(params.get("navigator_model", "Qwen/Qwen3.5-4B"))
        tier = str(params.get("tier", "small")).lower()
        default_radius = 1 if tier == "medium" else 0
        self.window_radius = int(params.get("window_radius", default_radius))
        default_budget = 88000 if self.window_radius > 0 else 28000
        self.budget_chars = int(params.get("budget_chars", params.get("compact_budget_chars", default_budget)))
        self.exception_budget_chars = int(
            params.get("exception_budget_chars", params.get("exception_recovery_budget_chars", 48000))
        )
        self.max_images = int(params.get("max_images", params.get("compact_max_images", 4)))
        self.enable_dual_budget = bool(
            params.get("enable_dual_budget", self.operating_point == "thorough" and self.window_radius == 0)
        )
        self.max_explore_rounds = (
            int(params["max_explore_rounds"])
            if "max_explore_rounds" in params
            else (0 if self.operating_point == "fast" else (1 if self.operating_point == "balanced" else 2))
        )

        traj_root = params.get("trajectories_root_dir")
        cache_dir = params.get("cache_dir")
        embedder = (
            EmbeddingClient(base_url=self.embedding_url, model=self.embedding_model)
            if self.use_dense_embeddings
            else None
        )
        self.store = TrajectoryStore(
            domain=self.domain,
            trajectories_root=traj_root,
            embedder=embedder,
            cache_dir=cache_dir,
            window_radius=self.window_radius,
        )
        self.last_diagnostics: dict[str, Any] = {}

    def insert(self, trajectory: dict[str, Any]) -> None:
        self.store.insert_trajectory(trajectory)

    def query(self, query: str, query_image: str | None = None) -> list[dict[str, str]]:
        invocation_id = uuid.uuid4().hex
        self.store.finalize()

        nav_result: dict[str, Any] | None = None
        if self.operating_point != "fast":
            nav_client = ChatCompletionClient(base_url=self.navigator_url, model=self.navigator_model)
            nav_result = run_pointer_navigation(
                self.store,
                query,
                nav_client,
                mode=self.operating_point,
                query_image=query_image,
                max_explore_rounds=self.max_explore_rounds,
            )

        context, diag = assemble_pointer_context(
            self.store,
            query,
            operating_point=self.operating_point,
            nav_result=nav_result,
            query_image=query_image,
            budget_chars=self.budget_chars,
            exception_budget_chars=self.exception_budget_chars,
            max_images=self.max_images,
            enable_dual_budget=self.enable_dual_budget,
        )
        diag["query_invocation_id"] = invocation_id
        if nav_result is not None:
            diag["navigator_turns"] = nav_result["turn_count"]
            diag["navigation_seconds"] = round(nav_result["navigation_seconds"], 4)
        self.last_diagnostics = diag
        return context

    def save_memory(self, directory: str | Path) -> None:
        self.store.save(directory)

    def load_memory(self, directory: str | Path) -> None:
        self.store = TrajectoryStore.load(
            directory,
            embedder=self.store.embedder,
            trajectories_root=self.store.trajectories_root,
            cache_dir=self.store.cache_dir,
        )


# Optional automatic registration with the official LongMemEval-V2 harness when available
try:
    from memory_modules.memory import Memory as _LMEBaseMemory, register_memory as _lme_register_memory

    @_lme_register_memory
    class SpectraOfficialMemory(SpectraMemory, _LMEBaseMemory):  # type: ignore[misc]
        """Official LongMemEval-V2 `@register_memory` entry point (`memory_type = "spectra"`)."""

        memory_type = "spectra"

        def __init__(self, memory_params: dict[str, Any] | None = None) -> None:
            _LMEBaseMemory.__init__(self, memory_params or {})
            SpectraMemory.__init__(self, memory_params or {})

except ImportError:
    class SpectraOfficialMemory(SpectraMemory):  # type: ignore[no-redef]
        """Standalone fallback when `memory_modules.memory` is not on PYTHONPATH."""

        memory_type = "spectra"
