"""Three-Layer State-Transition Trajectory Store (L0 Manifest, L1 Structural States, L2 Diffs & Notes)."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np

from .clients import EmbeddingClient
from .dom_parser import (
    clean_preview,
    compute_symbolic_diff,
    extract_quoted_terms,
    extract_state_artifacts,
    normalize_trajectory,
    tokenize,
)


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
