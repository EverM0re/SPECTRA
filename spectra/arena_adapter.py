"""MemoryArena adapter for SPECTRA (Bundled WebShop & Formal Math/Physics Reasoning)."""
from __future__ import annotations

import os
from typing import Any
import uuid

from .clients import ChatCompletionClient, EmbeddingClient
from .compiler import assemble_pointer_context
from .navigator import run_pointer_navigation
from .store import TrajectoryStore


class SpectraArenaMemory:
    """Interdependent multi-session execution memory for MemoryArena.

    Supports both:
      - `shopping` (`Bundled WebShop` 16-step ReAct sessions with cumulative budget & attribute constraints)
      - `formal` (`Formal Math & Physics` multi-session derivations with Python execution outputs)
    """

    def __init__(self, memory_params: dict[str, Any] | None = None) -> None:
        params = dict(memory_params or {})
        self.arena_task = str(params.get("arena_task", "shopping")).lower()
        self.operating_point = str(params.get("operating_point", "thorough")).lower()
        self.use_dense_embeddings = bool(params.get("use_dense_embeddings", True))
        self.embedding_url = str(
            params.get("embedding_url") or os.environ.get("SPECTRA_EMBEDDING_URL", "http://127.0.0.1:8001/v1")
        )
        self.embedding_model = str(params.get("embedding_model", "Qwen/Qwen3-Embedding-8B"))
        self.navigator_url = str(
            params.get("navigator_url") or os.environ.get("SPECTRA_NAVIGATOR_URL", "http://127.0.0.1:8002/v1")
        )
        self.navigator_model = str(params.get("navigator_model", "Qwen/Qwen3.5-4B"))
        self.budget_chars = int(params.get("budget_chars", 24000))
        self.max_explore_rounds = (
            int(params["max_explore_rounds"])
            if "max_explore_rounds" in params
            else (0 if self.operating_point == "fast" else (1 if self.operating_point == "balanced" else 2))
        )

        embedder = (
            EmbeddingClient(base_url=self.embedding_url, model=self.embedding_model)
            if self.use_dense_embeddings
            else None
        )
        self.store = TrajectoryStore(domain=self.arena_task, embedder=embedder, window_radius=0)
        self.last_diagnostics: dict[str, Any] = {}

    def record_session(
        self,
        session_id: str,
        goal: str,
        steps: list[dict[str, str]],
        *,
        outcome: str = "success",
        final_summary: str = "",
    ) -> None:
        """Insert a completed session's ReAct / Python derivation trajectory into the 3-layer store."""
        norm_states: list[dict[str, Any]] = []
        for idx, st in enumerate(steps):
            obs = str(st.get("observation") or st.get("text") or "").strip()
            act = str(st.get("action") or f"step_{idx}").strip()
            title = f"Session {session_id} Step {idx}"
            obs_lines = "\n".join(f"    StaticText '{ln.strip()}'" for ln in obs.splitlines() if ln.strip()) or "    StaticText '(empty)'"
            norm_states.append(
                {
                    "text": f"RootWebArea '{title}'\n  heading '{goal[:120]}'\n{obs_lines}",
                    "action": act,
                }
            )
        if final_summary:
            norm_states.append(
                {
                    "text": f"RootWebArea 'Session {session_id} Result'\n  StaticText '{final_summary}'",
                    "action": "finalize_session",
                }
            )
        if not norm_states:
            norm_states.append({"text": f"RootWebArea 'Session {session_id}'\n  StaticText '{goal}'", "action": "noop"})
        self.store.insert_trajectory(
            {
                "id": str(session_id),
                "goal": goal,
                "outcome": outcome,
                "states": norm_states,
            }
        )

    def retrieve_for_session(self, current_task_prompt: str) -> str:
        """Compile verbatim cross-session evidence before executing the next interdependent session."""
        if not self.store.trajectory_ids:
            return ""
        self.store.finalize()
        invocation_id = uuid.uuid4().hex
        nav_result: dict[str, Any] | None = None
        if self.operating_point != "fast":
            nav_client = ChatCompletionClient(base_url=self.navigator_url, model=self.navigator_model)
            nav_result = run_pointer_navigation(
                self.store,
                current_task_prompt,
                nav_client,
                mode=self.operating_point,
                max_explore_rounds=self.max_explore_rounds,
            )
        items, diag = assemble_pointer_context(
            self.store,
            current_task_prompt,
            operating_point=self.operating_point,
            nav_result=nav_result,
            budget_chars=self.budget_chars,
            enable_dual_budget=False,
        )
        diag["query_invocation_id"] = invocation_id
        self.last_diagnostics = diag
        return "\n\n".join(str(it.get("value") or it.get("text") or "") for it in items if it.get("type") == "text")
