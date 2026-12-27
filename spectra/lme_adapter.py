"""LongMemEval-V2 compatible `Memory` adapter for SPECTRA."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any
import uuid

from .clients import ChatCompletionClient, EmbeddingClient
from .compiler import assemble_pointer_context
from .navigator import run_pointer_navigation
from .store import TrajectoryStore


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
