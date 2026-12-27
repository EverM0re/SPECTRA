"""MemoryAgentBench adapter for SPECTRA (L1 sequential chunks + L2 entity fact-evolution chains)."""
from __future__ import annotations

import os
import re
from typing import Any
import uuid

from .clients import ChatCompletionClient, EmbeddingClient
from .compiler import assemble_pointer_context
from .navigator import run_pointer_navigation
from .store import TrajectoryStore

_ENTITY_LINE_RE = re.compile(r"^\s*([A-Z][A-Za-z0-9_\- ]{1,48})\s*[:\-]\s*(.+)$")


class SpectraMABMemory:
    """Incremental multi-turn chunk memory for MemoryAgentBench (AR, CR, LRU, TTL).

    Converts sequential dialogue/document turns into a 0-LLM Three-Layer TrajectoryStore
    where L1 preserves intact sequential chunks and L2 tracks entity-level state updates
    for conflict resolution (CR) and long-range temporal tracking (LRU).
    """

    def __init__(self, memory_params: dict[str, Any] | None = None) -> None:
        params = dict(memory_params or {})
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
        self.store = TrajectoryStore(domain="mab", embedder=embedder, window_radius=0)
        self._haystack_id = str(params.get("haystack_id", "mab_session"))
        self._chunks: list[str] = []
        self._flushed_count = 0
        self.last_diagnostics: dict[str, Any] = {}

    def insert_chunk(self, chunk_text: str) -> None:
        """Append one incremental multi-turn chunk from a MemoryAgentBench haystack."""
        if chunk_text and chunk_text.strip():
            self._chunks.append(chunk_text.strip())

    def insert_chunks(self, chunks: list[str]) -> None:
        for ch in chunks:
            self.insert_chunk(ch)

    def _sync_store(self) -> None:
        if len(self._chunks) == self._flushed_count:
            return
        batch_id = len(self.store.trajectory_ids)
        group_size = 12
        new_chunks = self._chunks[self._flushed_count :]
        total_groups = (len(new_chunks) + group_size - 1) // group_size
        entity_last: dict[str, str] = getattr(self, "_entity_last", {})

        for g_idx in range(total_groups):
            tid = f"{self._haystack_id}_ep{batch_id + g_idx:03d}"
            lo = g_idx * group_size
            hi = min(len(new_chunks), lo + group_size)
            states: list[dict[str, Any]] = []
            for rel_idx in range(lo, hi):
                c_idx = self._flushed_count + rel_idx
                raw = new_chunks[rel_idx]
                updates: list[str] = []
                for line in raw.splitlines()[:40]:
                    m = _ENTITY_LINE_RE.match(line)
                    if m:
                        ent, val = m.group(1).strip(), m.group(2).strip()[:120]
                        prev = entity_last.get(ent)
                        if prev and prev != val:
                            updates.append(f"update({ent}: '{prev}' -> '{val}')")
                        entity_last[ent] = val
                action_str = "; ".join(updates[:4]) if updates else f"ingest_chunk_{c_idx}"
                states.append(
                    {
                        "text": f"RootWebArea 'Chunk {c_idx} (Turn {c_idx + 1})'\n  StaticText '{raw}'",
                        "action": action_str,
                    }
                )
            self.store.insert_trajectory(
                {
                    "id": tid,
                    "goal": f"Incremental memory episode {batch_id + g_idx} (chunks {self._flushed_count + lo}..{self._flushed_count + hi - 1})",
                    "outcome": "success",
                    "states": states,
                }
            )
        self._entity_last = entity_last
        self._flushed_count = len(self._chunks)
        self.store.finalize()

    def query(self, question: str) -> str:
        """Compile verbatim pointer evidence for a MemoryAgentBench evaluation query."""
        self._sync_store()
        invocation_id = uuid.uuid4().hex
        nav_result: dict[str, Any] | None = None
        if self.operating_point != "fast":
            nav_client = ChatCompletionClient(base_url=self.navigator_url, model=self.navigator_model)
            nav_result = run_pointer_navigation(
                self.store,
                question,
                nav_client,
                mode=self.operating_point,
                max_explore_rounds=self.max_explore_rounds,
            )
        items, diag = assemble_pointer_context(
            self.store,
            question,
            operating_point=self.operating_point,
            nav_result=nav_result,
            budget_chars=self.budget_chars,
            enable_dual_budget=False,
        )
        diag["query_invocation_id"] = invocation_id
        self.last_diagnostics = diag
        return "\n\n".join(str(it.get("value") or it.get("text") or "") for it in items if it.get("type") == "text")
