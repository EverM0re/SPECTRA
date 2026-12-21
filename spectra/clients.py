"""OpenAI-compatible HTTP clients for chat generation and dense embeddings."""
from __future__ import annotations

import base64
import json
import mimetypes
import os
from pathlib import Path
import threading
import time
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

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
