"""Embedding provider interface.

Embedding is the one step that might need a GPU, a model download or a paid
API, so it sits behind a narrow protocol. Everything downstream — the HNSW
index, fusion, the CLI — depends only on this interface, which is what lets the
project run and be tested entirely offline while still supporting a real
transformer in production.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

Matrix = NDArray[np.float32]


@runtime_checkable
class Embedder(Protocol):
    """Turns text into dense vectors."""

    @property
    def dimensions(self) -> int:
        """Length of the vectors this embedder produces."""
        ...

    @property
    def name(self) -> str:
        """Identifier persisted with an index, so a mismatch is detectable."""
        ...

    def embed(self, texts: Sequence[str]) -> Matrix:
        """Embed a batch, returning one unit-length row per input."""
        ...


class EmbeddingCache:
    """Content-addressed cache in front of an embedder.

    Re-indexing a repository usually changes a handful of files; everything
    else embeds to exactly what it did last time. Keying on the SHA-256 of the
    text means the cache survives file renames and reordering, which a
    path-keyed cache would miss.
    """

    def __init__(self, embedder: Embedder, max_entries: int = 50_000) -> None:
        self._embedder = embedder
        self._cache: dict[str, Matrix] = {}
        self._max_entries = max_entries
        self.hits = 0
        self.misses = 0

    @property
    def dimensions(self) -> int:
        return self._embedder.dimensions

    @property
    def name(self) -> str:
        return self._embedder.name

    def embed(self, texts: Sequence[str]) -> Matrix:
        keys = [hashlib.sha256(text.encode("utf-8")).hexdigest() for text in texts]
        missing = [
            (position, text)
            for position, (text, key) in enumerate(zip(texts, keys, strict=True))
            if key not in self._cache
        ]

        if missing:
            computed = self._embedder.embed([text for _, text in missing])
            for (position, _), vector in zip(missing, computed, strict=True):
                self._store(keys[position], vector)

        self.hits += len(texts) - len(missing)
        self.misses += len(missing)

        if not texts:
            return np.zeros((0, self.dimensions), dtype=np.float32)
        return np.vstack([self._cache[key] for key in keys]).astype(np.float32)

    def _store(self, key: str, vector: Matrix) -> None:
        if len(self._cache) >= self._max_entries:
            # Plain FIFO eviction: indexing walks files once, so recency
            # tracking would cost more than it saves.
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = np.asarray(vector, dtype=np.float32)

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0
