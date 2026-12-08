"""Optional sentence-transformers adapter.

Imported lazily so that `sentence-transformers` — and the multi-hundred-megabyte
torch stack behind it — stays an opt-in dependency. Everything in VectorLens
works without it; this is the swap to make when lexical overlap is not enough
and genuine semantic matching is required.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from vectorlens.errors import VectorLensError

Matrix = NDArray[np.float32]

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class TransformerEmbedder:
    """Wraps a sentence-transformers model behind the `Embedder` protocol."""

    def __init__(self, model_name: str = DEFAULT_MODEL, *, batch_size: int = 32) -> None:
        self._model_name = model_name
        self._batch_size = batch_size
        self._model: Any | None = None

    @property
    def name(self) -> str:
        return f"transformer:{self._model_name}"

    @property
    def dimensions(self) -> int:
        return int(self._load().get_sentence_embedding_dimension())

    def embed(self, texts: Sequence[str]) -> Matrix:
        if not texts:
            return np.zeros((0, self.dimensions), dtype=np.float32)
        vectors = self._load().encode(
            list(texts),
            batch_size=self._batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:  # pragma: no cover - depends on environment
            raise VectorLensError(
                "TransformerEmbedder needs the optional dependency: "
                "pip install sentence-transformers"
            ) from error
        self._model = SentenceTransformer(self._model_name)
        return self._model
