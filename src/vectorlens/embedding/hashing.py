"""Deterministic hashing embedder.

Feature hashing projects a sparse bag of features into a fixed-width dense
vector without a learned model: each feature is hashed to a bucket and a sign,
then accumulated. It is fast, reproducible across machines and processes, and
requires no downloads — which makes it the right default for tests, CI and a
first run on an unfamiliar machine.

What it does and does not do should be stated plainly: it captures lexical and
sub-word overlap, so `parse_header` matches `headerParser`, and misspellings
still match through character trigrams. It does **not** capture meaning, so it
will not connect "authentication" to "login". For that, plug a transformer in
through the `Embedder` protocol; the rest of the system does not change.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from vectorlens.tokenizer import tokenize

Matrix = NDArray[np.float32]

DEFAULT_DIMENSIONS = 384
#: Character n-gram width; 3 is the usual trade-off between noise and recall.
NGRAM_SIZE = 3


class HashingEmbedder:
    """Signed feature hashing over word tokens and character n-grams."""

    def __init__(
        self,
        dimensions: int = DEFAULT_DIMENSIONS,
        *,
        use_ngrams: bool = True,
        ngram_weight: float = 0.35,
    ) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be positive")
        self._dimensions = dimensions
        self._use_ngrams = use_ngrams
        self._ngram_weight = ngram_weight

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def name(self) -> str:
        suffix = "+ngrams" if self._use_ngrams else ""
        return f"hashing-{self._dimensions}{suffix}"

    def embed(self, texts: Sequence[str]) -> Matrix:
        if not texts:
            return np.zeros((0, self._dimensions), dtype=np.float32)
        return np.vstack([self._embed_one(text) for text in texts]).astype(np.float32)

    def _embed_one(self, text: str) -> Matrix:
        vector = np.zeros(self._dimensions, dtype=np.float32)

        counts: dict[str, int] = {}
        for token in tokenize(text):
            counts[token] = counts.get(token, 0) + 1

        for token, count in counts.items():
            # Sub-linear term frequency: the tenth mention of a token says much
            # less than the second, exactly as in BM25's saturation.
            weight = 1.0 + math.log(count)
            bucket, sign = self._hash(token)
            vector[bucket] += sign * weight

            if self._use_ngrams:
                for gram in _char_ngrams(token):
                    gram_bucket, gram_sign = self._hash(f"#{gram}")
                    vector[gram_bucket] += gram_sign * weight * self._ngram_weight

        norm = float(np.linalg.norm(vector))
        if norm > 0:
            vector /= norm
        return vector

    def _hash(self, feature: str) -> tuple[int, float]:
        """Map a feature to a bucket and a sign.

        A stable hash is required: Python's `hash()` is randomised per process,
        which would make an index unreadable by the next run.
        """
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "big")
        # The sign cancels collisions in expectation instead of letting them
        # accumulate, which is the whole point of *signed* feature hashing.
        return value % self._dimensions, 1.0 if (value >> 63) & 1 else -1.0


def _char_ngrams(token: str, size: int = NGRAM_SIZE) -> list[str]:
    """Character n-grams of a token, padded so prefixes and suffixes count."""
    if len(token) < size:
        return [token]
    padded = f"^{token}$"
    return [padded[i : i + size] for i in range(len(padded) - size + 1)]
