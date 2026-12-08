"""BM25 lexical index built on an inverted file.

BM25 is still the strongest general-purpose lexical ranker, and for code search
it covers precisely the cases embeddings handle worst: an exact symbol name, a
rare error string, a specific flag. It is combined with the vector index rather
than replaced by it.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Any

#: Term-frequency saturation. Above this, extra occurrences add little.
DEFAULT_K1 = 1.2
#: Length normalisation strength; 0 disables it, 1 normalises fully.
DEFAULT_B = 0.75


class BM25Index:
    """An inverted index with Okapi BM25 scoring.

    Documents are added as token lists, then `finalize()` computes the corpus
    statistics scoring depends on. Adding after finalisation is allowed and
    simply marks the statistics stale, so incremental indexing stays possible
    without a separate code path.
    """

    def __init__(self, k1: float = DEFAULT_K1, b: float = DEFAULT_B) -> None:
        if k1 < 0:
            raise ValueError("k1 must be non-negative")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be within [0, 1]")

        self.k1 = k1
        self.b = b

        self._doc_ids: list[str] = []
        self._doc_lengths: list[int] = []
        #: term -> [(document ordinal, term frequency), ...]
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self._idf: dict[str, float] = {}
        self._average_length = 0.0
        self._finalized = False

    # ------------------------------------------------------------- building

    def add(self, doc_id: str, tokens: Sequence[str]) -> None:
        """Add one document. Tokens may repeat; frequency is what BM25 scores."""
        ordinal = len(self._doc_ids)
        self._doc_ids.append(doc_id)
        self._doc_lengths.append(len(tokens))

        frequencies: dict[str, int] = defaultdict(int)
        for token in tokens:
            frequencies[token] += 1
        for term, frequency in frequencies.items():
            self._postings[term].append((ordinal, frequency))

        self._finalized = False

    def add_many(self, documents: Iterable[tuple[str, Sequence[str]]]) -> None:
        for doc_id, tokens in documents:
            self.add(doc_id, tokens)

    def finalize(self) -> None:
        """Compute average document length and per-term inverse document frequency.

        Uses the probabilistic IDF with the ``1 +`` guard, which keeps the
        weight of a term appearing in every document at a small positive value
        instead of going negative.
        """
        total = len(self._doc_ids)
        self._average_length = (sum(self._doc_lengths) / total) if total else 0.0
        self._idf = {}
        for term, postings in self._postings.items():
            document_frequency = len(postings)
            self._idf[term] = math.log(
                1.0 + (total - document_frequency + 0.5) / (document_frequency + 0.5)
            )
        self._finalized = True

    # -------------------------------------------------------------- queries

    def search(self, query_tokens: Sequence[str], limit: int = 10) -> list[tuple[str, float]]:
        """Return up to `limit` documents ranked by BM25, highest first.

        Only documents containing at least one query term are scored, which is
        what makes an inverted index worth having: cost scales with postings
        touched, not with corpus size.
        """
        if not self._finalized:
            self.finalize()
        if not self._doc_ids or not query_tokens or limit <= 0:
            return []

        scores: dict[int, float] = defaultdict(float)
        for term in query_tokens:
            postings = self._postings.get(term)
            if not postings:
                continue
            idf = self._idf.get(term, 0.0)
            for ordinal, frequency in postings:
                scores[ordinal] += idf * self._saturation(frequency, self._doc_lengths[ordinal])

        ranked = sorted(scores.items(), key=lambda item: (-item[1], self._doc_ids[item[0]]))
        return [(self._doc_ids[ordinal], score) for ordinal, score in ranked[:limit]]

    def _saturation(self, frequency: int, doc_length: int) -> float:
        """The tf component of BM25, with length normalisation applied."""
        if self._average_length == 0:
            return 0.0
        norm = 1.0 - self.b + self.b * (doc_length / self._average_length)
        return (frequency * (self.k1 + 1.0)) / (frequency + self.k1 * norm)

    def document_frequency(self, term: str) -> int:
        return len(self._postings.get(term, ()))

    def idf(self, term: str) -> float:
        if not self._finalized:
            self.finalize()
        return self._idf.get(term, 0.0)

    # ------------------------------------------------------------ accessors

    def __len__(self) -> int:
        return len(self._doc_ids)

    @property
    def vocabulary_size(self) -> int:
        return len(self._postings)

    @property
    def average_document_length(self) -> float:
        if not self._finalized:
            self.finalize()
        return self._average_length

    # ---------------------------------------------------------- persistence

    def to_dict(self) -> dict[str, Any]:
        if not self._finalized:
            self.finalize()
        return {
            "k1": self.k1,
            "b": self.b,
            "doc_ids": self._doc_ids,
            "doc_lengths": self._doc_lengths,
            # Postings are flattened to keep the JSON compact and ordered.
            "postings": {
                term: [value for pair in postings for value in pair]
                for term, postings in self._postings.items()
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BM25Index:
        index = cls(k1=data.get("k1", DEFAULT_K1), b=data.get("b", DEFAULT_B))
        index._doc_ids = list(data["doc_ids"])
        index._doc_lengths = list(data["doc_lengths"])
        for term, flat in data["postings"].items():
            index._postings[term] = [
                (flat[position], flat[position + 1]) for position in range(0, len(flat), 2)
            ]
        index.finalize()
        return index
