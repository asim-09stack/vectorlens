"""The search engine: chunk, embed, index, retrieve, fuse.

This is the only module that knows about all the pieces at once. Each
retriever is independently useful and independently tested; what lives here is
the wiring and the policy decisions — what text gets embedded, how many
candidates to over-fetch before filtering, and how the two rankings are merged.
"""

from __future__ import annotations

import json
import shutil
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

from vectorlens.chunking import chunker_for, walk_source_files
from vectorlens.embedding import Embedder, EmbeddingCache, HashingEmbedder
from vectorlens.errors import EmptyIndexError, PersistenceError, VectorLensError
from vectorlens.index import BM25Index, HNSWIndex
from vectorlens.search.fusion import (
    DEFAULT_RRF_K,
    normalized_score_fusion,
    reciprocal_rank_fusion,
)
from vectorlens.tokenizer import tokenize
from vectorlens.types import Chunk, IndexStats, ScoredChunk

SearchMode = Literal["hybrid", "lexical", "semantic"]
FusionStrategy = Literal["rrf", "normalized"]

#: On-disk format version. Bumped when the layout changes incompatibly.
FORMAT_VERSION = 1

#: Candidates pulled from each retriever per requested result. Over-fetching
#: keeps filtering from silently truncating the result set.
OVERSAMPLE = 5
MIN_CANDIDATES = 50


class SearchEngine:
    """Hybrid lexical + vector search over a corpus of code chunks."""

    def __init__(
        self,
        embedder: Embedder | None = None,
        *,
        m: int = 16,
        ef_construction: int = 200,
        ef_search: int = 64,
        fusion: FusionStrategy = "rrf",
        rrf_k: int = DEFAULT_RRF_K,
        weights: dict[str, float] | None = None,
        seed: int = 42,
    ) -> None:
        base = embedder if embedder is not None else HashingEmbedder()
        self._embedder = EmbeddingCache(base)
        self._fusion: FusionStrategy = fusion
        self._rrf_k = rrf_k
        # Lexical is weighted slightly higher by default: for code, an exact
        # symbol match is usually what the user meant.
        self._weights = weights or {"lexical": 1.0, "semantic": 0.8}

        self._bm25 = BM25Index()
        self._vectors = HNSWIndex(
            self._embedder.dimensions,
            m=m,
            ef_construction=ef_construction,
            ef_search=ef_search,
            seed=seed,
        )
        self._chunks: dict[str, Chunk] = {}

    # ------------------------------------------------------------- indexing

    def index_paths(self, root: str | Path) -> IndexStats:
        """Walk a file or directory and index every supported source file."""
        chunks: list[Chunk] = []
        base = Path(root)
        if not base.exists():
            raise VectorLensError(f"Path does not exist: {root}")

        for path in walk_source_files(base):
            try:
                source = path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                # Binary or unreadable: skip the file, keep indexing the rest.
                continue
            relative = str(path.relative_to(base)) if base.is_dir() else path.name
            chunks.extend(chunker_for(path).chunk(relative, source))

        return self.index_chunks(chunks)

    def index_chunks(self, chunks: Iterable[Chunk]) -> IndexStats:
        """Add chunks to both indexes. Re-indexing an id replaces it."""
        batch = [chunk for chunk in chunks if chunk.text.strip()]
        if batch:
            vectors = self._embedder.embed([self._embedding_text(chunk) for chunk in batch])
            for chunk, vector in zip(batch, vectors, strict=True):
                self._chunks[chunk.chunk_id] = chunk
                self._bm25.add(chunk.chunk_id, self._lexical_tokens(chunk))
                self._vectors.add(chunk.chunk_id, vector)
            self._bm25.finalize()
        return self.stats()

    @staticmethod
    def _embedding_text(chunk: Chunk) -> str:
        """What actually gets embedded.

        Leading with the qualified name and signature puts the most
        identifying text first, where it carries the most weight, instead of
        letting it be diluted by a long body.
        """
        parts = [part for part in (chunk.qualname, chunk.signature, chunk.docstring) if part]
        parts.append(chunk.text)
        return "\n".join(parts)

    @staticmethod
    def _lexical_tokens(chunk: Chunk) -> list[str]:
        """Tokens fed to BM25, with the symbol name repeated to weight it."""
        tokens = tokenize(chunk.text)
        # Emitting the qualified name twice is a deliberate, cheap field boost:
        # a chunk literally named `parse_header` should beat one that merely
        # calls it.
        tokens.extend(tokenize(chunk.qualname) * 2)
        tokens.extend(tokenize(chunk.signature))
        tokens.extend(tokenize(chunk.docstring))
        return tokens

    # ------------------------------------------------------------ searching

    def search(
        self,
        query: str,
        limit: int = 10,
        *,
        mode: SearchMode = "hybrid",
        ef: int | None = None,
        language: str | None = None,
        path_prefix: str | None = None,
    ) -> list[ScoredChunk]:
        """Retrieve the chunks most relevant to `query`.

        :param mode: ``hybrid`` fuses both retrievers; ``lexical`` and
            ``semantic`` isolate one, which is what makes the contribution of
            each measurable rather than assumed.
        :param ef: vector-search beam width override, trading latency for recall.
        """
        if not self._chunks:
            raise EmptyIndexError
        if not query.strip() or limit <= 0:
            return []

        candidates = max(limit * OVERSAMPLE, MIN_CANDIDATES)
        rankings: dict[str, Sequence[tuple[str, float]]] = {}

        if mode in ("hybrid", "lexical"):
            rankings["lexical"] = self._bm25.search(tokenize(query), candidates)
        if mode in ("hybrid", "semantic"):
            vector = self._embedder.embed([query])[0]
            rankings["semantic"] = self._vectors.search(vector, candidates, ef=ef)

        fuse = reciprocal_rank_fusion if self._fusion == "rrf" else normalized_score_fusion
        kwargs: dict[str, Any] = {"weights": self._weights, "limit": candidates}
        if self._fusion == "rrf":
            kwargs["k"] = self._rrf_k
        fused = fuse(rankings, **kwargs)

        results: list[ScoredChunk] = []
        for chunk_id, score, ranks, components in fused:
            chunk = self._chunks.get(chunk_id)
            if chunk is None:
                continue
            if language and chunk.language != language:
                continue
            if path_prefix and not chunk.path.startswith(path_prefix):
                continue
            results.append(
                ScoredChunk(chunk=chunk, score=score, ranks=ranks, components=components)
            )
            if len(results) >= limit:
                break
        return results

    # --------------------------------------------------------------- status

    def stats(self) -> IndexStats:
        languages = Counter(chunk.language for chunk in self._chunks.values())
        files = {chunk.path for chunk in self._chunks.values()}
        lines = [chunk.line_count for chunk in self._chunks.values()]
        return IndexStats(
            chunks=len(self._chunks),
            files=len(files),
            languages=dict(languages),
            vector_dimensions=self._embedder.dimensions,
            vocabulary=self._bm25.vocabulary_size,
            mean_chunk_lines=(sum(lines) / len(lines)) if lines else 0.0,
        )

    def measure_recall(self, sample: int = 25, limit: int = 10, *, ef: int | None = None) -> float:
        """Recall@`limit` of the vector index against exact search.

        Samples indexed vectors as queries, which measures the graph on the
        distribution it was actually built from rather than on random noise.
        """
        if not self._chunks:
            raise EmptyIndexError
        stored = self._vectors.vectors
        if len(stored) == 0:
            return 1.0
        step = max(1, len(stored) // max(sample, 1))
        queries = stored[::step][:sample]
        return self._vectors.measure_recall(queries, limit, ef=ef)

    @property
    def chunks(self) -> dict[str, Chunk]:
        return self._chunks

    @property
    def embedder_name(self) -> str:
        return self._embedder.name

    @property
    def cache_hit_rate(self) -> float:
        return self._embedder.hit_rate

    def __len__(self) -> int:
        return len(self._chunks)

    # ---------------------------------------------------------- persistence

    def save(self, directory: str | Path) -> Path:
        """Write the index to `directory`, replacing any existing one.

        The write goes to a sibling temporary directory and is swapped in at
        the end, so an interrupted save never leaves a half-written index in
        place of a working one.
        """
        target = Path(directory)
        staging = target.with_name(target.name + ".tmp")
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True)

        try:
            manifest = {
                "format_version": FORMAT_VERSION,
                "embedder": self._embedder.name,
                "dimensions": self._embedder.dimensions,
                "fusion": self._fusion,
                "rrf_k": self._rrf_k,
                "weights": self._weights,
                "chunk_count": len(self._chunks),
            }
            (staging / "manifest.json").write_text(json.dumps(manifest, indent=2), "utf-8")
            (staging / "bm25.json").write_text(json.dumps(self._bm25.to_dict()), "utf-8")
            (staging / "hnsw.json").write_text(json.dumps(self._vectors.to_dict()), "utf-8")
            with (staging / "chunks.jsonl").open("w", encoding="utf-8") as handle:
                for chunk in self._chunks.values():
                    handle.write(json.dumps(chunk.to_dict()) + "\n")
            np.save(staging / "vectors.npy", self._vectors.vectors)

            if target.exists():
                shutil.rmtree(target)
            staging.rename(target)
        except OSError as error:
            shutil.rmtree(staging, ignore_errors=True)
            raise PersistenceError(f"Could not write index to {target}: {error}") from error
        return target

    @classmethod
    def load(cls, directory: str | Path, embedder: Embedder | None = None) -> SearchEngine:
        """Read back an index written by `save`.

        The embedder is not serialisable, so it is re-supplied here and checked
        against the manifest: searching an index with a different embedder
        would return quietly wrong results rather than failing.
        """
        source = Path(directory)
        try:
            manifest = json.loads((source / "manifest.json").read_text("utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise PersistenceError(f"Could not read index at {source}: {error}") from error

        if manifest.get("format_version") != FORMAT_VERSION:
            raise PersistenceError(
                f"Index format {manifest.get('format_version')} is not supported "
                f"by this version (expects {FORMAT_VERSION})"
            )

        engine = cls(
            embedder if embedder is not None else HashingEmbedder(manifest["dimensions"]),
            fusion=manifest.get("fusion", "rrf"),
            rrf_k=manifest.get("rrf_k", DEFAULT_RRF_K),
            weights=manifest.get("weights"),
        )
        if engine.embedder_name != manifest["embedder"]:
            raise PersistenceError(
                f"Index was built with embedder {manifest['embedder']!r} but "
                f"{engine.embedder_name!r} was supplied; results would be meaningless"
            )

        try:
            bm25_data = json.loads((source / "bm25.json").read_text("utf-8"))
            engine._bm25 = BM25Index.from_dict(bm25_data)
            vectors = np.load(source / "vectors.npy")
            engine._vectors = HNSWIndex.from_dict(
                json.loads((source / "hnsw.json").read_text("utf-8")), vectors
            )
            with (source / "chunks.jsonl").open(encoding="utf-8") as handle:
                for line in handle:
                    chunk = Chunk.from_dict(json.loads(line))
                    engine._chunks[chunk.chunk_id] = chunk
        except (OSError, KeyError, json.JSONDecodeError) as error:
            raise PersistenceError(f"Index at {source} is incomplete: {error}") from error

        return engine
