"""Benchmarks for the two claims this project makes.

1. The HNSW index trades recall for latency in the way an ANN index should:
   widening the search beam monotonically improves recall at a predictable
   cost. Measured against exact search, which is the only honest baseline.

2. Hybrid retrieval beats either retriever alone. Measured as mean reciprocal
   rank over a labelled query set, where "labelled" means a human wrote down
   which symbol each query is actually looking for.

Run with:  python examples/benchmark.py [ann|retrieval|all]
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

from vectorlens import HashingEmbedder, SearchEngine
from vectorlens.index import HNSWIndex

REPO_ROOT = Path(__file__).resolve().parent.parent

#: Each query paired with the qualified name a developer would expect back.
#: Deliberately phrased as questions and paraphrases, not as symbol names, so
#: the set measures retrieval rather than string matching.
LABELLED_QUERIES: list[tuple[str, str]] = [
    ("how are graph neighbours chosen during insertion", "HNSWIndex._select_neighbours"),
    ("re-select neighbours when a node exceeds its degree", "HNSWIndex._prune"),
    ("walk downhill greedily on one layer", "HNSWIndex._greedy_descend"),
    ("best first search with a candidate beam", "HNSWIndex._search_layer"),
    ("measure approximate recall against exact search", "HNSWIndex.measure_recall"),
    ("term frequency saturation and length normalisation", "BM25Index._saturation"),
    ("inverse document frequency over the corpus", "BM25Index.finalize"),
    ("combine two ranked lists without comparing scores", "reciprocal_rank_fusion"),
    ("split camelCase and snake_case identifiers", "split_identifier"),
    ("hash a feature into a bucket with a sign", "HashingEmbedder._hash"),
    ("skip vendored directories and lock files", "walk_source_files"),
    ("break a long file into overlapping windows", "LineWindowChunker._ranges"),
    ("extract the qualified name of a python function", "PythonChunker._from_function"),
    ("write the index to disk atomically", "SearchEngine.save"),
    ("avoid recomputing embeddings for unchanged text", "EmbeddingCache.embed"),
]


def benchmark_ann(sizes: tuple[int, ...] = (1_000, 5_000), dimensions: int = 128) -> None:
    """Recall and latency of the graph index versus exact search."""
    print("\n=== Approximate nearest neighbour ===")
    print("Random Gaussian vectors: a deliberate worst case, since distances")
    print("concentrate and there is no cluster structure for the graph to exploit.\n")

    rng = np.random.default_rng(0)
    for size in sizes:
        vectors = rng.normal(size=(size, dimensions)).astype(np.float32)
        index = HNSWIndex(dimensions, seed=7)

        started = time.perf_counter()
        for position, vector in enumerate(vectors):
            index.add(f"v{position}", vector)
        build_seconds = time.perf_counter() - started

        queries = rng.normal(size=(50, dimensions)).astype(np.float32)

        exact_started = time.perf_counter()
        for query in queries:
            index.brute_force_search(query, 10)
        exact_ms = (time.perf_counter() - exact_started) / len(queries) * 1000

        print(f"n={size:,} dim={dimensions} build={build_seconds:.1f}s layers={index.layer_count}")
        print(f"  {'beam':>6}  {'recall@10':>10}  {'latency':>10}  {'vs exact':>9}")
        for ef in (16, 32, 64, 128, 256):
            started = time.perf_counter()
            recall = index.measure_recall(queries, 10, ef=ef)
            latency_ms = (time.perf_counter() - started) / len(queries) * 1000 / 2
            speedup = exact_ms / latency_ms if latency_ms else float("inf")
            print(f"  {ef:>6}  {recall:>9.1%}  {latency_ms:>8.2f}ms  {speedup:>8.1f}x")
        print(f"  {'exact':>6}  {1.0:>9.1%}  {exact_ms:>8.2f}ms  {1.0:>8.1f}x")


def benchmark_retrieval() -> None:
    """Mean reciprocal rank of each retrieval mode on the labelled set."""
    print("\n=== Retrieval quality ===")
    print(f"{len(LABELLED_QUERIES)} labelled queries over this repository's own source.\n")

    engine = SearchEngine(HashingEmbedder(384), seed=42)
    started = time.perf_counter()
    stats = engine.index_paths(REPO_ROOT / "src")
    print(
        f"Indexed {stats.chunks} chunks from {stats.files} files "
        f"in {time.perf_counter() - started:.2f}s\n"
    )

    results: dict[str, tuple[float, float, float]] = {}
    for mode in ("lexical", "semantic", "hybrid"):
        reciprocal_ranks: list[float] = []
        hits_at_1 = 0
        hits_at_5 = 0

        for query, expected in LABELLED_QUERIES:
            ranked = engine.search(query, 10, mode=mode)  # type: ignore[arg-type]
            position = next(
                (
                    index
                    for index, result in enumerate(ranked, start=1)
                    if result.chunk.qualname.endswith(expected)
                ),
                None,
            )
            reciprocal_ranks.append(1.0 / position if position else 0.0)
            hits_at_1 += int(position == 1)
            hits_at_5 += int(position is not None and position <= 5)

        results[mode] = (
            sum(reciprocal_ranks) / len(reciprocal_ranks),
            hits_at_1 / len(LABELLED_QUERIES),
            hits_at_5 / len(LABELLED_QUERIES),
        )

    print(f"{'mode':>10}  {'MRR':>7}  {'hit@1':>7}  {'hit@5':>7}")
    for mode, (mrr, at_1, at_5) in results.items():
        print(f"{mode:>10}  {mrr:>7.3f}  {at_1:>6.0%}  {at_5:>6.0%}")

    best_single = max(results["lexical"][0], results["semantic"][0])
    gain = (results["hybrid"][0] / best_single - 1) * 100 if best_single else 0.0
    print(f"\nHybrid improves MRR by {gain:+.1f}% over the better single retriever.")

    misses = [
        (query, expected)
        for query, expected in LABELLED_QUERIES
        if not any(r.chunk.qualname.endswith(expected) for r in engine.search(query, 10))
    ]
    if misses:
        print(f"\nNot retrieved in the top 10 ({len(misses)}):")
        for query, expected in misses:
            print(f"  {query!r} -> {expected}")


def main(argv: list[str]) -> int:
    choice = argv[1] if len(argv) > 1 else "all"
    if choice in ("ann", "all"):
        benchmark_ann()
    if choice in ("retrieval", "all"):
        benchmark_retrieval()
    if choice not in ("ann", "retrieval", "all"):
        print(f"Unknown benchmark {choice!r}; expected ann, retrieval or all")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
