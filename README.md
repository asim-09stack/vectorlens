# VectorLens

**Hybrid semantic and lexical code search — a from-scratch HNSW index, BM25,
AST-aware chunking, and the measurements that say when each one actually helps.**

[![CI](https://github.com/asim-09stack/vectorlens/actions/workflows/ci.yml/badge.svg)](https://github.com/asim-09stack/vectorlens/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%E2%80%93%203.13-3776ab)
![Tests](https://img.shields.io/badge/tests-198%20passing-37d399)
![Coverage](https://img.shields.io/badge/coverage-95%25-37d399)
![mypy](https://img.shields.io/badge/mypy-strict-2b5b84)
![License](https://img.shields.io/badge/license-MIT-blue)

VectorLens indexes a codebase and answers questions about it — by exact symbol
name, by phrase, or by description. The retrieval machinery is implemented
directly rather than assembled from libraries: the HNSW graph, the BM25 scorer,
the tokeniser and the rank fusion are all in this repository, with one runtime
dependency (numpy).

```console
$ vectorlens index ~/projects/service -o .vl
    chunks  1,284
     files  167
vocabulary  8,431 terms
  embedder  hashing-384+ngrams

$ vectorlens search "how are retries backed off" -C 3
 1. method   billing.RetryPolicy.delay_for
    app/billing.py:31-34
    score 0.0295  (lexical #1, semantic #2)
    def delay_for(self, attempt: int) -> float
    Delay before the given attempt number.

    31 │     def delay_for(self, attempt: int) -> float:
    32 │         """Delay before the given attempt number."""
    33 │         return self.base_delay * (2 ** max(attempt - 1, 0))
```

---

## Contents

- [What is actually built here](#what-is-actually-built-here)
- [Quick start](#quick-start)
- [Measured results](#measured-results)
- [How it works](#how-it-works)
- [Using it as a library](#using-it-as-a-library)
- [Project layout](#project-layout)
- [Testing](#testing)
- [Documentation](#documentation)

---

## What is actually built here

| Component | Implementation |
| --- | --- |
| **HNSW index** | Multi-layer proximity graph with the diversity heuristic for neighbour selection, symmetric pruning, exponential level assignment, and a seeded RNG for reproducible builds |
| **BM25** | Inverted file with term-frequency saturation, length normalisation, and probabilistic IDF |
| **Chunking** | Python `ast` walk producing function/method/class units with qualified names, signatures and docstrings; blank-line-aware windowing for every other language |
| **Tokeniser** | Splits `camelCase`, `PascalCase`, `snake_case` and acronym runs while keeping the original identifier |
| **Fusion** | Reciprocal Rank Fusion and normalised score fusion, with per-retriever weights |
| **Embedding** | Signed feature hashing (offline, deterministic) behind a protocol, with a `sentence-transformers` adapter for real semantics |
| **Persistence** | Atomic directory-swap writes, versioned manifest, embedder-identity checking |

Not a wrapper around FAISS, hnswlib, Whoosh or LangChain. Those are the right
choice in production; writing them is the point of this project.

---

## Quick start

```bash
git clone https://github.com/asim-09stack/vectorlens.git
cd vectorlens
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Index and search any repository:

```bash
vectorlens index ~/projects/service -o .vl
vectorlens search "parse the authorization header" -i .vl -k 5 -C 4
```

Useful flags:

```bash
vectorlens search "retry backoff" -m lexical      # BM25 only
vectorlens search "retry backoff" -m semantic     # vector only
vectorlens search "retry backoff" --language go --path src/
vectorlens search "retry backoff" --json | jq '.[0].path'
vectorlens stats -i .vl
vectorlens recall -i .vl --sample 100             # measure the ANN index
```

For real semantic matching, swap the embedder:

```bash
pip install sentence-transformers
vectorlens index ~/projects/service --embedder transformer -o .vl
```

---

## Measured results

Both claims this project could make are measured in
[`examples/benchmark.py`](examples/benchmark.py), and both measurements are
reported in full — including the one that does not flatter the design.

### The ANN index behaves correctly

Recall rises monotonically with the search beam, exactly as an HNSW index
should. Random Gaussian vectors in 128 dimensions are a deliberate worst case:
distances concentrate and there is no cluster structure for the graph to
exploit, so real embeddings do better than this.

```
n=5,000  dim=128  build=36s  layers=4

    beam   recall@10
      16      47.0%
      32      67.0%
      64      86.6%
     128      98.2%
     256     100.0%
```

### The graph only beats an exact scan past ~25,000 vectors

Measured against exact search on the same vectors:

```
      n    exact      hnsw ef=64            hnsw ef=128
  1,000   0.08ms   0.29ms (0.3x, 99% r)   0.42ms (100% r)
  5,000   0.27ms   0.51ms (0.5x, 87% r)   0.77ms ( 98% r)
 10,000   0.65ms   0.84ms (0.8x, 67% r)   1.46ms ( 84% r)
 25,000   1.59ms   0.99ms (1.6x, 44% r)   1.75ms ( 68% r)
```

The curves cross between 10,000 and 25,000 — the scan is O(n), the graph
O(log n), so eventually it must. But the 1.6× win at 25,000 comes at 44%
recall, and widening the beam to recover recall puts latency back above the
scan. Precisely:

> In pure Python, the graph becomes faster than an exact scan at roughly 25,000
> vectors, but not yet at a beam width that delivers competitive recall.

A scan of 10,000 × 128 float32 values is one 5 MB BLAS call; a graph walk is
thousands of interpreted operations spent avoiding it. The algorithm is right
and the constant factor is the interpreter — closing that gap means leaving
Python, not changing the structure.

This is why `brute_force_search` is public API rather than a test helper: for a
repository-sized corpus it is both faster and exact, and the benchmark says so
rather than the README claiming otherwise.

### Hybrid retrieval does **not** beat BM25 with the offline embedder

Mean reciprocal rank over 15 labelled queries — phrased as questions, not as
symbol names — against this repository's own source:

```
      mode      MRR    hit@1    hit@5
   lexical    0.633     53%      73%
  semantic    0.491     33%      73%
    hybrid    0.578     47%      73%
```

Fusion made things **worse**. The reason is visible in the coverage numbers:
of the 15 targets, the vector retriever found a strict *subset* of what BM25
found — zero queries where it contributed something BM25 missed.

That is the whole explanation. Rank fusion pays off when retrievers are
**diverse**, failing on different queries. The hashing embedder is itself a
lexical representation — bag-of-tokens plus character n-grams — so it is not
diverse from BM25 at all, just noisier. Fusing them adds noise instead of
coverage, and weight tuning (`semantic` 0.2 → 0.8, `k` 10 → 60) does not
recover the gap.

**What this means in practice:** run `-m lexical` with the offline embedder,
and reach for `--embedder transformer` when you want the semantic half to
contribute something BM25 cannot. The architecture is built for that swap; the
benchmark is how you verify it was worth making.

---

## How it works

```
   files ──▶ Chunker ──▶ Chunk ──┬──▶ tokenize ──▶ BM25Index ──┐
                                 │                             ├──▶ fusion ──▶ results
                                 └──▶ Embedder ──▶ HNSWIndex ──┘
```

**Chunking decides retrieval quality.** A whole file is too coarse; a fixed
window cuts functions in half. Parsing Python with `ast` gives exact
boundaries — including decorators, which `node.lineno` alone would drop — plus
the qualified name, signature and docstring that make a result readable at a
glance. Files that fail to parse fall back to blank-line-aware windowing rather
than being dropped.

**The tokeniser keeps identifiers and their parts.** `parse_header` emits
`["parse_header", "parse", "header"]`, so exact symbol search and phrase search
hit the same document.

**The HNSW graph is a stack of proximity graphs.** Sparse upper layers cover
distance quickly; layer 0 holds everything. Two details matter: neighbour
selection uses the diversity heuristic rather than nearest-k (nearest-k builds
clustered hubs and recall collapses as the index grows), and pruning
re-selects a neighbour's list rather than truncating it. Vectors live in one
contiguous block that grows by doubling — appending with `vstack` would copy
the whole matrix per insert and make building quadratic.

**Fusion uses ranks, not scores.** BM25 is unbounded and corpus-dependent;
cosine sits in `[-1, 1]`. Normalising them makes the normalisation a tuning
parameter that drifts with the corpus, so RRF discards magnitude entirely:
`score(d) = Σ weight / (k + rank)`.

Full detail in [docs/architecture.md](docs/architecture.md).

---

## Using it as a library

```python
from vectorlens import SearchEngine, HashingEmbedder

engine = SearchEngine(HashingEmbedder(384))
engine.index_paths("src/")

for hit in engine.search("validate a session token", limit=5):
    print(f"{hit.score:.4f}  {hit.chunk.qualname}  {hit.chunk.location}")
    print(f"        {hit.explain()}")  # 0.0295 via lexical#1, semantic#2

engine.save(".vl")
restored = SearchEngine.load(".vl")
```

Every result carries its per-retriever ranks and raw scores, so a ranking can
be explained rather than guessed at.

Plugging in a different embedder means satisfying three members — `dimensions`,
`name`, `embed` — and nothing downstream changes:

```python
class MyEmbedder:
    @property
    def dimensions(self) -> int:
        return 768

    @property
    def name(self) -> str:
        return "my-model-v1"

    def embed(
        self, texts: Sequence[str]
    ) -> NDArray[np.float32]: ...  # one unit-length row per input


engine = SearchEngine(MyEmbedder())
```

The components are independently useful:

```python
from vectorlens.index import HNSWIndex, BM25Index

index = HNSWIndex(dimensions=128, m=16, ef_construction=200)
index.add_many([(f"doc{i}", vector) for i, vector in enumerate(vectors)])
index.search(query, limit=10, ef=128)
index.measure_recall(held_out_queries, limit=10)  # against exact search
```

---

## Project layout

```
vectorlens/
├── src/vectorlens/
│   ├── types.py               Chunk, ScoredChunk, IndexStats
│   ├── tokenizer.py           identifier-aware tokenisation
│   ├── chunking/
│   │   ├── base.py            Chunker protocol + window fallback
│   │   ├── python_ast.py      AST walk: functions, methods, classes
│   │   └── registry.py        chunker selection + repository walk
│   ├── embedding/
│   │   ├── base.py            Embedder protocol + content-addressed cache
│   │   ├── hashing.py         signed feature hashing, offline
│   │   └── transformer.py     optional sentence-transformers adapter
│   ├── index/
│   │   ├── bm25.py            inverted file + Okapi BM25
│   │   └── hnsw.py            the graph index
│   ├── search/
│   │   ├── fusion.py          RRF and normalised score fusion
│   │   └── engine.py          indexing, retrieval, persistence
│   └── cli/                   argparse front end + terminal rendering
├── tests/                     198 tests
├── examples/benchmark.py      the measurements reported above
└── docs/                      architecture and benchmark write-ups
```

---

## Testing

```bash
pytest                                  # 198 tests, ~8s
pytest --cov=vectorlens                 # 95%, threshold enforced at 85%
ruff check . && ruff format --check .
mypy                                    # strict
```

The suite asserts properties, not snapshots:

- **Recall is tested, not assumed.** `test_recall_improves_as_the_beam_widens`
  builds a 1,200-vector index and asserts that a wider beam strictly improves
  recall against exact search — the defining trade-off of an ANN index.
- **Scoring maths is pinned to the formula.** IDF is checked against the
  reference expression; term-frequency saturation is asserted to be sub-linear;
  disabling length normalisation is asserted to remove its preference.
- **Determinism is a test.** The same seed must build the same graph, and the
  same text must embed identically across instances — otherwise a persisted
  index is unreadable by the next process.
- **Round trips must be exact.** Saving and reloading an index has to return
  byte-identical rankings, and loading with the wrong embedder has to fail
  loudly rather than return plausible nonsense.

Two defects were found by these tests during development and fixed: identifier
lookups reaching inherited attributes such as `constructor` through the
prototype chain, and a chunker whose fallback was constructed with an
impossible overlap when a small size budget was requested.

---

## Documentation

- [Architecture](docs/architecture.md) — chunking, BM25, the HNSW graph, fusion, persistence
- [Benchmarks](docs/benchmarks.md) — methodology and full results
- [`examples/benchmark.py`](examples/benchmark.py) — reproduce every number above

---

## License

MIT — see [LICENSE](LICENSE).
