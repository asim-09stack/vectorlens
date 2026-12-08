# Benchmarks

Everything below is produced by [`examples/benchmark.py`](../examples/benchmark.py)
and is reproducible with:

```bash
python examples/benchmark.py all
```

Measurements were taken on an Apple M-series laptop, Python 3.13, numpy 2.5.
Absolute timings will differ on other machines; the shapes and the conclusions
will not.

---

## 1. Approximate nearest neighbour

### Method

Random Gaussian vectors in 128 dimensions, indexed with the default parameters
(`m=16`, `ef_construction=200`). Recall@10 is measured against
`brute_force_search` on the **same index**, so the comparison isolates the
graph and nothing else.

Random Gaussian data is a deliberate worst case. In high dimensions the
distances between random points concentrate tightly, leaving the graph with
little structure to exploit. Real embeddings cluster, and recall is
correspondingly higher at the same beam width.

### Recall against beam width

| n | beam `ef` | recall@10 |
| --- | --- | --- |
| 1,000 | 16 | 79.6% |
| 1,000 | 32 | 91.2% |
| 1,000 | 64 | 99.2% |
| 1,000 | 128 | 100.0% |
| 5,000 | 16 | 47.0% |
| 5,000 | 32 | 67.0% |
| 5,000 | 64 | 86.6% |
| 5,000 | 128 | 98.2% |
| 5,000 | 256 | 100.0% |
| 10,000 | 64 | 66.7% |
| 10,000 | 128 | 84.0% |
| 25,000 | 64 | 44.3% |
| 25,000 | 128 | 68.0% |

Recall rises monotonically with the beam and falls as the corpus grows at a
fixed beam. That is exactly the behaviour an HNSW index should show, and it is
the knob to turn when quality matters more than latency — no rebuild required,
since `ef` is a query-time parameter.

### Where the graph pays for itself — and where it does not

Against an exact numpy scan of the same vectors:

| n | exact scan | graph `ef=64` | graph `ef=128` | speed-up at `ef=64` |
| --- | --- | --- | --- | --- |
| 1,000 | 0.08 ms | 0.29 ms | 0.42 ms | 0.3× (slower) |
| 5,000 | 0.27 ms | 0.51 ms | 0.77 ms | 0.5× (slower) |
| 10,000 | 0.65 ms | 0.84 ms | 1.46 ms | 0.8× (slower) |
| 25,000 | 1.59 ms | **0.99 ms** | 1.75 ms | **1.6× (faster)** |

The crossover sits between 10,000 and 25,000 vectors. Below it, an exact scan
wins outright: 10,000 × 128 float32 values is a single 5 MB matrix-vector
product dispatched to BLAS, while a graph walk in pure Python executes
thousands of interpreted operations to avoid that work.

But the speed-up at 25,000 comes with recall of 44%, and raising the beam to
recover useful recall (68% at `ef=128`) puts latency back above the exact scan.
Stated precisely:

> In this pure-Python implementation, the graph becomes faster than an exact
> scan at roughly 25,000 vectors, but not yet at a beam width that delivers
> competitive recall.

Three conclusions follow:

1. **For a repository-sized corpus, use exact search.** A few thousand chunks
   sits well inside the range where a full scan is both faster and exact. That
   is why `brute_force_search` is public API rather than a test helper.
2. **The asymptotics are right; the constant factor is Python.** The scan is
   O(n) and the graph O(log n), which is why the curves cross at all. At
   10⁵–10⁶ vectors the gap becomes decisive — but a pure-Python insert loop is
   impractical to build at that size (25,000 vectors already takes ~3 minutes).
3. **Closing the gap means leaving the interpreter**, not changing the
   algorithm: vectorising the traversal further, or moving the inner loop into
   a compiled extension.

Reporting a speed-up that only appears in someone else's benchmark would be
easy and wrong. The measurement says what it says.

### Build cost

| n | build time | layers | mean degree (layer 0) |
| --- | --- | --- | --- |
| 1,000 | 6.7 s | 4 | 32 |
| 5,000 | 36 s | 4 | 32 |
| 10,000 | 75 s | 4 | 32 |
| 25,000 | 192 s | 5 | 32 |

Build time is dominated by `ef_construction=200` beam searches in interpreted
code. Batching the distance computations — one matrix-vector product per
expansion instead of a Python loop of dot products — cut this by roughly 30%
with identical recall, which is the single largest optimisation in the index.

---

## 2. Retrieval quality

### Method

15 labelled queries over this repository's own source. Each query is phrased
as a question or a paraphrase — never as the symbol name — and is paired with
the qualified name a developer would expect back:

```python
("how are graph neighbours chosen during insertion", "HNSWIndex._select_neighbours")
("term frequency saturation and length normalisation", "BM25Index._saturation")
("skip vendored directories and lock files", "walk_source_files")
```

Mean reciprocal rank is the headline metric: it rewards putting the right
answer first, and degrades gracefully when the answer is merely present.

### Results

| mode | MRR | hit@1 | hit@5 |
| --- | --- | --- | --- |
| lexical (BM25) | **0.633** | **53%** | 73% |
| semantic (hashing) | 0.491 | 33% | 73% |
| hybrid (RRF) | 0.578 | 47% | 73% |

**Hybrid retrieval loses to BM25 alone.** This is the result the design did not
want, and it is reported because the measurement is the point.

### Why

Rank fusion helps when retrievers are **diverse** — when they fail on different
queries, so that each covers the other's gaps. Coverage tells the story:

| | targets found in top 10 | found that BM25 missed |
| --- | --- | --- |
| lexical | 12 / 15 | — |
| semantic | 11 / 15 | **0** |

The vector retriever found a strict subset of what BM25 found. It contributed
nothing on any query, so fusion could only add noise to the ranking — a
document ranked third lexically and first by a noisy second retriever can
displace the correct top hit.

The cause is the default embedder. `HashingEmbedder` is a bag of tokens plus
character n-grams: a *lexical* representation, projected into a dense vector.
It is not a different view of the text from BM25, just a worse-calibrated one —
no IDF weighting, no length normalisation. Two lexical retrievers are not a
hybrid.

Tuning does not rescue it. Sweeping the semantic weight from 0.2 to 0.8 and the
RRF constant `k` from 10 to 60 moves MRR between 0.578 and 0.600 — always below
BM25's 0.633:

| `k` \ weight | 0.2 | 0.4 | 0.6 | 0.8 |
| --- | --- | --- | --- | --- |
| 10 | 0.600 | 0.589 | 0.594 | 0.586 |
| 30 | 0.589 | 0.582 | 0.582 | 0.584 |
| 60 | 0.589 | 0.578 | 0.579 | 0.578 |

### What to do about it

- **With the offline embedder, use `-m lexical`.** BM25 is the better retriever
  and the benchmark says so.
- **For the semantic half to contribute, use a real model:**
  `vectorlens index … --embedder transformer`. A sentence-transformer produces
  a genuinely different representation, which is the precondition fusion needs.
- **Re-run the benchmark after swapping.** That is what it is for.

The architecture is not invalidated by this result — the `Embedder` protocol is
exactly the seam that makes the swap a one-line change. What the result
invalidates is the assumption that "hybrid" is better by construction.

---

## Reproducing

```bash
pip install -e ".[dev]"

python examples/benchmark.py ann          # recall and latency sweep
python examples/benchmark.py retrieval    # MRR over the labelled queries
python examples/benchmark.py all

vectorlens index src -o .vl               # or measure your own corpus
vectorlens recall -i .vl --sample 100
```
