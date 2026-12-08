# Architecture

VectorLens is four independent pieces with narrow interfaces between them:
something that turns files into chunks, something that turns chunks into
vectors, two indexes that rank chunks by different criteria, and a fusion step
that reconciles their disagreement.

```
   files ──▶ Chunker ──▶ Chunk ──┬──▶ tokenize ──▶ BM25Index ──┐
                                 │                             ├──▶ fusion ──▶ results
                                 └──▶ Embedder ──▶ HNSWIndex ──┘
```

Every arrow is a protocol, not a concrete class. That is what allows the
embedder to be a hash function offline and a transformer in production without
anything downstream noticing.

## Chunking

Retrieval quality is decided here more than anywhere else.

A whole file is too coarse — the signal drowns in unrelated code. A fixed
window of N lines cuts functions in half, so the retrieved text often cannot be
read on its own. The unit that works is the one a developer would point at: a
function, a method, a small class.

For Python that boundary is exact, because `ast` knows where a definition ends:

| Problem with regex | What the AST gives |
| --- | --- |
| Decorated definitions start before `def` | `decorator_list[0].lineno` |
| Nested functions confuse brace/indent matching | `end_lineno` of the outer node |
| Qualified names require tracking scope | the walk already has the parent |
| Signatures span lines | `ast.unparse` on the arg nodes |

Classes are kept whole while they are small, because fields and methods only
make sense together, and decomposed into declaration-plus-methods once they
exceed the size budget — at which point a method-level hit is more useful than
a 400-line class.

Other languages fall back to window chunking that prefers to break on blank
lines, and a Python file that fails to parse falls back to the same path rather
than being dropped from the index.

Chunk ids are derived from `(path, qualname, start_line)` and not from content,
so editing a function body keeps its id. That is what makes updating an index
in place possible instead of rebuilding it.

## Lexical index: BM25

An inverted file with Okapi BM25 scoring. Two parameters do the work:

- `k1 = 1.2` controls term-frequency saturation. The tenth mention of a token
  says much less than the second, and BM25 encodes that directly.
- `b = 0.75` controls length normalisation, so a 400-line file does not outrank
  a 10-line function merely by containing more words.

IDF uses the probabilistic form with the `1 +` guard:

```
idf(t) = log(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
```

Without that guard, a term appearing in every document gets a negative weight
and actively penalises the documents containing it.

BM25 is not a legacy baseline here. It is the retriever that handles the
queries embeddings handle worst: an exact symbol, a rare error string, a
specific flag.

## Tokenisation

A natural-language tokeniser discards exactly what matters in code. `parseHeader`,
`parse_header` and `ParseHeader` are the same idea, and a query of "parse header"
should find all three.

Each identifier therefore contributes **both** its own lowercase form and its
split parts:

```
parse_header  ->  ["parse_header", "parse", "header"]
parseHTTPHeader -> ["parsehttpheader", "parse", "http", "header"]
```

Keeping the whole identifier preserves exact-symbol search; emitting the parts
makes phrase queries work. Duplicate emission is deliberate — a compound name
genuinely mentions both concepts.

## Vector index: HNSW

A hierarchical navigable small world graph, implemented directly rather than
wrapped from a library.

The structure is a stack of proximity graphs. Upper layers are sparse and
long-range, so a greedy walk covers distance fast; layer 0 holds every element
and is dense enough for accurate local search. A query descends greedily
through the sparse layers, then runs a best-first search with a beam of width
`ef` at the bottom.

Two details separate a working implementation from a naive one:

**Neighbour selection is heuristic, not nearest-k.** Keeping a node's `M`
closest neighbours produces clustered hubs and disconnected regions. The
heuristic admits a candidate only when it is closer to the query than to any
already-selected neighbour, which preserves the long-range links that keep the
graph navigable.

**Pruning is symmetric.** Adding an edge can push a neighbour over its degree
budget, so its neighbour list is re-selected with the same heuristic rather
than truncated arbitrarily.

Vectors are stored unit-normalised, which reduces cosine distance to `1 - dot`,
and in one contiguous block that grows by doubling — appending with `vstack`
would copy the entire matrix on every insert and make a build quadratic.

Level assignment is drawn from an exponential distribution seeded by an
injected RNG, so an index built twice from the same input is byte-identical.

### Measuring it

`measure_recall` compares graph search against exact search on the same index.
An approximate structure whose recall is never measured is one whose quality
nobody knows, so this is part of the public API and a CLI command, not a script
in a benchmarks folder. See [benchmarks.md](benchmarks.md) for the numbers —
including the sizes at which the graph does **not** pay for itself.

## Fusion

Combining the two retrievers means reconciling score scales that have nothing
in common: BM25 is unbounded and corpus-dependent, cosine sits in `[-1, 1]`.
Min-max normalising them makes the normalisation itself a tuning parameter that
drifts with the corpus.

Reciprocal Rank Fusion avoids this by discarding the scores entirely:

```
score(d) = Σ  weight_r / (k + rank_r(d))
           r
```

A document ranked highly by one retriever and missed by the other still
surfaces, which is the behaviour that makes hybrid search worth having at all.
`k = 60` is the constant from the original paper; larger values flatten the
curve so that agreement between retrievers matters more than any single top hit.

Score-based fusion is also implemented, for the case where a caller genuinely
wants magnitude to count.

### When fusion helps, and when it does not

Fusion only pays when the retrievers are **diverse** — when they fail on
different queries. The measurements in [benchmarks.md](benchmarks.md) show the
offline hashing embedder is not diverse from BM25, because it is itself a
lexical representation, and fusing them therefore adds noise rather than
coverage. This is reported rather than hidden: it is the measurement that
tells you when to reach for a real embedding model.

## Embedding

The one step that might want a GPU, a model download or a paid API sits behind
a three-method protocol. Two implementations ship:

| | `HashingEmbedder` | `TransformerEmbedder` |
| --- | --- | --- |
| Dependencies | none beyond numpy | `sentence-transformers` |
| Startup | instant | model download + load |
| Captures | lexical and sub-word overlap | meaning |
| Determinism | byte-identical across machines | model-dependent |
| Use | tests, CI, first run | production retrieval quality |

Feature hashing projects a sparse bag of features into a fixed-width dense
vector: each feature is hashed to a bucket and a **sign**, then accumulated.
The sign matters — it makes collisions cancel in expectation instead of
accumulating. Hashing uses BLAKE2b rather than Python's `hash()`, which is
randomised per process and would make a saved index unreadable by the next run.

An `EmbeddingCache` sits in front, keyed on the SHA-256 of the text. Re-indexing
a repository usually changes a handful of files; content addressing means the
rest are free, and survives renames that a path-keyed cache would miss.

## Persistence

An index is a directory:

```
index/
├── manifest.json    format version, embedder identity, fusion settings
├── chunks.jsonl     one chunk per line
├── bm25.json        postings and document lengths
├── hnsw.json        graph structure and level assignment
└── vectors.npy      the vector block, binary
```

Writes go to a sibling temporary directory and are swapped in at the end, so an
interrupted save never replaces a working index with a half-written one.

The embedder is not serialisable, so it is re-supplied at load time and checked
against the manifest. Loading an index with a different embedder would return
quietly wrong results, so it is refused outright.

## Design decisions worth defending

| Decision | Reasoning |
| --- | --- |
| One runtime dependency (numpy) | the algorithms are the project; vendoring an ANN library would remove the point |
| No deletion from the HNSW graph | tombstones degrade connectivity in ways that are hard to reason about, and rebuilding is cheap next to embedding |
| Over-fetch before filtering | filtering a top-10 list by language silently returns three results; over-fetching returns ten |
| Injected RNG and seeds | a reproducible index is a testable index |
| Expression-free chunk ids | positional ids let an index be updated in place |
| Recall as a public API | an unmeasured approximate index is an unknown one |
