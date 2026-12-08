"""Hierarchical Navigable Small World index.

An implementation of the graph index described in Malkov & Yashunin (2018),
written from scratch rather than wrapped from a library.

The structure is a stack of proximity graphs. The top layers are sparse and
long-range, so a greedy walk covers distance quickly; the bottom layer contains
every element and is dense enough for accurate local search. A query descends
greedily through the sparse layers to land near its neighbourhood, then runs a
best-first search with a candidate beam at layer 0.

Two details separate a working implementation from a naive one:

* **Neighbour selection is heuristic, not nearest-k.** Keeping a node's `M`
  closest neighbours produces clustered hubs and disconnected regions. The
  heuristic admits a candidate only when it is closer to the query than to any
  already-selected neighbour, which preserves long-range links and keeps the
  graph navigable.
* **Pruning is symmetric.** Adding an edge can push a neighbour over its degree
  budget, so its own neighbour list is re-selected with the same heuristic
  instead of being truncated arbitrarily.
"""

from __future__ import annotations

import heapq
import math
import random
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from vectorlens.errors import DimensionMismatchError, EmptyIndexError

#: Graph degree at layers above zero. Layer 0 uses twice this.
DEFAULT_M = 16
#: Beam width while building. Higher means a better graph and slower inserts.
DEFAULT_EF_CONSTRUCTION = 200
#: Beam width at query time. Higher means better recall and slower queries.
DEFAULT_EF_SEARCH = 64
#: Rows preallocated before the first growth step.
_INITIAL_CAPACITY = 64

Vector = NDArray[np.float32]


def normalize(vector: Sequence[float] | Vector) -> Vector:
    """Return a unit-length float32 copy.

    Vectors are stored normalised so that cosine distance reduces to
    ``1 - dot``, turning every distance computation into a single dot product.
    """
    array: Vector = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(array))
    # A zero vector has no direction; dividing by one leaves it untouched
    # rather than producing NaNs.
    unit: Vector = (array / (norm or 1.0)).astype(np.float32)
    return unit


class HNSWIndex:
    """Approximate nearest-neighbour index over unit-normalised vectors.

    Insertion is incremental and append-only; there is no deletion, because
    tombstones degrade graph connectivity in ways that are hard to reason about.
    Rebuilding is cheap relative to the embedding step that precedes it.
    """

    def __init__(
        self,
        dimensions: int,
        *,
        m: int = DEFAULT_M,
        ef_construction: int = DEFAULT_EF_CONSTRUCTION,
        ef_search: int = DEFAULT_EF_SEARCH,
        seed: int = 42,
    ) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be positive")
        if m < 2:
            raise ValueError("m must be at least 2")
        if ef_construction < m:
            raise ValueError("ef_construction must be at least m")

        self.dimensions = dimensions
        self.m = m
        self.m0 = m * 2
        self.ef_construction = ef_construction
        self.ef_search = ef_search

        # Level assignment follows an exponential decay with this normalisation
        # factor, which yields the layer hierarchy the algorithm depends on.
        self._level_multiplier = 1.0 / math.log(m)
        self._random = random.Random(seed)
        self._seed = seed

        # Vectors live in one contiguous block that grows by doubling. Appending
        # with vstack would copy the whole matrix on every insert, making a build
        # quadratic in the number of vectors.
        self._vectors: Vector = np.zeros((_INITIAL_CAPACITY, dimensions), dtype=np.float32)
        self._size = 0
        self._ids: list[str] = []
        self._id_to_ordinal: dict[str, int] = {}
        self._levels: list[int] = []
        #: ``_graph[node][layer]`` is that node's neighbour list on that layer.
        self._graph: list[list[list[int]]] = []
        self._entry_point: int | None = None
        self._max_layer = -1

    # ------------------------------------------------------------- building

    def add(self, doc_id: str, vector: Sequence[float] | Vector) -> None:
        """Insert one vector. Re-adding an existing id replaces its vector in
        place, leaving the graph structure untouched."""
        unit = self._validated(vector)

        existing = self._id_to_ordinal.get(doc_id)
        if existing is not None:
            self._vectors[existing] = unit
            return

        ordinal = len(self._ids)
        self._reserve(ordinal + 1)
        self._vectors[ordinal] = unit
        self._size = ordinal + 1
        self._ids.append(doc_id)
        self._id_to_ordinal[doc_id] = ordinal

        level = self._assign_level()
        self._levels.append(level)
        self._graph.append([[] for _ in range(level + 1)])

        if self._entry_point is None:
            self._entry_point = ordinal
            self._max_layer = level
            return

        self._link(ordinal, unit, level)

        if level > self._max_layer:
            self._max_layer = level
            self._entry_point = ordinal

    def add_many(self, items: Sequence[tuple[str, Sequence[float] | Vector]]) -> None:
        for doc_id, vector in items:
            self.add(doc_id, vector)

    def _reserve(self, required: int) -> None:
        """Grow the backing store geometrically so inserts stay amortised O(1)."""
        capacity = self._vectors.shape[0]
        if required <= capacity:
            return
        size = max(capacity * 2, required, _INITIAL_CAPACITY)
        grown = np.zeros((size, self.dimensions), dtype=np.float32)
        grown[: self._size] = self._vectors[: self._size]
        self._vectors = grown

    def _assign_level(self) -> int:
        """Draw a level from the exponential distribution the paper specifies."""
        return int(-math.log(self._random.random() + 1e-12) * self._level_multiplier)

    def _link(self, ordinal: int, unit: Vector, level: int) -> None:
        """Connect a freshly inserted node into every layer it belongs to."""
        entry = self._entry_point
        assert entry is not None

        # Descend the layers above the new node's level with a width-1 greedy
        # walk: these layers only exist to get us close, not to be accurate.
        for layer in range(self._max_layer, level, -1):
            entry = self._greedy_descend(unit, entry, layer)

        for layer in range(min(level, self._max_layer), -1, -1):
            candidates = self._search_layer(unit, [entry], self.ef_construction, layer)
            degree = self.m0 if layer == 0 else self.m
            neighbours = self._select_neighbours(unit, candidates, degree)

            self._graph[ordinal][layer] = list(neighbours)
            for neighbour in neighbours:
                self._graph[neighbour][layer].append(ordinal)
                self._prune(neighbour, layer, degree)

            if candidates:
                entry = min(candidates)[1]

    def _prune(self, node: int, layer: int, degree: int) -> None:
        """Re-select a node's neighbours when an edge pushed it over budget."""
        neighbours = self._graph[node][layer]
        if len(neighbours) <= degree:
            return
        node_vector = self._vectors[node]
        scored = [
            (self._distance(node_vector, self._vectors[other]), other) for other in neighbours
        ]
        self._graph[node][layer] = list(self._select_neighbours(node_vector, scored, degree))

    def _select_neighbours(
        self, _query: Vector, candidates: list[tuple[float, int]], degree: int
    ) -> list[int]:
        """Diversity-preserving neighbour selection.

        A candidate is admitted only if it is closer to the query than to every
        neighbour already chosen. Keeping the plain nearest-`degree` instead
        collapses the graph into tight clusters with no bridges between them,
        and recall falls off sharply as the index grows.
        """
        if not candidates:
            return []

        ordered = sorted(set(candidates))
        selected: list[int] = []
        for distance, candidate in ordered:
            if len(selected) >= degree:
                break
            if not selected:
                selected.append(candidate)
                continue
            to_selected = self._distances_to(self._vectors[candidate], selected)
            if distance < float(np.min(to_selected)):
                selected.append(candidate)

        # Backfill with the nearest rejects so the degree budget is used fully;
        # an under-connected node is worse than a slightly redundant one.
        if len(selected) < degree:
            for _distance, candidate in ordered:
                if len(selected) >= degree:
                    break
                if candidate not in selected:
                    selected.append(candidate)
        return selected

    # -------------------------------------------------------------- queries

    def search(
        self, vector: Sequence[float] | Vector, limit: int = 10, *, ef: int | None = None
    ) -> list[tuple[str, float]]:
        """Return up to `limit` ids with their cosine *similarity*, best first.

        :param ef: beam width override. Raising it trades latency for recall
            without rebuilding the index.
        """
        if not self._ids:
            raise EmptyIndexError
        if limit <= 0:
            return []

        unit = self._validated(vector)
        beam = max(ef if ef is not None else self.ef_search, limit)

        entry = self._entry_point
        assert entry is not None
        for layer in range(self._max_layer, 0, -1):
            entry = self._greedy_descend(unit, entry, layer)

        candidates = self._search_layer(unit, [entry], beam, 0)
        best = heapq.nsmallest(limit, candidates)
        return [(self._ids[ordinal], 1.0 - distance) for distance, ordinal in best]

    def _greedy_descend(self, query: Vector, entry: int, layer: int) -> int:
        """Walk downhill on one layer until no neighbour improves on the current node."""
        current = entry
        current_distance = self._distance(query, self._vectors[current])
        improved = True
        while improved:
            improved = False
            neighbours = self._graph[current][layer]
            if not neighbours:
                break
            distances = self._distances_to(query, neighbours)
            best = int(np.argmin(distances))
            if float(distances[best]) < current_distance:
                current = neighbours[best]
                current_distance = float(distances[best])
                improved = True
        return current

    def _search_layer(
        self, query: Vector, entry_points: list[int], ef: int, layer: int
    ) -> list[tuple[float, int]]:
        """Best-first search on one layer, keeping the `ef` closest nodes found.

        `frontier` is a min-heap of candidates still worth expanding; `found` is
        a max-heap (negated) holding the current best `ef`. The walk stops once
        the nearest unexpanded candidate is further away than the worst result,
        because no node reachable through it can improve the set.
        """
        visited: set[int] = set(entry_points)
        frontier: list[tuple[float, int]] = []
        found: list[tuple[float, int]] = []

        for entry in entry_points:
            distance = self._distance(query, self._vectors[entry])
            heapq.heappush(frontier, (distance, entry))
            heapq.heappush(found, (-distance, entry))

        while frontier:
            distance, node = heapq.heappop(frontier)
            worst = -found[0][0]
            if distance > worst and len(found) >= ef:
                break

            fresh = [n for n in self._graph[node][layer] if n not in visited]
            if not fresh:
                continue
            visited.update(fresh)

            # One matrix-vector product beats a Python loop of dot products:
            # the per-call overhead dominates at these vector sizes.
            distances = self._distances_to(query, fresh)
            for neighbour, raw in zip(fresh, distances, strict=True):
                neighbour_distance = float(raw)
                worst = -found[0][0]
                if len(found) < ef or neighbour_distance < worst:
                    heapq.heappush(frontier, (neighbour_distance, neighbour))
                    heapq.heappush(found, (-neighbour_distance, neighbour))
                    if len(found) > ef:
                        heapq.heappop(found)

        return [(-negated, ordinal) for negated, ordinal in found]

    def brute_force_search(
        self, vector: Sequence[float] | Vector, limit: int = 10
    ) -> list[tuple[str, float]]:
        """Exact nearest neighbours by full scan.

        Kept as part of the public surface rather than hidden in tests: it is
        the ground truth that `measure_recall` compares against, and the right
        choice for a few thousand vectors where graph overhead does not pay.
        """
        if not self._ids:
            raise EmptyIndexError
        unit = self._validated(vector)
        similarities = self._vectors[: self._size] @ unit
        top = np.argsort(-similarities)[:limit]
        return [(self._ids[int(ordinal)], float(similarities[ordinal])) for ordinal in top]

    def measure_recall(
        self,
        queries: Sequence[Sequence[float] | Vector] | Vector,
        limit: int = 10,
        *,
        ef: int | None = None,
    ) -> float:
        """Recall@`limit` of the graph search against exact search.

        This is the number that actually matters for an approximate index, so
        the index can report it directly instead of leaving callers to guess.
        """
        # `len` rather than truthiness: a numpy array has no boolean value.
        if len(queries) == 0:
            return 1.0
        # A corpus smaller than `limit` can never return `limit` neighbours, so
        # normalising by `limit` would understate a perfect result.
        attainable = min(limit, len(self._ids))
        if attainable == 0:
            return 1.0

        hits = 0
        for query in queries:
            approximate = {doc_id for doc_id, _ in self.search(query, limit, ef=ef)}
            exact = {doc_id for doc_id, _ in self.brute_force_search(query, limit)}
            hits += len(approximate & exact)
        return hits / (len(queries) * attainable)

    # ------------------------------------------------------------- internals

    @staticmethod
    def _distance(a: Vector, b: Vector) -> float:
        """Cosine distance. Valid because every stored vector is unit length."""
        return 1.0 - float(np.dot(a, b))

    def _distances_to(self, query: Vector, ordinals: Sequence[int]) -> Vector:
        """Cosine distance from `query` to several stored vectors at once."""
        return 1.0 - (self._vectors[list(ordinals)] @ query)

    def _validated(self, vector: Sequence[float] | Vector) -> Vector:
        array = np.asarray(vector, dtype=np.float32)
        if array.ndim != 1 or array.shape[0] != self.dimensions:
            received = array.shape[0] if array.ndim == 1 else array.size
            raise DimensionMismatchError(self.dimensions, int(received))
        return normalize(array)

    # ------------------------------------------------------------ accessors

    def __len__(self) -> int:
        return len(self._ids)

    def __contains__(self, doc_id: object) -> bool:
        return doc_id in self._id_to_ordinal

    @property
    def layer_count(self) -> int:
        return self._max_layer + 1

    def layer_sizes(self) -> list[int]:
        """Number of nodes present on each layer, bottom first."""
        sizes = [0] * self.layer_count
        for level in self._levels:
            for layer in range(level + 1):
                sizes[layer] += 1
        return sizes

    def connectivity(self) -> float:
        """Mean out-degree at layer 0; a health signal for the built graph."""
        if not self._graph:
            return 0.0
        return sum(len(node[0]) for node in self._graph) / len(self._graph)

    # ---------------------------------------------------------- persistence

    def to_dict(self) -> dict[str, Any]:
        """Graph and metadata, excluding vectors (stored separately as binary)."""
        return {
            "dimensions": self.dimensions,
            "m": self.m,
            "ef_construction": self.ef_construction,
            "ef_search": self.ef_search,
            "seed": self._seed,
            "ids": self._ids,
            "levels": self._levels,
            "graph": self._graph,
            "entry_point": self._entry_point,
            "max_layer": self._max_layer,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], vectors: Vector) -> HNSWIndex:
        index = cls(
            dimensions=data["dimensions"],
            m=data["m"],
            ef_construction=data["ef_construction"],
            ef_search=data["ef_search"],
            seed=data.get("seed", 42),
        )
        index._ids = list(data["ids"])
        index._id_to_ordinal = {doc_id: i for i, doc_id in enumerate(index._ids)}
        index._levels = list(data["levels"])
        index._graph = [[list(layer) for layer in node] for node in data["graph"]]
        index._entry_point = data["entry_point"]
        index._max_layer = data["max_layer"]
        loaded = np.asarray(vectors, dtype=np.float32)
        index._vectors = loaded
        index._size = loaded.shape[0]
        return index

    @property
    def vectors(self) -> Vector:
        """The stored unit vectors, in insertion order (a view, not a copy)."""
        return self._vectors[: self._size]
