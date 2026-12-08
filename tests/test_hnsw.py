"""HNSW correctness, recall and persistence.

The point of an approximate index is the recall/latency trade-off, so recall
against exact search is asserted directly rather than assumed.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from vectorlens.errors import DimensionMismatchError, EmptyIndexError
from vectorlens.index.hnsw import HNSWIndex, normalize


@pytest.fixture
def index(random_vectors: np.ndarray) -> HNSWIndex:
    hnsw = HNSWIndex(random_vectors.shape[1], m=8, ef_construction=64, ef_search=48, seed=11)
    for position, vector in enumerate(random_vectors):
        hnsw.add(f"v{position}", vector)
    return hnsw


class TestNormalize:
    def test_produces_unit_length_vectors(self):
        assert float(np.linalg.norm(normalize([3.0, 4.0]))) == pytest.approx(1.0)

    def test_leaves_a_zero_vector_alone_instead_of_dividing_by_zero(self):
        assert np.allclose(normalize([0.0, 0.0, 0.0]), 0.0)

    def test_returns_float32(self):
        assert normalize([1.0, 2.0]).dtype == np.float32


class TestConstruction:
    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"dimensions": 0}, "dimensions"),
            ({"dimensions": 4, "m": 1}, "m must"),
            ({"dimensions": 4, "m": 16, "ef_construction": 4}, "ef_construction"),
        ],
    )
    def test_rejects_invalid_parameters(self, kwargs, message):
        with pytest.raises(ValueError, match=message):
            HNSWIndex(**kwargs)

    def test_rejects_vectors_of_the_wrong_width(self):
        hnsw = HNSWIndex(8)
        with pytest.raises(DimensionMismatchError) as caught:
            hnsw.add("a", [1.0, 2.0])
        assert caught.value.expected == 8
        assert caught.value.received == 2

    def test_searching_an_empty_index_is_an_explicit_error(self):
        with pytest.raises(EmptyIndexError):
            HNSWIndex(4).search([1.0, 0.0, 0.0, 0.0])

    def test_single_element_index_returns_that_element(self):
        hnsw = HNSWIndex(3)
        hnsw.add("only", [1.0, 0.0, 0.0])
        doc_id, similarity = hnsw.search([1.0, 0.0, 0.0], 5)[0]
        assert doc_id == "only"
        assert similarity == pytest.approx(1.0, abs=1e-5)

    def test_re_adding_an_id_updates_its_vector_without_growing(self):
        hnsw = HNSWIndex(3)
        hnsw.add("a", [1.0, 0.0, 0.0])
        hnsw.add("a", [0.0, 1.0, 0.0])
        assert len(hnsw) == 1
        assert hnsw.search([0.0, 1.0, 0.0], 1)[0][1] == pytest.approx(1.0, abs=1e-5)

    def test_membership_is_queryable(self, index: HNSWIndex):
        assert "v0" in index
        assert "missing" not in index


class TestGraphShape:
    def test_builds_a_hierarchy_with_a_shrinking_population(self, index: HNSWIndex):
        sizes = index.layer_sizes()
        assert sizes[0] == len(index), "every element belongs to layer 0"
        assert all(a >= b for a, b in itertools.pairwise(sizes)), sizes
        assert index.layer_count >= 2

    def test_nodes_are_connected(self, index: HNSWIndex):
        assert index.connectivity() > 0

    def test_degree_budget_is_respected_at_layer_zero(self, index: HNSWIndex):
        # Pruning runs on the neighbour, so no node may exceed m0 after linking.
        assert index.connectivity() <= index.m0


class TestSearchQuality:
    def test_finds_an_exact_match_first(self, index: HNSWIndex, random_vectors: np.ndarray):
        assert index.search(random_vectors[42], 1)[0][0] == "v42"

    def test_results_are_ordered_by_similarity(self, index: HNSWIndex, random_vectors):
        scores = [score for _, score in index.search(random_vectors[7], 10)]
        assert scores == sorted(scores, reverse=True)

    def test_similarity_is_cosine_in_the_expected_range(self, index: HNSWIndex, random_vectors):
        for _, score in index.search(random_vectors[0], 10):
            assert -1.0001 <= score <= 1.0001

    def test_limit_is_honoured_and_degrades_gracefully(self, index: HNSWIndex, random_vectors):
        assert len(index.search(random_vectors[0], 5)) == 5
        assert index.search(random_vectors[0], 0) == []
        assert len(index.search(random_vectors[0], 10_000)) <= len(index)

    def test_recall_against_exact_search_is_high(self, index: HNSWIndex):
        queries = np.random.default_rng(99).normal(size=(30, index.dimensions)).astype(np.float32)
        assert index.measure_recall(queries, 10) >= 0.90

    def test_recall_improves_as_the_beam_widens(self):
        """The defining trade-off of an approximate index must actually hold."""
        rng = np.random.default_rng(5)
        vectors = rng.normal(size=(1200, 48)).astype(np.float32)
        hnsw = HNSWIndex(48, m=6, ef_construction=32, ef_search=8, seed=3)
        for position, vector in enumerate(vectors):
            hnsw.add(f"v{position}", vector)

        queries = rng.normal(size=(25, 48)).astype(np.float32)
        narrow = hnsw.measure_recall(queries, 10, ef=4)
        wide = hnsw.measure_recall(queries, 10, ef=200)
        assert wide > narrow
        assert wide >= 0.95

    def test_brute_force_is_exact(self, index: HNSWIndex, random_vectors: np.ndarray):
        query = random_vectors[3]
        scored = (
            (f"v{i}", float(normalize(v) @ normalize(query))) for i, v in enumerate(random_vectors)
        )
        expected = sorted(scored, key=lambda pair: -pair[1])[:5]
        actual = index.brute_force_search(query, 5)
        assert [doc for doc, _ in actual] == [doc for doc, _ in expected]

    def test_measure_recall_handles_no_queries(self, index: HNSWIndex):
        assert index.measure_recall([], 10) == 1.0


class TestDeterminism:
    def test_the_same_seed_builds_the_same_graph(self, random_vectors: np.ndarray):
        def build(seed: int) -> HNSWIndex:
            hnsw = HNSWIndex(random_vectors.shape[1], m=8, ef_construction=64, seed=seed)
            for position, vector in enumerate(random_vectors[:100]):
                hnsw.add(f"v{position}", vector)
            return hnsw

        first, second = build(5), build(5)
        query = random_vectors[1]
        assert first.search(query, 10) == second.search(query, 10)
        assert first.layer_sizes() == second.layer_sizes()


class TestPersistence:
    def test_round_trip_preserves_results_exactly(self, index: HNSWIndex, random_vectors):
        restored = HNSWIndex.from_dict(index.to_dict(), index.vectors)
        query = random_vectors[11]
        assert restored.search(query, 10) == index.search(query, 10)
        assert len(restored) == len(index)
        assert restored.layer_sizes() == index.layer_sizes()

    def test_vectors_view_tracks_the_live_size(self):
        hnsw = HNSWIndex(4)
        assert hnsw.vectors.shape == (0, 4)
        hnsw.add("a", [1.0, 0.0, 0.0, 0.0])
        assert hnsw.vectors.shape == (1, 4)

    def test_growth_beyond_the_initial_capacity_keeps_every_vector(self):
        """Exercises the capacity-doubling path that replaced per-insert vstack."""
        hnsw = HNSWIndex(4, m=4, ef_construction=16, seed=1)
        vectors = np.random.default_rng(2).normal(size=(200, 4)).astype(np.float32)
        for position, vector in enumerate(vectors):
            hnsw.add(f"v{position}", vector)
        assert hnsw.vectors.shape == (200, 4)
        assert np.allclose(np.linalg.norm(hnsw.vectors, axis=1), 1.0, atol=1e-5)


class TestRecallNormalisation:
    def test_a_corpus_smaller_than_the_limit_can_still_score_perfectly(self):
        """Dividing by `limit` would cap a 3-document index at 60% recall@5."""
        hnsw = HNSWIndex(4, m=4, ef_construction=16, seed=1)
        for position, vector in enumerate(np.eye(3, 4, dtype=np.float32)):
            hnsw.add(f"v{position}", vector)
        assert hnsw.measure_recall([np.eye(1, 4, dtype=np.float32)[0]], limit=5) == 1.0
