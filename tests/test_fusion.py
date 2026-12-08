"""Rank fusion properties."""

from __future__ import annotations

import pytest

from vectorlens.search.fusion import normalized_score_fusion, reciprocal_rank_fusion

LEXICAL = [("a", 9.0), ("b", 4.0), ("c", 1.0)]
SEMANTIC = [("c", 0.95), ("a", 0.90), ("d", 0.10)]


class TestReciprocalRankFusion:
    def test_rejects_an_invalid_k(self):
        with pytest.raises(ValueError, match="k must"):
            reciprocal_rank_fusion({"lexical": LEXICAL}, k=0)

    def test_a_document_found_by_both_retrievers_wins(self):
        fused = reciprocal_rank_fusion({"lexical": LEXICAL, "semantic": SEMANTIC})
        assert fused[0][0] == "a"

    def test_documents_unique_to_one_retriever_still_surface(self):
        ids = [
            doc for doc, *_ in reciprocal_rank_fusion({"lexical": LEXICAL, "semantic": SEMANTIC})
        ]
        assert {"b", "d"} <= set(ids), "hybrid search must not drop single-retriever hits"

    def test_scores_ignore_magnitude_entirely(self):
        """The point of RRF: incomparable score scales stop mattering."""
        inflated = [("a", 9_000_000.0), ("b", 4.0), ("c", 1.0)]
        baseline = [(doc, score) for doc, score, _r, _c in reciprocal_rank_fusion({"x": LEXICAL})]
        scaled = [(doc, score) for doc, score, _r, _c in reciprocal_rank_fusion({"x": inflated})]
        assert baseline == scaled

    def test_contribution_follows_one_over_k_plus_rank(self):
        [(doc, score, ranks, components)] = reciprocal_rank_fusion({"x": [("a", 5.0)]}, k=60)
        assert doc == "a"
        assert score == pytest.approx(1 / 61)
        assert ranks == {"x": 1}
        assert components == {"x": 5.0}

    def test_weights_shift_the_outcome(self):
        lexical_first = reciprocal_rank_fusion(
            {"lexical": [("a", 1.0)], "semantic": [("b", 1.0)]},
            weights={"lexical": 3.0, "semantic": 1.0},
        )
        assert lexical_first[0][0] == "a"
        semantic_first = reciprocal_rank_fusion(
            {"lexical": [("a", 1.0)], "semantic": [("b", 1.0)]},
            weights={"lexical": 1.0, "semantic": 3.0},
        )
        assert semantic_first[0][0] == "b"

    def test_a_larger_k_flattens_the_curve(self):
        tight = reciprocal_rank_fusion({"x": LEXICAL}, k=1)
        flat = reciprocal_rank_fusion({"x": LEXICAL}, k=1000)
        assert tight[0][1] / tight[2][1] > flat[0][1] / flat[2][1]

    def test_records_the_rank_from_every_retriever(self):
        fused = {
            doc: ranks
            for doc, _score, ranks, _components in reciprocal_rank_fusion(
                {"lexical": LEXICAL, "semantic": SEMANTIC}
            )
        }
        assert fused["a"] == {"lexical": 1, "semantic": 2}
        assert fused["d"] == {"semantic": 3}

    def test_limit_and_ordering_are_respected(self):
        fused = reciprocal_rank_fusion({"lexical": LEXICAL, "semantic": SEMANTIC}, limit=2)
        assert len(fused) == 2
        assert fused[0][1] >= fused[1][1]

    def test_empty_input_is_handled(self):
        assert reciprocal_rank_fusion({}) == []
        assert reciprocal_rank_fusion({"lexical": []}) == []

    def test_ties_break_deterministically(self):
        fused = reciprocal_rank_fusion({"x": [("zebra", 1.0)], "y": [("alpha", 1.0)]})
        assert [doc for doc, *_ in fused] == ["alpha", "zebra"]


class TestNormalizedScoreFusion:
    def test_preserves_the_gaps_rrf_discards(self):
        """Score fusion keeps magnitude; RRF sees only near-uniform rank steps."""
        ranked = [("a", 10.0), ("b", 9.9), ("c", 0.0)]
        rrf = {doc: score for doc, score, _r, _c in reciprocal_rank_fusion({"x": ranked})}
        scored = {doc: score for doc, score, _r, _c in normalized_score_fusion({"x": ranked})}

        # Ranks 1..3 differ by a few percent regardless of the scores behind them.
        assert rrf["c"] / rrf["a"] > 0.9
        # Normalisation keeps "b" close to the top and "c" at the bottom.
        assert scored["b"] > 0.9
        assert scored["c"] == pytest.approx(0.0)

    def test_identical_scores_do_not_divide_by_zero(self):
        fused = normalized_score_fusion({"x": [("a", 5.0), ("b", 5.0)]})
        assert {doc for doc, *_ in fused} == {"a", "b"}
        assert all(score == pytest.approx(1.0) for _doc, score, *_ in fused)

    def test_weights_apply(self):
        fused = normalized_score_fusion(
            {"lexical": [("a", 1.0), ("z", 0.0)], "semantic": [("b", 1.0), ("y", 0.0)]},
            weights={"lexical": 5.0, "semantic": 1.0},
        )
        assert fused[0][0] == "a"

    def test_empty_rankings_are_skipped(self):
        assert normalized_score_fusion({"lexical": [], "semantic": [("a", 1.0)]})[0][0] == "a"
        assert normalized_score_fusion({}) == []

    def test_reports_ranks_and_components(self):
        [(doc, _score, ranks, components)] = normalized_score_fusion({"x": [("a", 3.0)]})
        assert doc == "a" and ranks == {"x": 1} and components == {"x": 3.0}
