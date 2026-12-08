"""BM25 ranking properties, not just smoke tests."""

from __future__ import annotations

import math

import pytest

from vectorlens.index import BM25Index

CORPUS = {
    "auth": "login password session token authenticate user credential".split(),
    "billing": "invoice payment total tax refund customer".split(),
    "retry": "retry backoff attempt delay exponential retry retry".split(),
    "mixed": "user invoice retry session payment token".split(),
}


@pytest.fixture
def index() -> BM25Index:
    bm25 = BM25Index()
    bm25.add_many(CORPUS.items())
    bm25.finalize()
    return bm25


class TestConstruction:
    def test_rejects_out_of_range_parameters(self):
        with pytest.raises(ValueError, match="k1"):
            BM25Index(k1=-1)
        with pytest.raises(ValueError, match="b"):
            BM25Index(b=1.5)

    def test_reports_corpus_shape(self, index: BM25Index):
        assert len(index) == 4
        assert index.vocabulary_size == len({term for terms in CORPUS.values() for term in terms})
        assert index.average_document_length == pytest.approx(
            sum(len(terms) for terms in CORPUS.values()) / 4
        )

    def test_finalize_is_implicit_on_first_query(self):
        bm25 = BM25Index()
        bm25.add("a", ["alpha"])
        # No explicit finalize() call: searching must compute statistics itself.
        assert [doc for doc, _ in bm25.search(["alpha"])] == ["a"]
        assert bm25.average_document_length == 1.0


class TestRanking:
    def test_returns_only_documents_containing_a_query_term(self, index: BM25Index):
        assert [doc for doc, _ in index.search(["invoice"])] == ["billing", "mixed"]

    def test_unknown_terms_match_nothing(self, index: BM25Index):
        assert index.search(["kubernetes"]) == []

    def test_empty_query_or_zero_limit_returns_nothing(self, index: BM25Index):
        assert index.search([]) == []
        assert index.search(["invoice"], limit=0) == []

    def test_respects_the_limit(self, index: BM25Index):
        assert len(index.search(["user", "invoice", "retry"], limit=2)) == 2

    def test_ranks_the_more_focused_document_higher(self, index: BM25Index):
        ranked = [doc for doc, _ in index.search(["retry"])]
        assert ranked[0] == "retry", "three mentions in a short document should outrank one"

    def test_multi_term_queries_accumulate_evidence(self, index: BM25Index):
        assert index.search(["invoice", "payment"])[0][0] == "billing"

    def test_scores_are_sorted_descending(self, index: BM25Index):
        scores = [score for _, score in index.search(["user", "retry", "invoice"], limit=10)]
        assert scores == sorted(scores, reverse=True)

    def test_ties_break_deterministically_by_document_id(self):
        bm25 = BM25Index()
        for name in ("zebra", "alpha", "mango"):
            bm25.add(name, ["same", "tokens"])
        bm25.finalize()
        assert [doc for doc, _ in bm25.search(["same"])] == ["alpha", "mango", "zebra"]


class TestScoringMaths:
    def test_idf_falls_as_a_term_becomes_common(self):
        bm25 = BM25Index()
        for i in range(10):
            bm25.add(f"d{i}", ["common"] + (["rare"] if i == 0 else []))
        bm25.finalize()
        assert bm25.idf("rare") > bm25.idf("common")

    def test_idf_of_a_universal_term_stays_positive(self):
        bm25 = BM25Index()
        for i in range(20):
            bm25.add(f"d{i}", ["everywhere"])
        bm25.finalize()
        assert 0 < bm25.idf("everywhere") < 1, "the 1+ guard must keep this non-negative"

    def test_term_frequency_saturates(self):
        """Doubling occurrences must give well under double the score."""
        bm25 = BM25Index()
        bm25.add("few", ["term"] * 2 + ["filler"] * 50)
        bm25.add("many", ["term"] * 20 + ["filler"] * 50)
        bm25.finalize()
        scores = dict(bm25.search(["term"]))
        assert scores["many"] > scores["few"]
        assert scores["many"] < scores["few"] * 2

    def test_length_normalisation_favours_the_shorter_document(self):
        bm25 = BM25Index(b=1.0)
        bm25.add("short", ["target", "filler"])
        bm25.add("long", ["target"] + ["filler"] * 100)
        bm25.finalize()
        ranked = [doc for doc, _ in bm25.search(["target"])]
        assert ranked[0] == "short"

    def test_disabling_length_normalisation_removes_that_preference(self):
        bm25 = BM25Index(b=0.0)
        bm25.add("short", ["target", "filler"])
        bm25.add("long", ["target"] + ["filler"] * 100)
        bm25.finalize()
        scores = dict(bm25.search(["target"]))
        assert scores["short"] == pytest.approx(scores["long"])

    def test_document_frequency_is_exposed(self, index: BM25Index):
        assert index.document_frequency("user") == 2
        assert index.document_frequency("absent") == 0

    def test_idf_matches_the_reference_formula(self, index: BM25Index):
        n, df = len(index), index.document_frequency("user")
        assert index.idf("user") == pytest.approx(math.log(1 + (n - df + 0.5) / (df + 0.5)))


class TestIncrementalAndPersistence:
    def test_adding_after_finalize_refreshes_statistics(self, index: BM25Index):
        before = index.average_document_length
        index.add("extra", ["invoice"] * 3)
        assert index.search(["invoice"])[0][0] == "extra"
        assert index.average_document_length != before

    def test_round_trips_through_a_dict(self, index: BM25Index):
        restored = BM25Index.from_dict(index.to_dict())
        assert len(restored) == len(index)
        assert restored.vocabulary_size == index.vocabulary_size
        assert restored.search(["invoice", "payment"]) == index.search(["invoice", "payment"])

    def test_round_trip_preserves_tuning_parameters(self):
        original = BM25Index(k1=1.9, b=0.4)
        original.add("a", ["x"])
        restored = BM25Index.from_dict(original.to_dict())
        assert (restored.k1, restored.b) == (1.9, 0.4)

    def test_empty_index_is_searchable_without_error(self):
        assert BM25Index().search(["anything"]) == []
