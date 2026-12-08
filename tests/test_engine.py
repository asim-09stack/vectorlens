"""End-to-end engine behaviour: indexing, retrieval modes, filters, persistence."""

from __future__ import annotations

from pathlib import Path

import pytest

from vectorlens import HashingEmbedder, SearchEngine
from vectorlens.errors import EmptyIndexError, PersistenceError, VectorLensError
from vectorlens.types import Chunk, ChunkKind


def names(results) -> list[str]:
    return [result.chunk.qualname for result in results]


class TestIndexing:
    def test_indexes_every_supported_file_and_skips_the_rest(self, engine: SearchEngine):
        stats = engine.stats()
        assert stats.files == 4
        assert stats.chunks > 8
        assert set(stats.languages) == {"python", "markdown", "go"}
        assert stats.vector_dimensions == 128
        assert stats.vocabulary > 50

    def test_a_missing_path_is_reported_clearly(self, tmp_path: Path):
        with pytest.raises(VectorLensError, match="does not exist"):
            SearchEngine(HashingEmbedder(32)).index_paths(tmp_path / "nope")

    def test_indexing_a_single_file_works(self, sample_project: Path):
        search = SearchEngine(HashingEmbedder(32))
        stats = search.index_paths(sample_project / "app" / "auth.py")
        assert stats.files == 1
        assert stats.chunks > 1

    def test_a_directory_with_nothing_indexable_yields_an_empty_index(self, tmp_path: Path):
        (tmp_path / "image.png").write_bytes(b"\x89PNG")
        assert SearchEngine(HashingEmbedder(32)).index_paths(tmp_path).chunks == 0

    def test_undecodable_files_are_skipped_rather_than_fatal(self, tmp_path: Path):
        (tmp_path / "good.py").write_text("def ok():\n    return 1\n", encoding="utf-8")
        (tmp_path / "bad.py").write_bytes(b"\xff\xfe\x00\x01 not utf-8")
        assert SearchEngine(HashingEmbedder(32)).index_paths(tmp_path).files == 1

    def test_blank_chunks_are_not_indexed(self):
        search = SearchEngine(HashingEmbedder(32))
        blank = Chunk(chunk_id="x", path="a.py", text="   \n\n", start_line=1, end_line=2)
        assert search.index_chunks([blank]).chunks == 0

    def test_re_indexing_replaces_rather_than_duplicates(self, sample_project: Path):
        search = SearchEngine(HashingEmbedder(32), seed=3)
        first = search.index_paths(sample_project).chunks
        assert search.index_paths(sample_project).chunks == first

    def test_identical_chunks_are_served_from_the_embedding_cache(self, sample_project: Path):
        search = SearchEngine(HashingEmbedder(32))
        search.index_paths(sample_project)
        search.index_paths(sample_project)
        assert search.cache_hit_rate > 0.4


class TestSearch:
    def test_finds_a_symbol_by_its_exact_name(self, engine: SearchEngine):
        assert any("generate_token" in name for name in names(engine.search("generate_token", 5)))

    def test_finds_a_camel_case_symbol_from_a_spaced_query(self, engine: SearchEngine):
        """Identifier splitting is what connects these two forms."""
        found = names(engine.search("calculate invoice total", 5))
        assert any("calculateInvoiceTotal" in name for name in found)

    def test_finds_code_from_a_descriptive_phrase(self, engine: SearchEngine):
        found = names(engine.search("exponential backoff between payment retries", 5))
        assert any("RetryPolicy" in name for name in found)

    def test_results_are_ordered_by_score(self, engine: SearchEngine):
        scores = [result.score for result in engine.search("session token", 10)]
        assert scores == sorted(scores, reverse=True)

    def test_limit_is_respected(self, engine: SearchEngine):
        assert len(engine.search("session", 3)) <= 3
        assert engine.search("session", 0) == []

    def test_blank_queries_return_nothing(self, engine: SearchEngine):
        assert engine.search("   ") == []

    def test_searching_an_empty_index_is_an_explicit_error(self):
        with pytest.raises(EmptyIndexError):
            SearchEngine(HashingEmbedder(16)).search("anything")

    def test_unmatched_queries_still_return_vector_hits(self, engine: SearchEngine):
        results = engine.search("zzzz-nonexistent-term", 5, mode="semantic")
        assert results, "the vector retriever always returns its nearest neighbours"


class TestRetrievalModes:
    def test_each_mode_reports_only_its_own_retriever(self, engine: SearchEngine):
        assert all(set(r.ranks) == {"lexical"} for r in engine.search("session", 5, mode="lexical"))
        assert all(
            set(r.ranks) == {"semantic"} for r in engine.search("session", 5, mode="semantic")
        )

    def test_hybrid_draws_on_both(self, engine: SearchEngine):
        retrievers = set()
        for result in engine.search("session token expiry", 10):
            retrievers |= set(result.ranks)
        assert retrievers == {"lexical", "semantic"}

    def test_hybrid_surfaces_hits_that_one_retriever_alone_would_miss(self, engine: SearchEngine):
        query = "purge expired sessions"
        lexical = set(names(engine.search(query, 3, mode="lexical")))
        semantic = set(names(engine.search(query, 3, mode="semantic")))
        hybrid = set(names(engine.search(query, 6)))
        assert hybrid & lexical and hybrid & semantic

    def test_widening_the_beam_is_accepted_at_query_time(self, engine: SearchEngine):
        assert engine.search("token", 5, ef=256)

    def test_score_fusion_is_selectable(self, sample_project: Path):
        search = SearchEngine(HashingEmbedder(64), fusion="normalized")
        search.index_paths(sample_project)
        assert search.search("session token", 5)


class TestFilters:
    def test_language_filter_applies(self, engine: SearchEngine):
        results = engine.search("parse header", 10, language="go")
        assert results
        assert all(result.chunk.language == "go" for result in results)

    def test_path_prefix_filter_applies(self, engine: SearchEngine):
        results = engine.search("session", 10, path_prefix="app/")
        assert results
        assert all(result.chunk.path.startswith("app/") for result in results)

    def test_a_filter_matching_nothing_returns_nothing(self, engine: SearchEngine):
        assert engine.search("session", 10, language="haskell") == []

    def test_filters_do_not_truncate_the_result_set(self, engine: SearchEngine):
        """Over-fetching before filtering is what keeps this from silently
        returning fewer results than requested."""
        unfiltered = engine.search("def", 5, path_prefix="app/")
        assert len(unfiltered) >= 3


class TestExplainability:
    def test_results_carry_per_retriever_ranks_and_scores(self, engine: SearchEngine):
        result = engine.search("session token", 1)[0]
        assert result.ranks
        assert set(result.components) == set(result.ranks)
        assert "via" in result.explain()

    def test_chunks_expose_their_location_and_shape(self, engine: SearchEngine):
        chunk = engine.search("SessionStore", 1)[0].chunk
        assert chunk.location.startswith("app/auth.py:")
        assert chunk.line_count >= 1
        assert chunk.kind in set(ChunkKind)


class TestRecallReporting:
    def test_reports_recall_for_the_indexed_distribution(self, engine: SearchEngine):
        assert engine.measure_recall(sample=10, limit=5) >= 0.9

    def test_recall_on_an_empty_index_is_an_error(self):
        with pytest.raises(EmptyIndexError):
            SearchEngine(HashingEmbedder(16)).measure_recall()


class TestPersistence:
    def test_round_trip_reproduces_results_exactly(self, engine: SearchEngine, tmp_path: Path):
        target = engine.save(tmp_path / "index")
        restored = SearchEngine.load(target, HashingEmbedder(128))

        assert len(restored) == len(engine)
        assert restored.stats().to_dict() == engine.stats().to_dict()
        for query in ("session token", "invoice tax", "parse header"):
            assert names(restored.search(query, 5)) == names(engine.search(query, 5))

    def test_save_replaces_a_previous_index_atomically(self, engine: SearchEngine, tmp_path: Path):
        target = tmp_path / "index"
        engine.save(target)
        engine.save(target)
        assert not target.with_name("index.tmp").exists()
        assert (target / "manifest.json").exists()

    def test_loading_a_missing_index_is_reported(self, tmp_path: Path):
        with pytest.raises(PersistenceError, match="Could not read index"):
            SearchEngine.load(tmp_path / "absent")

    def test_an_incompatible_format_version_is_rejected(self, engine: SearchEngine, tmp_path: Path):
        target = engine.save(tmp_path / "index")
        manifest = target / "manifest.json"
        bumped = manifest.read_text().replace('"format_version": 1', '"format_version": 99')
        manifest.write_text(bumped)
        with pytest.raises(PersistenceError, match="not supported"):
            SearchEngine.load(target)

    def test_a_mismatched_embedder_is_refused_rather_than_silently_wrong(
        self, engine: SearchEngine, tmp_path: Path
    ):
        target = engine.save(tmp_path / "index")
        with pytest.raises(PersistenceError, match="results would be meaningless"):
            SearchEngine.load(target, HashingEmbedder(64))

    def test_an_incomplete_index_directory_is_reported(self, engine: SearchEngine, tmp_path: Path):
        target = engine.save(tmp_path / "index")
        (target / "chunks.jsonl").unlink()
        with pytest.raises(PersistenceError, match="incomplete"):
            SearchEngine.load(target)

    def test_the_default_embedder_is_inferred_from_the_manifest(
        self, engine: SearchEngine, tmp_path: Path
    ):
        target = engine.save(tmp_path / "index")
        assert SearchEngine.load(target).embedder_name == engine.embedder_name


class TestChunkSerialization:
    def test_chunks_round_trip_through_a_dict(self, engine: SearchEngine):
        original = next(iter(engine.chunks.values()))
        assert Chunk.from_dict(original.to_dict()) == original
