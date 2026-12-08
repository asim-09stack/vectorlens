"""Embedding behaviour: determinism, locality and caching."""

from __future__ import annotations

import numpy as np
import pytest

from vectorlens.embedding import EmbeddingCache, HashingEmbedder, TransformerEmbedder
from vectorlens.embedding.hashing import _char_ngrams
from vectorlens.errors import VectorLensError


class TestHashingEmbedder:
    def test_rejects_a_non_positive_width(self):
        with pytest.raises(ValueError, match="dimensions"):
            HashingEmbedder(0)

    def test_reports_its_shape_and_name(self):
        embedder = HashingEmbedder(64)
        assert embedder.dimensions == 64
        assert embedder.name == "hashing-64+ngrams"
        assert HashingEmbedder(64, use_ngrams=False).name == "hashing-64"

    def test_produces_one_unit_row_per_input(self):
        vectors = HashingEmbedder(32).embed(["alpha beta", "gamma"])
        assert vectors.shape == (2, 32)
        assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)
        assert vectors.dtype == np.float32

    def test_empty_batch_returns_an_empty_matrix(self):
        assert HashingEmbedder(16).embed([]).shape == (0, 16)

    def test_text_with_no_usable_tokens_yields_a_zero_vector(self):
        assert np.allclose(HashingEmbedder(16).embed(["!!! ???"])[0], 0.0)

    def test_is_deterministic_across_instances(self):
        """A process-randomised hash would make a saved index unreadable."""
        text = ["def parse_header(raw): pass"]
        assert np.array_equal(HashingEmbedder(64).embed(text), HashingEmbedder(64).embed(text))

    def test_identical_text_embeds_identically(self):
        vectors = HashingEmbedder(64).embed(["same text", "same text"])
        assert np.array_equal(vectors[0], vectors[1])

    def test_naming_conventions_converge(self):
        """Identifier splitting is what makes these three forms comparable."""
        embedder = HashingEmbedder(256)
        snake, camel, unrelated = embedder.embed(
            ["parse_header buffer", "parseHeader buffer", "render template engine"]
        )
        assert float(snake @ camel) > 0.5
        assert float(snake @ camel) > float(snake @ unrelated)

    def test_character_ngrams_absorb_a_typo(self):
        with_grams = HashingEmbedder(256, use_ngrams=True).embed(["authenticate", "authenticte"])
        without = HashingEmbedder(256, use_ngrams=False).embed(["authenticate", "authenticte"])
        assert float(with_grams[0] @ with_grams[1]) > float(without[0] @ without[1])

    def test_unrelated_text_is_near_orthogonal(self):
        a, b = HashingEmbedder(512).embed(["database connection pooling", "rendering vector fonts"])
        assert abs(float(a @ b)) < 0.2

    def test_repetition_saturates_rather_than_dominating(self):
        embedder = HashingEmbedder(128)
        once, many = embedder.embed(["retry backoff", "retry retry retry retry retry backoff"])
        assert float(once @ many) > 0.8


class TestCharNgrams:
    def test_pads_so_prefixes_and_suffixes_are_represented(self):
        grams = _char_ngrams("abc", 3)
        assert grams[0] == "^ab"
        assert grams[-1] == "bc$"

    def test_short_tokens_are_kept_whole(self):
        assert _char_ngrams("ab", 3) == ["ab"]


class TestEmbeddingCache:
    def test_passes_through_shape_and_identity(self):
        cache = EmbeddingCache(HashingEmbedder(32))
        assert cache.dimensions == 32
        assert cache.name == "hashing-32+ngrams"

    def test_repeated_text_is_served_from_the_cache(self):
        cache = EmbeddingCache(HashingEmbedder(32))
        first = cache.embed(["alpha", "beta"])
        second = cache.embed(["alpha", "beta"])
        assert np.array_equal(first, second)
        assert cache.hits == 2
        assert cache.misses == 2
        assert cache.hit_rate == 0.5

    def test_mixed_batches_only_compute_the_new_entries(self):
        cache = EmbeddingCache(HashingEmbedder(32))
        cache.embed(["alpha"])
        cache.embed(["alpha", "gamma"])
        assert cache.misses == 2
        assert cache.hits == 1

    def test_results_match_the_underlying_embedder(self):
        embedder = HashingEmbedder(32)
        assert np.array_equal(EmbeddingCache(embedder).embed(["x y z"]), embedder.embed(["x y z"]))

    def test_evicts_once_full_without_losing_correctness(self):
        embedder = HashingEmbedder(16)
        cache = EmbeddingCache(embedder, max_entries=2)
        for text in ("a", "b", "c", "d"):
            cache.embed([text])
        assert np.array_equal(cache.embed(["d"]), embedder.embed(["d"]))

    def test_empty_batch_is_handled(self):
        assert EmbeddingCache(HashingEmbedder(8)).embed([]).shape == (0, 8)
        assert EmbeddingCache(HashingEmbedder(8)).hit_rate == 0.0


class TestTransformerEmbedder:
    def test_names_itself_without_loading_the_model(self):
        assert TransformerEmbedder("some/model").name == "transformer:some/model"

    def test_empty_batch_short_circuits_before_any_model_load(self, monkeypatch):
        embedder = TransformerEmbedder()
        monkeypatch.setattr(type(embedder), "dimensions", property(lambda _self: 8))
        assert embedder.embed([]).shape == (0, 8)

    def test_missing_optional_dependency_is_reported_clearly(self, monkeypatch):
        import builtins

        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "sentence_transformers":
                raise ImportError("not installed")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)
        with pytest.raises(VectorLensError, match="pip install sentence-transformers"):
            TransformerEmbedder()._load()
