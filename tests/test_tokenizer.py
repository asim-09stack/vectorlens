"""Tokenisation behaviour that retrieval quality depends on."""

from __future__ import annotations

import pytest

from vectorlens.tokenizer import STOPWORDS, extract_symbols, split_identifier, tokenize


class TestSplitIdentifier:
    @pytest.mark.parametrize(
        ("identifier", "expected"),
        [
            ("parseHeader", ["parse", "header"]),
            ("ParseHeader", ["parse", "header"]),
            ("parse_header", ["parse", "header"]),
            ("PARSE_HEADER", ["parse", "header"]),
            ("parseHTTPHeader", ["parse", "http", "header"]),
            ("HTTPServer", ["http", "server"]),
            ("maxRetryCount3", ["max", "retry", "count3"]),
            ("__private_name__", ["private", "name"]),
            ("simple", ["simple"]),
            ("", []),
        ],
    )
    def test_splits_every_common_naming_convention(self, identifier, expected):
        assert split_identifier(identifier) == expected

    def test_acronym_followed_by_word_splits_at_the_boundary(self):
        assert split_identifier("JSONParser") == ["json", "parser"]
        assert split_identifier("parseJSON") == ["parse", "json"]


class TestTokenize:
    def test_emits_both_the_whole_identifier_and_its_parts(self):
        tokens = tokenize("parse_header")
        assert "parse_header" in tokens, "exact symbol search must still work"
        assert "parse" in tokens and "header" in tokens

    def test_single_word_identifiers_are_not_duplicated(self):
        assert tokenize("header") == ["header"]

    def test_different_conventions_share_their_parts(self):
        camel = set(tokenize("parseHeader"))
        snake = set(tokenize("parse_header"))
        assert {"parse", "header"} <= camel & snake

    def test_drops_stopwords_by_default(self):
        tokens = tokenize("the value is in the class")
        assert "the" not in tokens
        assert "class" not in tokens
        assert "value" in tokens

    def test_stopwords_can_be_retained(self):
        assert "the" in tokenize("the value", keep_stopwords=True)

    def test_drops_single_characters_and_punctuation(self):
        assert tokenize("a + b = c;") == []

    def test_ignores_absurdly_long_tokens(self):
        assert tokenize("x" * 200) == []

    def test_frequency_is_preserved(self):
        assert tokenize("retry retry retry").count("retry") == 3

    def test_handles_empty_and_symbolic_input(self):
        assert tokenize("") == []
        assert tokenize("   \n\t ") == []
        assert tokenize("<<>>!!") == []

    def test_stopword_set_covers_language_keywords(self):
        assert {"def", "class", "import", "return"} <= STOPWORDS


class TestExtractSymbols:
    def test_preserves_original_casing_and_first_appearance_order(self):
        symbols = extract_symbols("def parse_header(self, rawBytes): return HTTPHeader(rawBytes)")
        assert symbols == ("parse_header", "rawBytes", "HTTPHeader")

    def test_skips_short_tokens_digits_and_stopwords(self):
        assert extract_symbols("if x > 42 and self.ok: return None") == ()

    def test_respects_the_limit(self):
        text = " ".join(f"symbol{i}" for i in range(50))
        assert len(extract_symbols(text, limit=5)) == 5
