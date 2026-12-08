"""Code-aware tokenisation.

Natural-language tokenisers throw away exactly the structure that matters when
searching source: `parseHeader`, `parse_header` and `ParseHeader` all refer to
the same idea, and a query of "parse header" should find all three. This module
splits identifiers into their parts while also keeping the identifier itself,
so both a loose phrase query and an exact symbol query hit the same document.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator

#: Runs of word characters, the units an identifier can be built from.
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")

#: Split points inside an identifier: camelCase, PascalCase and acronym runs
#: such as `HTTPServer` -> `HTTP`, `Server`.
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z0-9]+|[A-Z]+|\d+")

#: Words that appear in nearly every file and carry no retrieval signal.
STOPWORDS: frozenset[str] = frozenset(
    """
    a an and are as at be been but by for from has have if in into is it its
    of on or that the their then there these this to was were will with
    self cls none true false null return returns param args kwargs
    def class import export const let var function type interface
    """.split()
)

MIN_TOKEN_LENGTH = 2
MAX_TOKEN_LENGTH = 40


def split_identifier(identifier: str) -> list[str]:
    """Split one identifier into its lowercase parts.

    >>> split_identifier("parseHTTPHeader")
    ['parse', 'http', 'header']
    >>> split_identifier("max_retry_count")
    ['max', 'retry', 'count']
    """
    parts: list[str] = []
    for piece in identifier.split("_"):
        if not piece:
            continue
        parts.extend(match.group(0).lower() for match in _CAMEL.finditer(piece))
    return parts


def tokenize(text: str, *, keep_stopwords: bool = False) -> list[str]:
    """Tokenise source text or a query into searchable terms.

    Each identifier contributes its own lowercase form *and* its constituent
    parts, so `parse_header` is retrievable by the exact name and by either
    word. Duplicate emission is intentional: term frequency should reflect
    that a compound name mentions both concepts.
    """
    tokens: list[str] = []
    for match in _WORD.finditer(text):
        word = match.group(0)
        if len(word) > MAX_TOKEN_LENGTH:
            continue
        lowered = word.lower()
        parts = split_identifier(word)

        if len(parts) > 1:
            tokens.append(lowered)
            tokens.extend(parts)
        elif parts:
            tokens.append(parts[0])

    return list(_filtered(tokens, keep_stopwords=keep_stopwords))


def _filtered(tokens: Iterable[str], *, keep_stopwords: bool) -> Iterator[str]:
    for token in tokens:
        if len(token) < MIN_TOKEN_LENGTH:
            continue
        if not keep_stopwords and token in STOPWORDS:
            continue
        yield token


def extract_symbols(text: str, limit: int = 64) -> tuple[str, ...]:
    """Collect distinct identifiers from a chunk, in order of first appearance.

    Used to give a chunk a compact symbol list for display and for boosting
    exact-name matches without re-scanning the full text.
    """
    seen: dict[str, None] = {}
    for match in _WORD.finditer(text):
        word = match.group(0)
        if word.isdigit() or len(word) < 3 or word.lower() in STOPWORDS:
            continue
        seen.setdefault(word, None)
        if len(seen) >= limit:
            break
    return tuple(seen)
