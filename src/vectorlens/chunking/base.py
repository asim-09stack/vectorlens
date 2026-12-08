"""Chunking interface and the language-agnostic fallback.

Retrieval quality is decided here more than anywhere else. A whole file is too
coarse — the match drowns in unrelated code — and a fixed window of N lines cuts
functions in half, so the retrieved text often cannot be read on its own. The
goal is chunks that correspond to something a developer would actually point at.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from vectorlens.tokenizer import extract_symbols
from vectorlens.types import Chunk, ChunkKind

#: Upper bound on chunk size; beyond this a unit is split into windows.
MAX_CHUNK_LINES = 120
#: Lines repeated between consecutive windows so a split keeps its context.
WINDOW_OVERLAP = 10
#: Units shorter than this are merged with their neighbour rather than indexed.
MIN_CHUNK_LINES = 2


@runtime_checkable
class Chunker(Protocol):
    """Splits one file's source into retrievable chunks."""

    @property
    def language(self) -> str: ...

    def chunk(self, path: str, source: str) -> list[Chunk]: ...


def make_chunk_id(path: str, qualname: str, start_line: int) -> str:
    """Stable identity for a chunk.

    Derived from content-independent coordinates so that re-indexing a file
    whose body changed keeps the same id, letting an index be updated in place
    rather than rebuilt.
    """
    digest = hashlib.blake2b(
        f"{path}::{qualname}::{start_line}".encode(), digest_size=8
    ).hexdigest()
    return f"{digest}"


def build_chunk(
    *,
    path: str,
    lines: Sequence[str],
    start_line: int,
    end_line: int,
    kind: ChunkKind,
    qualname: str,
    language: str,
    signature: str = "",
    docstring: str = "",
) -> Chunk:
    """Assemble a chunk from a 1-based inclusive line range."""
    text = "\n".join(lines[start_line - 1 : end_line])
    return Chunk(
        chunk_id=make_chunk_id(path, qualname, start_line),
        path=path,
        text=text,
        start_line=start_line,
        end_line=end_line,
        kind=kind,
        qualname=qualname,
        language=language,
        signature=signature,
        docstring=docstring,
        symbols=extract_symbols(text),
    )


class LineWindowChunker:
    """Fallback chunker for languages without a dedicated parser.

    Prefers to break on blank lines so that a chunk boundary lands between
    logical blocks instead of mid-expression, and falls back to a hard split
    only when a block exceeds the size budget on its own.
    """

    def __init__(
        self,
        language: str = "text",
        *,
        max_lines: int = MAX_CHUNK_LINES,
        overlap: int = WINDOW_OVERLAP,
    ) -> None:
        if max_lines <= 0:
            raise ValueError("max_lines must be positive")
        if not 0 <= overlap < max_lines:
            raise ValueError("overlap must be within [0, max_lines)")
        self._language = language
        self._max_lines = max_lines
        self._overlap = overlap

    @property
    def language(self) -> str:
        return self._language

    def chunk(self, path: str, source: str) -> list[Chunk]:
        lines = source.splitlines()
        if not any(line.strip() for line in lines):
            return []

        chunks: list[Chunk] = []
        for start, end in self._ranges(lines):
            if not any(line.strip() for line in lines[start - 1 : end]):
                continue
            chunks.append(
                build_chunk(
                    path=path,
                    lines=lines,
                    start_line=start,
                    end_line=end,
                    kind=ChunkKind.BLOCK,
                    qualname=f"{path}#{start}",
                    language=self._language,
                )
            )
        return chunks

    def _ranges(self, lines: Sequence[str]) -> list[tuple[int, int]]:
        """Yield 1-based inclusive ranges, breaking on blank lines where possible."""
        ranges: list[tuple[int, int]] = []
        start = 1
        total = len(lines)

        while start <= total:
            hard_end = min(start + self._max_lines - 1, total)
            if hard_end == total:
                ranges.append((start, hard_end))
                break

            # Walk back to the last blank line inside the window so the split
            # falls between blocks; give up if that would make the chunk tiny.
            split = hard_end
            while split > start + MIN_CHUNK_LINES and lines[split - 1].strip():
                split -= 1
            if split <= start + MIN_CHUNK_LINES:
                split = hard_end

            ranges.append((start, split))
            # Step forward, rewinding by the overlap so context is not lost at
            # the seam. `start + 1` guards against a zero-length step.
            next_start = split + 1 - self._overlap
            start = max(next_start, start + 1)
        return ranges
