"""Core value types shared across indexing, search and the CLI.

Everything here is immutable and JSON-serialisable: an index is persisted by
writing these structures out, and reloading one must reproduce identical
search behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ChunkKind(str, Enum):
    """What a chunk represents in the source file it came from."""

    MODULE = "module"
    CLASS = "class"
    FUNCTION = "function"
    METHOD = "method"
    BLOCK = "block"


@dataclass(frozen=True, slots=True)
class Chunk:
    """A retrievable unit of source code.

    Chunks are addressed by `chunk_id`, which is derived from the file path and
    the symbol's qualified name so that re-indexing an unchanged file yields
    identical ids and the index stays stable across runs.
    """

    chunk_id: str
    path: str
    text: str
    start_line: int
    end_line: int
    kind: ChunkKind = ChunkKind.BLOCK
    #: Dotted name of the symbol, e.g. ``Parser.parse_header``.
    qualname: str = ""
    language: str = "text"
    signature: str = ""
    docstring: str = ""
    #: Names referenced by the chunk; mixed into the lexical index.
    symbols: tuple[str, ...] = ()

    @property
    def line_count(self) -> int:
        return self.end_line - self.start_line + 1

    @property
    def location(self) -> str:
        """``path:start-end``, the form editors and terminals understand."""
        return f"{self.path}:{self.start_line}-{self.end_line}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "path": self.path,
            "text": self.text,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "kind": self.kind.value,
            "qualname": self.qualname,
            "language": self.language,
            "signature": self.signature,
            "docstring": self.docstring,
            "symbols": list(self.symbols),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Chunk:
        return cls(
            chunk_id=data["chunk_id"],
            path=data["path"],
            text=data["text"],
            start_line=data["start_line"],
            end_line=data["end_line"],
            kind=ChunkKind(data.get("kind", "block")),
            qualname=data.get("qualname", ""),
            language=data.get("language", "text"),
            signature=data.get("signature", ""),
            docstring=data.get("docstring", ""),
            symbols=tuple(data.get("symbols", ())),
        )


@dataclass(frozen=True, slots=True)
class ScoredChunk:
    """A chunk with its fused score and the per-retriever evidence behind it."""

    chunk: Chunk
    score: float
    #: Rank in each retriever that returned it, 1-based. Absent means not returned.
    ranks: dict[str, int] = field(default_factory=dict)
    #: Raw per-retriever scores, kept for explainability rather than ranking.
    components: dict[str, float] = field(default_factory=dict)

    def explain(self) -> str:
        parts = [f"{name}#{rank}" for name, rank in sorted(self.ranks.items())]
        return f"{self.score:.4f} via {', '.join(parts) if parts else 'none'}"


@dataclass(frozen=True, slots=True)
class IndexStats:
    """Summary of a built index, reported by the CLI and used in tests."""

    chunks: int
    files: int
    languages: dict[str, int]
    vector_dimensions: int
    vocabulary: int
    mean_chunk_lines: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunks": self.chunks,
            "files": self.files,
            "languages": dict(sorted(self.languages.items())),
            "vector_dimensions": self.vector_dimensions,
            "vocabulary": self.vocabulary,
            "mean_chunk_lines": round(self.mean_chunk_lines, 2),
        }
