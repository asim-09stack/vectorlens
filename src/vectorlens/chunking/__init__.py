"""Source chunking: AST-aware where possible, windowed otherwise."""

from vectorlens.chunking.base import Chunker, LineWindowChunker, build_chunk, make_chunk_id
from vectorlens.chunking.python_ast import PythonChunker
from vectorlens.chunking.registry import chunker_for, is_indexable, walk_source_files

__all__ = [
    "Chunker",
    "LineWindowChunker",
    "PythonChunker",
    "build_chunk",
    "chunker_for",
    "is_indexable",
    "make_chunk_id",
    "walk_source_files",
]
