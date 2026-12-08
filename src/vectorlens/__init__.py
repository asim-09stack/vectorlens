"""VectorLens: hybrid semantic and lexical search over source code."""

from vectorlens.embedding import Embedder, HashingEmbedder, TransformerEmbedder
from vectorlens.errors import VectorLensError
from vectorlens.index import BM25Index, HNSWIndex
from vectorlens.search import SearchEngine
from vectorlens.types import Chunk, ChunkKind, IndexStats, ScoredChunk

__version__ = "0.1.0"

__all__ = [
    "BM25Index",
    "Chunk",
    "ChunkKind",
    "Embedder",
    "HNSWIndex",
    "HashingEmbedder",
    "IndexStats",
    "ScoredChunk",
    "SearchEngine",
    "TransformerEmbedder",
    "VectorLensError",
    "__version__",
]
