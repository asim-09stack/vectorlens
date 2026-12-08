"""Exception hierarchy.

A single base class lets callers distinguish failures originating in
VectorLens from unrelated runtime errors.
"""

from __future__ import annotations


class VectorLensError(Exception):
    """Base class for every error raised by this package."""


class DimensionMismatchError(VectorLensError):
    """A vector did not match the dimensionality the index was built with."""

    def __init__(self, expected: int, received: int) -> None:
        super().__init__(f"Expected a {expected}-dimensional vector, received {received}")
        self.expected = expected
        self.received = received


class EmptyIndexError(VectorLensError):
    """A search was issued against an index containing no documents."""

    def __init__(self) -> None:
        super().__init__("Cannot search an empty index")


class PersistenceError(VectorLensError):
    """An index could not be written to or read back from disk."""


class UnsupportedFileError(VectorLensError):
    """A file could not be chunked by any registered chunker."""
