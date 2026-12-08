"""Chunker selection by file type, plus the repository walk.

Picking a chunker is a lookup, but deciding *what to index at all* is where
most of the value is: walking a real repository means skipping vendored
dependencies, build output, binaries and lock files, none of which anyone wants
in their search results.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from vectorlens.chunking.base import Chunker, LineWindowChunker
from vectorlens.chunking.python_ast import PythonChunker

#: Extension -> language label for the fallback chunker.
LANGUAGE_BY_SUFFIX: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".kt": "kotlin",
    ".rb": "ruby",
    ".php": "php",
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".cs": "csharp",
    ".swift": "swift",
    ".scala": "scala",
    ".sh": "shell",
    ".bash": "shell",
    ".sql": "sql",
    ".md": "markdown",
    ".rst": "restructuredtext",
    ".txt": "text",
    ".yml": "yaml",
    ".yaml": "yaml",
    ".toml": "toml",
    ".json": "json",
}

#: Directories never worth indexing. Matched by name at any depth.
IGNORED_DIRECTORIES: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".tox",
        ".nox",
        ".venv",
        "venv",
        "env",
        "node_modules",
        "vendor",
        "__pycache__",
        ".mypy_cache",
        ".ruff_cache",
        ".pytest_cache",
        "dist",
        "build",
        "target",
        "out",
        ".next",
        ".turbo",
        "coverage",
        "htmlcov",
        ".idea",
        ".vscode",
        "site-packages",
        ".cache",
    }
)

#: Files that are generated or enormous and add noise rather than signal.
IGNORED_FILENAMES: frozenset[str] = frozenset(
    {"package-lock.json", "pnpm-lock.yaml", "yarn.lock", "poetry.lock", "Cargo.lock", "go.sum"}
)

#: Skip anything larger than this; such files are generated far more often than written.
MAX_FILE_BYTES = 1_000_000


def chunker_for(path: str | Path) -> Chunker:
    """Return the most specific chunker available for a path."""
    suffix = Path(path).suffix.lower()
    if suffix in (".py", ".pyi"):
        return PythonChunker()
    return LineWindowChunker(LANGUAGE_BY_SUFFIX.get(suffix, "text"))


def is_indexable(path: Path) -> bool:
    """Whether a file should be considered for indexing at all."""
    if path.name in IGNORED_FILENAMES or path.name.startswith("."):
        return False
    if path.suffix.lower() not in LANGUAGE_BY_SUFFIX:
        return False
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            return False
    except OSError:
        return False
    return True


def walk_source_files(root: str | Path, *, follow_symlinks: bool = False) -> Iterator[Path]:
    """Yield indexable files under `root`, in a stable sorted order.

    Sorting matters: it makes an index build reproducible, which in turn makes
    the tests that assert on chunk ordering meaningful.
    """
    base = Path(root)
    if base.is_file():
        if is_indexable(base):
            yield base
        return

    for entry in sorted(base.rglob("*")):
        if any(part in IGNORED_DIRECTORIES for part in entry.parts):
            continue
        if entry.is_symlink() and not follow_symlinks:
            continue
        if entry.is_file() and is_indexable(entry):
            yield entry
