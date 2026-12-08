"""Chunking: AST-driven for Python, windowed elsewhere, plus the repo walk."""

from __future__ import annotations

from pathlib import Path

import pytest

from vectorlens.chunking import LineWindowChunker, PythonChunker, chunker_for, walk_source_files
from vectorlens.chunking.base import make_chunk_id
from vectorlens.chunking.registry import is_indexable
from vectorlens.types import ChunkKind

MODULE = '''
"""Module docstring."""

import os

CONSTANT = 3


@decorator(option=True)
def standalone(a: int, b: str = "x", *args, key: bool = False, **kwargs) -> dict:
    """Does a thing."""
    return {}


async def fetch(url: str) -> bytes:
    """Async functions are chunked the same way."""
    return b""


class Service:
    """A service."""

    attribute = 1

    def __init__(self, name: str) -> None:
        self.name = name

    @property
    def label(self) -> str:
        """Human-readable name."""
        return self.name
'''


class TestPythonChunker:
    @pytest.fixture
    def chunks(self):
        return PythonChunker().chunk("app/service.py", MODULE)

    def test_reports_its_language(self):
        assert PythonChunker().language == "python"

    def test_produces_a_module_header_chunk_for_imports_and_constants(self, chunks):
        header = chunks[0]
        assert header.kind is ChunkKind.MODULE
        assert header.qualname == "app.service"
        assert "CONSTANT = 3" in header.text
        assert header.docstring == "Module docstring."

    def test_names_every_symbol_with_its_qualified_path(self, chunks):
        names = {chunk.qualname for chunk in chunks}
        assert names == {
            "app.service",
            "app.service.standalone",
            "app.service.fetch",
            "app.service.Service",
        }

    def test_captures_signatures_including_every_argument_form(self, chunks):
        standalone = next(c for c in chunks if c.qualname.endswith("standalone"))
        assert standalone.signature == (
            "def standalone(a: int, b: str, *args, key: bool, **kwargs) -> dict"
        )

    def test_marks_async_functions_in_the_signature(self, chunks):
        assert next(c for c in chunks if c.qualname.endswith("fetch")).signature.startswith(
            "async def fetch"
        )

    def test_includes_decorators_in_the_chunk_body(self, chunks):
        standalone = next(c for c in chunks if c.qualname.endswith("standalone"))
        assert "@decorator(option=True)" in standalone.text

    def test_extracts_docstrings(self, chunks):
        standalone = next(c for c in chunks if c.qualname.endswith("standalone"))
        assert standalone.docstring == "Does a thing."

    def test_distinguishes_methods_from_functions(self):
        # Force the split path: a class only decomposes once it exceeds the budget.
        chunks = PythonChunker(max_lines=6).chunk("app/service.py", MODULE)
        kinds = {chunk.qualname: chunk.kind for chunk in chunks}
        assert kinds["app.service.standalone"] is ChunkKind.FUNCTION
        assert kinds["app.service.Service.__init__"] is ChunkKind.METHOD
        assert kinds["app.service.Service.label"] is ChunkKind.METHOD
        assert kinds["app.service.Service"] is ChunkKind.CLASS

    def test_line_ranges_point_at_the_real_source(self, chunks):
        lines = MODULE.splitlines()
        for chunk in chunks:
            assert chunk.text == "\n".join(lines[chunk.start_line - 1 : chunk.end_line])

    def test_small_classes_stay_whole(self):
        source = "class Tiny:\n    def a(self):\n        pass\n"
        chunks = PythonChunker().chunk("t.py", source)
        assert [c.kind for c in chunks] == [ChunkKind.CLASS]

    def test_large_classes_split_into_declaration_and_methods(self):
        body = "\n".join(f"    def method_{i}(self):\n        return {i}\n" for i in range(40))
        chunks = PythonChunker(max_lines=20).chunk("big.py", f"class Big:\n{body}")
        assert sum(1 for c in chunks if c.kind is ChunkKind.METHOD) == 40
        assert any(c.kind is ChunkKind.CLASS for c in chunks)

    def test_falls_back_to_windowing_when_the_file_does_not_parse(self):
        chunks = PythonChunker().chunk("broken.py", "def oops(:\n  not python\n" * 3)
        assert chunks, "a syntax error must not drop the file from the index"
        assert all(chunk.kind is ChunkKind.BLOCK for chunk in chunks)

    def test_empty_source_yields_nothing(self):
        assert PythonChunker().chunk("empty.py", "") == []

    def test_captures_class_bases(self):
        chunks = PythonChunker().chunk("x.py", "class Child(Base, metaclass=Meta):\n    pass\n")
        assert chunks[0].signature == "class Child(Base, metaclass=Meta)"


class TestLineWindowChunker:
    def test_rejects_impossible_configuration(self):
        with pytest.raises(ValueError, match="max_lines"):
            LineWindowChunker(max_lines=0)
        with pytest.raises(ValueError, match="overlap"):
            LineWindowChunker(max_lines=10, overlap=10)

    def test_short_files_become_a_single_chunk(self):
        chunks = LineWindowChunker("go").chunk("a.go", "package main\n\nfunc main() {}\n")
        assert len(chunks) == 1
        assert chunks[0].language == "go"

    def test_windows_never_exceed_the_configured_size(self):
        source = "\n".join(f"line {i}" for i in range(500))
        for chunk in LineWindowChunker(max_lines=40, overlap=5).chunk("a.txt", source):
            assert chunk.line_count <= 40

    def test_consecutive_windows_overlap(self):
        source = "\n".join(f"line {i}" for i in range(300))
        chunks = LineWindowChunker(max_lines=50, overlap=10).chunk("a.txt", source)
        assert len(chunks) > 1
        assert chunks[1].start_line < chunks[0].end_line, "context must carry across the seam"

    def test_whitespace_only_files_produce_nothing(self):
        assert LineWindowChunker().chunk("blank.txt", "\n\n   \n") == []

    def test_chunks_cover_the_whole_file(self):
        source = "\n".join(f"line {i}" for i in range(237))
        chunks = LineWindowChunker(max_lines=40, overlap=5).chunk("a.txt", source)
        assert chunks[0].start_line == 1
        assert chunks[-1].end_line == 237


class TestChunkIdentity:
    def test_ids_are_stable_across_runs(self):
        assert make_chunk_id("a.py", "mod.fn", 10) == make_chunk_id("a.py", "mod.fn", 10)

    def test_ids_differ_by_location(self):
        assert make_chunk_id("a.py", "mod.fn", 10) != make_chunk_id("a.py", "mod.fn", 11)
        assert make_chunk_id("a.py", "mod.fn", 10) != make_chunk_id("b.py", "mod.fn", 10)

    def test_id_survives_a_body_change(self):
        """Ids are positional so an edited function can be updated in place."""
        first = PythonChunker().chunk("x.py", "def f():\n    return 1\n")[0]
        second = PythonChunker().chunk("x.py", "def f():\n    return 2\n")[0]
        assert first.chunk_id == second.chunk_id
        assert first.text != second.text


class TestRegistry:
    def test_python_files_get_the_ast_chunker(self):
        assert isinstance(chunker_for("a.py"), PythonChunker)
        assert isinstance(chunker_for(Path("pkg/b.pyi")), PythonChunker)

    def test_other_languages_get_a_labelled_window_chunker(self):
        assert chunker_for("a.go").language == "go"
        assert chunker_for("a.tsx").language == "typescript"
        assert chunker_for("a.unknown").language == "text"

    def test_walk_skips_vendored_generated_and_hidden_files(self, sample_project: Path):
        found = {str(p.relative_to(sample_project)) for p in walk_source_files(sample_project)}
        assert found == {"app/auth.py", "app/billing.py", "README.md", "parser.go"}

    def test_walk_is_sorted_for_reproducible_builds(self, sample_project: Path):
        paths = [str(p) for p in walk_source_files(sample_project)]
        assert paths == sorted(paths)

    def test_walking_a_single_file_yields_just_that_file(self, sample_project: Path):
        target = sample_project / "app" / "auth.py"
        assert list(walk_source_files(target)) == [target]

    def test_unsupported_extensions_are_not_indexable(self, tmp_path: Path):
        binary = tmp_path / "image.png"
        binary.write_bytes(b"\x89PNG")
        assert not is_indexable(binary)

    def test_oversized_files_are_skipped(self, tmp_path: Path):
        big = tmp_path / "huge.py"
        big.write_text("x = 1\n" * 300_000, encoding="utf-8")
        assert not is_indexable(big)
