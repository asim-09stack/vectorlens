"""AST-based chunking for Python sources.

Parsing beats regex here for a reason that shows up immediately in results: a
decorated, multi-line `def` signature with a nested function inside it has no
reliable textual boundary, but it has an exact one in the tree. Using `ast`
also yields the qualified name, the signature and the docstring for free, and
those are the fields that make a search result readable at a glance.

Falls back to window chunking when a file does not parse, so a syntax error in
one file never stops an index from being built.
"""

from __future__ import annotations

import ast

from vectorlens.chunking.base import (
    MAX_CHUNK_LINES,
    WINDOW_OVERLAP,
    LineWindowChunker,
    build_chunk,
)
from vectorlens.types import Chunk, ChunkKind

FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef


class PythonChunker:
    """Splits a Python module into module-header, class and function chunks."""

    def __init__(self, *, max_lines: int = MAX_CHUNK_LINES) -> None:
        if max_lines <= 0:
            raise ValueError("max_lines must be positive")
        self._max_lines = max_lines
        # The fallback's overlap must stay below its window, which a small
        # max_lines would otherwise violate.
        self._fallback = LineWindowChunker(
            "python",
            max_lines=max_lines,
            overlap=min(WINDOW_OVERLAP, max_lines - 1),
        )

    @property
    def language(self) -> str:
        return "python"

    def chunk(self, path: str, source: str) -> list[Chunk]:
        try:
            tree = ast.parse(source)
        except (SyntaxError, ValueError):
            # A file we cannot parse is still worth indexing lexically.
            return self._fallback.chunk(path, source)

        lines = source.splitlines()
        if not lines:
            return []

        chunks: list[Chunk] = []
        header_end = self._header_end(tree, len(lines))
        if header_end >= 1 and any(line.strip() for line in lines[:header_end]):
            chunks.append(
                build_chunk(
                    path=path,
                    lines=lines,
                    start_line=1,
                    end_line=header_end,
                    kind=ChunkKind.MODULE,
                    qualname=_module_name(path),
                    language="python",
                    docstring=ast.get_docstring(tree) or "",
                )
            )

        for node in tree.body:
            chunks.extend(self._from_node(path, lines, node, prefix=_module_name(path)))
        return chunks

    # ----------------------------------------------------------- internals

    def _from_node(
        self, path: str, lines: list[str], node: ast.stmt, *, prefix: str
    ) -> list[Chunk]:
        if isinstance(node, ast.ClassDef):
            return self._from_class(path, lines, node, prefix=prefix)
        if isinstance(node, FunctionNode):
            return [self._from_function(path, lines, node, prefix=prefix, kind=ChunkKind.FUNCTION)]
        return []

    def _from_class(
        self, path: str, lines: list[str], node: ast.ClassDef, *, prefix: str
    ) -> list[Chunk]:
        qualname = f"{prefix}.{node.name}" if prefix else node.name
        start, end = _span(node)
        methods = [child for child in node.body if isinstance(child, FunctionNode)]

        # A small class stays whole: splitting it would scatter fields and
        # methods that only make sense together.
        if not methods or (end - start + 1) <= self._max_lines:
            return [
                build_chunk(
                    path=path,
                    lines=lines,
                    start_line=start,
                    end_line=end,
                    kind=ChunkKind.CLASS,
                    qualname=qualname,
                    language="python",
                    signature=_class_signature(node),
                    docstring=ast.get_docstring(node) or "",
                )
            ]

        # A large class becomes a declaration chunk plus one chunk per method,
        # so a method-level match is returned on its own.
        declaration_end = min(methods[0].lineno - 1, end)
        chunks = [
            build_chunk(
                path=path,
                lines=lines,
                start_line=start,
                end_line=max(declaration_end, start),
                kind=ChunkKind.CLASS,
                qualname=qualname,
                language="python",
                signature=_class_signature(node),
                docstring=ast.get_docstring(node) or "",
            )
        ]
        for method in methods:
            chunks.append(
                self._from_function(path, lines, method, prefix=qualname, kind=ChunkKind.METHOD)
            )
        return chunks

    def _from_function(
        self,
        path: str,
        lines: list[str],
        node: FunctionNode,
        *,
        prefix: str,
        kind: ChunkKind,
    ) -> Chunk:
        start, end = _span(node)
        return build_chunk(
            path=path,
            lines=lines,
            start_line=start,
            end_line=end,
            kind=kind,
            qualname=f"{prefix}.{node.name}" if prefix else node.name,
            language="python",
            signature=_function_signature(node),
            docstring=ast.get_docstring(node) or "",
        )

    @staticmethod
    def _header_end(tree: ast.Module, total_lines: int) -> int:
        """Last line before the first class or function definition."""
        for node in tree.body:
            if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
                return max(_span(node)[0] - 1, 0)
        return total_lines


def _span(node: ast.stmt) -> tuple[int, int]:
    """1-based inclusive line range of a node, decorators included.

    `node.lineno` points at the `def`/`class` keyword, so decorators would be
    dropped — and a decorator is often the most searchable part of a handler.
    """
    start = node.lineno
    decorators = getattr(node, "decorator_list", [])
    if decorators:
        start = min(start, min(decorator.lineno for decorator in decorators))
    return start, getattr(node, "end_lineno", None) or node.lineno


def _function_signature(node: FunctionNode) -> str:
    args = node.args
    parts: list[str] = []

    for index, arg in enumerate(args.posonlyargs + args.args):
        parts.append(_format_arg(arg))
        if args.posonlyargs and index == len(args.posonlyargs) - 1:
            parts.append("/")
    if args.vararg:
        parts.append(f"*{_format_arg(args.vararg)}")
    elif args.kwonlyargs:
        parts.append("*")
    parts.extend(_format_arg(arg) for arg in args.kwonlyargs)
    if args.kwarg:
        parts.append(f"**{_format_arg(args.kwarg)}")

    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    returns = f" -> {ast.unparse(node.returns)}" if node.returns else ""
    return f"{prefix} {node.name}({', '.join(parts)}){returns}"


def _format_arg(arg: ast.arg) -> str:
    return f"{arg.arg}: {ast.unparse(arg.annotation)}" if arg.annotation else arg.arg


def _class_signature(node: ast.ClassDef) -> str:
    bases = [ast.unparse(base) for base in node.bases]
    bases.extend(f"{kw.arg}={ast.unparse(kw.value)}" for kw in node.keywords if kw.arg)
    return f"class {node.name}({', '.join(bases)})" if bases else f"class {node.name}"


def _module_name(path: str) -> str:
    """Dotted module name inferred from a path, without the extension."""
    cleaned = path.replace("\\", "/").removesuffix(".py")
    parts = [part for part in cleaned.split("/") if part not in ("", ".", "src")]
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)
