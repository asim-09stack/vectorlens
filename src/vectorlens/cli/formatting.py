"""Terminal rendering for search results.

Written against raw ANSI rather than a colour library: the package has exactly
one runtime dependency and it is not worth adding a second for this. Colour is
suppressed automatically when stdout is not a terminal, so piping output into
a file or another tool yields clean text.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence

from vectorlens.types import IndexStats, ScoredChunk

_CODES = {
    "reset": "\033[0m",
    "bold": "\033[1m",
    "dim": "\033[2m",
    "red": "\033[31m",
    "green": "\033[32m",
    "yellow": "\033[33m",
    "blue": "\033[34m",
    "magenta": "\033[35m",
    "cyan": "\033[36m",
}

KIND_COLOUR = {
    "module": "magenta",
    "class": "yellow",
    "function": "green",
    "method": "cyan",
    "block": "blue",
}


def colour_enabled(stream: object | None = None) -> bool:
    """Respect NO_COLOR and whether the stream is a TTY."""
    if os.environ.get("NO_COLOR"):
        return False
    target = stream if stream is not None else sys.stdout
    return bool(getattr(target, "isatty", lambda: False)())


def paint(text: str, colour: str, *, enabled: bool = True) -> str:
    if not enabled or colour not in _CODES:
        return text
    return f"{_CODES[colour]}{text}{_CODES['reset']}"


def format_results(
    results: Sequence[ScoredChunk],
    *,
    context_lines: int = 0,
    show_scores: bool = True,
    colour: bool = True,
) -> str:
    """Render ranked results as a readable block per hit."""
    if not results:
        return paint("No matches.", "dim", enabled=colour)

    blocks: list[str] = []
    for position, result in enumerate(results, start=1):
        chunk = result.chunk
        kind = paint(
            f"{chunk.kind.value:<8}", KIND_COLOUR.get(chunk.kind.value, "blue"), enabled=colour
        )
        title = paint(chunk.qualname or chunk.path, "bold", enabled=colour)
        heading = f"{position:>2}. {kind} {title}"
        lines = [heading, f"    {paint(chunk.location, 'dim', enabled=colour)}"]

        if show_scores:
            evidence = ", ".join(f"{name} #{rank}" for name, rank in sorted(result.ranks.items()))
            lines.append(
                f"    {paint(f'score {result.score:.4f}', 'dim', enabled=colour)}"
                f"{paint(f'  ({evidence})', 'dim', enabled=colour) if evidence else ''}"
            )
        if chunk.signature:
            lines.append(f"    {paint(chunk.signature, 'cyan', enabled=colour)}")
        if chunk.docstring:
            summary = chunk.docstring.strip().splitlines()[0]
            lines.append(f"    {paint(summary[:96], 'dim', enabled=colour)}")
        if context_lines > 0:
            lines.append("")
            lines.extend(_preview(result, context_lines, colour=colour))

        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _preview(result: ScoredChunk, context_lines: int, *, colour: bool) -> list[str]:
    """First `context_lines` source lines of a chunk, with line numbers."""
    source = result.chunk.text.splitlines()[:context_lines]
    width = len(str(result.chunk.start_line + len(source)))
    out: list[str] = []
    for offset, line in enumerate(source):
        number = str(result.chunk.start_line + offset).rjust(width)
        out.append(f"    {paint(number, 'dim', enabled=colour)} │ {line}")
    if len(result.chunk.text.splitlines()) > context_lines:
        out.append(f"    {' ' * width} {paint('…', 'dim', enabled=colour)}")
    return out


def format_stats(stats: IndexStats, *, embedder: str, colour: bool = True) -> str:
    """Render index statistics as an aligned key/value block."""
    rows = [
        ("chunks", f"{stats.chunks:,}"),
        ("files", f"{stats.files:,}"),
        ("vocabulary", f"{stats.vocabulary:,} terms"),
        ("dimensions", str(stats.vector_dimensions)),
        ("mean chunk", f"{stats.mean_chunk_lines:.1f} lines"),
        ("embedder", embedder),
        (
            "languages",
            ", ".join(f"{name} ({count})" for name, count in sorted(stats.languages.items())),
        ),
    ]
    width = max(len(label) for label, _ in rows)
    return "\n".join(
        f"{paint(label.rjust(width), 'dim', enabled=colour)}  {value}" for label, value in rows
    )
