"""Command line interface.

Each sub-command is a thin function over the library so the CLI stays testable
without spawning a process: `main()` takes an argument list and an output
stream, and returns an exit code.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from vectorlens import __version__
from vectorlens.cli.formatting import colour_enabled, format_results, format_stats, paint
from vectorlens.embedding import HashingEmbedder, TransformerEmbedder
from vectorlens.errors import VectorLensError
from vectorlens.search import SearchEngine

DEFAULT_INDEX_DIR = ".vectorlens"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vectorlens",
        description="Hybrid semantic and lexical search over source code.",
    )
    parser.add_argument("--version", action="version", version=f"vectorlens {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    index = sub.add_parser("index", help="build an index from a file or directory")
    index.add_argument("path", help="file or directory to index")
    index.add_argument("-o", "--output", default=DEFAULT_INDEX_DIR, help="index directory")
    index.add_argument("--dimensions", type=int, default=384, help="embedding width")
    index.add_argument("--m", type=int, default=16, help="HNSW graph degree")
    index.add_argument("--ef-construction", type=int, default=200, help="HNSW build beam width")
    index.add_argument(
        "--embedder",
        choices=("hashing", "transformer"),
        default="hashing",
        help="hashing runs offline; transformer needs sentence-transformers installed",
    )
    index.add_argument("--model", default=None, help="model name when --embedder=transformer")

    search = sub.add_parser("search", help="search an existing index")
    search.add_argument("query", help="free text, a symbol name, or a phrase")
    search.add_argument("-i", "--index", default=DEFAULT_INDEX_DIR, help="index directory")
    search.add_argument("-k", "--limit", type=int, default=10, help="results to return")
    search.add_argument("-m", "--mode", choices=("hybrid", "lexical", "semantic"), default="hybrid")
    search.add_argument("--ef", type=int, default=None, help="vector beam width override")
    search.add_argument("--language", default=None, help="restrict to one language")
    search.add_argument("--path", default=None, help="restrict to paths with this prefix")
    search.add_argument("-C", "--context", type=int, default=0, help="source lines to preview")
    search.add_argument("--json", action="store_true", help="emit JSON instead of text")

    stats = sub.add_parser("stats", help="describe an existing index")
    stats.add_argument("-i", "--index", default=DEFAULT_INDEX_DIR)
    stats.add_argument("--json", action="store_true")

    recall = sub.add_parser("recall", help="measure vector recall against exact search")
    recall.add_argument("-i", "--index", default=DEFAULT_INDEX_DIR)
    recall.add_argument("-k", "--limit", type=int, default=10)
    recall.add_argument("--sample", type=int, default=50, help="queries to evaluate")
    recall.add_argument("--ef", type=int, nargs="*", default=None, help="beam widths to compare")

    return parser


def main(argv: Sequence[str] | None = None, stream: TextIO | None = None) -> int:
    """Entry point. Returns a process exit code rather than calling `sys.exit`."""
    out = stream if stream is not None else sys.stdout
    args = build_parser().parse_args(list(argv) if argv is not None else None)

    try:
        if args.command == "index":
            return _index(args, out)
        if args.command == "search":
            return _search(args, out)
        if args.command == "stats":
            return _stats(args, out)
        if args.command == "recall":
            return _recall(args, out)
    except VectorLensError as error:
        _fail(error, out)
        return 1
    except FileNotFoundError as error:
        _fail(error, out)
        return 1

    return 2  # pragma: no cover - argparse rejects unknown commands first


def _index(args: argparse.Namespace, out: TextIO) -> int:
    embedder = (
        TransformerEmbedder(args.model)
        if args.embedder == "transformer" and args.model
        else TransformerEmbedder()
        if args.embedder == "transformer"
        else HashingEmbedder(args.dimensions)
    )
    engine = SearchEngine(embedder, m=args.m, ef_construction=args.ef_construction)

    started = time.perf_counter()
    stats = engine.index_paths(args.path)
    elapsed = time.perf_counter() - started

    if stats.chunks == 0:
        message = f"No indexable source files under {args.path}"
        print(paint(message, "yellow", enabled=colour_enabled(out)), file=out)
        return 1

    engine.save(args.output)
    colour = colour_enabled(out)
    print(format_stats(stats, embedder=engine.embedder_name, colour=colour), file=out)
    print(
        paint(
            f"\nIndexed {stats.chunks:,} chunks from {stats.files:,} files "
            f"in {elapsed:.2f}s -> {args.output}",
            "green",
            enabled=colour,
        ),
        file=out,
    )
    return 0


def _search(args: argparse.Namespace, out: TextIO) -> int:
    engine = _load(args.index)
    started = time.perf_counter()
    results = engine.search(
        args.query,
        args.limit,
        mode=args.mode,
        ef=args.ef,
        language=args.language,
        path_prefix=args.path,
    )
    elapsed = (time.perf_counter() - started) * 1000

    if args.json:
        payload = [
            {
                "score": round(result.score, 6),
                "ranks": result.ranks,
                "components": {k: round(v, 6) for k, v in result.components.items()},
                **result.chunk.to_dict(),
            }
            for result in results
        ]
        print(json.dumps(payload, indent=2), file=out)
        return 0

    colour = colour_enabled(out)
    print(format_results(results, context_lines=args.context, colour=colour), file=out)
    summary = f"\n{len(results)} result(s) in {elapsed:.1f}ms ({args.mode})"
    print(paint(summary, "dim", enabled=colour), file=out)
    return 0


def _stats(args: argparse.Namespace, out: TextIO) -> int:
    engine = _load(args.index)
    stats = engine.stats()
    if args.json:
        payload = {**stats.to_dict(), "embedder": engine.embedder_name}
        print(json.dumps(payload, indent=2), file=out)
    else:
        rendered = format_stats(stats, embedder=engine.embedder_name, colour=colour_enabled(out))
        print(rendered, file=out)
    return 0


def _recall(args: argparse.Namespace, out: TextIO) -> int:
    """Report recall@k across beam widths.

    An approximate index that is never measured is an index whose quality
    nobody knows, so this is a first-class command rather than a benchmark
    script hidden in a directory.
    """
    engine = _load(args.index)
    widths = args.ef or [16, 32, 64, 128, 256]
    colour = colour_enabled(out)

    heading = f"recall@{args.limit} over {args.sample} sampled queries"
    print(paint(heading, "bold", enabled=colour), file=out)
    for ef in widths:
        started = time.perf_counter()
        recall = engine.measure_recall(sample=args.sample, limit=args.limit, ef=ef)
        elapsed = (time.perf_counter() - started) * 1000 / max(args.sample, 1)
        bar = "█" * round(recall * 30)
        print(f"  ef={ef:<4} {recall:6.1%}  {bar:<30} {elapsed:5.2f}ms/query", file=out)
    return 0


def _fail(error: Exception, out: TextIO) -> None:
    print(paint(f"error: {error}", "red", enabled=colour_enabled(out)), file=out)


def _load(directory: str) -> SearchEngine:
    path = Path(directory)
    if not path.exists():
        raise VectorLensError(
            f"No index at {directory}. Build one first: vectorlens index <path> -o {directory}"
        )
    return SearchEngine.load(path)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
