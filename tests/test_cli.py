"""CLI behaviour, driven in-process so exit codes and output are assertable."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from vectorlens.cli import build_parser, main


def run(*argv: str) -> tuple[int, str]:
    stream = io.StringIO()
    code = main(list(argv), stream)
    return code, stream.getvalue()


@pytest.fixture
def built_index(sample_project: Path, tmp_path: Path) -> Path:
    target = tmp_path / "idx"
    code, _ = run("index", str(sample_project), "-o", str(target), "--dimensions", "128")
    assert code == 0
    return target


class TestParser:
    def test_a_command_is_required(self):
        with pytest.raises(SystemExit):
            build_parser().parse_args([])

    def test_unknown_commands_are_rejected(self):
        with pytest.raises(SystemExit):
            build_parser().parse_args(["frobnicate"])

    def test_version_is_available(self):
        with pytest.raises(SystemExit) as caught:
            build_parser().parse_args(["--version"])
        assert caught.value.code == 0


class TestIndexCommand:
    def test_builds_an_index_and_reports_what_it_found(self, sample_project: Path, tmp_path: Path):
        target = tmp_path / "idx"
        code, output = run("index", str(sample_project), "-o", str(target))
        assert code == 0
        assert (target / "manifest.json").exists()
        assert "chunks" in output
        assert "python" in output
        assert str(target) in output

    def test_reports_when_there_is_nothing_to_index(self, tmp_path: Path):
        empty = tmp_path / "empty"
        empty.mkdir()
        code, output = run("index", str(empty), "-o", str(tmp_path / "idx"))
        assert code == 1
        assert "No indexable source files" in output

    def test_a_missing_path_exits_non_zero_with_an_explanation(self, tmp_path: Path):
        code, output = run("index", str(tmp_path / "nope"), "-o", str(tmp_path / "idx"))
        assert code == 1
        assert "does not exist" in output

    def test_index_parameters_are_forwarded(self, sample_project: Path, tmp_path: Path):
        target = tmp_path / "idx"
        code, _ = run(
            "index",
            str(sample_project),
            "-o",
            str(target),
            "--dimensions",
            "64",
            "--m",
            "8",
            "--ef-construction",
            "32",
        )
        assert code == 0
        manifest = json.loads((target / "manifest.json").read_text())
        assert manifest["dimensions"] == 64
        assert manifest["embedder"] == "hashing-64+ngrams"


class TestSearchCommand:
    def test_returns_ranked_results(self, built_index: Path):
        code, output = run("search", "session token", "-i", str(built_index), "-k", "3")
        assert code == 0
        assert "SessionStore" in output or "create_session" in output
        assert "result(s) in" in output

    def test_context_flag_prints_source_lines(self, built_index: Path):
        _, output = run("search", "generate_token", "-i", str(built_index), "-k", "1", "-C", "3")
        assert "│" in output, "a numbered source preview should be rendered"

    def test_json_output_is_machine_readable(self, built_index: Path):
        code, output = run("search", "invoice", "-i", str(built_index), "-k", "2", "--json")
        assert code == 0
        payload = json.loads(output)
        assert len(payload) <= 2
        assert {"score", "ranks", "path", "start_line", "qualname"} <= set(payload[0])

    def test_modes_are_selectable(self, built_index: Path):
        for mode in ("lexical", "semantic", "hybrid"):
            code, output = run("search", "retry", "-i", str(built_index), "-m", mode)
            assert code == 0
            assert f"({mode})" in output

    def test_filters_are_applied(self, built_index: Path):
        code, output = run(
            "search", "parse header", "-i", str(built_index), "--language", "go", "--json"
        )
        assert code == 0
        assert all(entry["language"] == "go" for entry in json.loads(output))

    def test_no_matches_is_reported_rather_than_crashing(self, built_index: Path):
        code, output = run("search", "session", "-i", str(built_index), "--language", "haskell")
        assert code == 0
        assert "No matches." in output

    def test_searching_without_an_index_explains_how_to_build_one(self, tmp_path: Path):
        code, output = run("search", "anything", "-i", str(tmp_path / "missing"))
        assert code == 1
        assert "vectorlens index" in output


class TestStatsCommand:
    def test_prints_a_summary(self, built_index: Path):
        code, output = run("stats", "-i", str(built_index))
        assert code == 0
        assert "chunks" in output and "embedder" in output

    def test_json_mode(self, built_index: Path):
        code, output = run("stats", "-i", str(built_index), "--json")
        assert code == 0
        payload = json.loads(output)
        assert payload["chunks"] > 0
        assert payload["embedder"].startswith("hashing-")

    def test_missing_index_is_reported(self, tmp_path: Path):
        assert run("stats", "-i", str(tmp_path / "nope"))[0] == 1


class TestRecallCommand:
    def test_reports_recall_across_beam_widths(self, built_index: Path):
        code, output = run("recall", "-i", str(built_index), "--sample", "5", "--ef", "8", "64")
        assert code == 0
        assert "ef=8" in output and "ef=64" in output
        assert "ms/query" in output

    def test_defaults_to_a_sweep(self, built_index: Path):
        code, output = run("recall", "-i", str(built_index), "--sample", "3")
        assert code == 0
        assert output.count("ef=") == 5


class TestColourHandling:
    def test_output_is_plain_when_not_a_terminal(self, built_index: Path):
        _, output = run("search", "session", "-i", str(built_index))
        assert "\x1b[" not in output, "StringIO is not a TTY, so no escapes"
