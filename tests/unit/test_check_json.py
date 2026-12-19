"""`allie check --json` (allie/findings.py): the same findings as
`allie check`, as data.

The central test runs both on the same programs -- every example, every
integration fixture, and one program per kind of error -- and requires
the same exit code and the same errors at the same positions. So the
JSON can't quietly report less than the text, or drift from it.
"""

from __future__ import annotations

import io
import json
import re
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest

from allie import findings
from allie.cli import main

_ROOT = Path(__file__).resolve().parents[2]

# One program per kind of finding, and what each is.
_BROKEN = {
    "lexical": "let x = 1 $ 2;\nlet y = @;\n",
    "syntax": "let x = (1 + ;\n",
    "scope": "break;\nprint(zz);\n",
    "type": 'let x: Int = "a";\nlet y: Int = true;\n',
    "look-ahead": (_ROOT / "examples" / "cheat_demo.qs").read_text(encoding="utf-8"),
    "data-snooping": (_ROOT / "examples" / "snooping_demo.qs").read_text(encoding="utf-8"),
}


def _programs() -> list[tuple[str, str]]:
    paths = sorted((_ROOT / "examples").glob("*.qs")) + sorted(
        (_ROOT / "tests" / "integration" / "fixtures").glob("*.qs")
    )
    named = [(path.name, path.read_text(encoding="utf-8")) for path in paths]
    return named + [(f"broken-{kind}", source) for kind, source in _BROKEN.items()]


def _cli(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


_TEXT_POSITION = re.compile(r"^(?:error: .*\((\d+):(\d+)\)|\w+Error: .*Line (\d+), Column (\d+))$")


def _text_positions(stderr: str) -> list[tuple[int, int]]:
    """Where each error `allie check` printed is; notes and excerpts skipped."""
    positions = []
    for line in stderr.splitlines():
        found = _TEXT_POSITION.match(line)
        if found:
            numbers = [int(group) for group in found.groups() if group is not None]
            positions.append((numbers[0], numbers[1]))
    return positions


@pytest.fixture(autouse=True)
def _in_the_repo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(_ROOT)


@pytest.mark.parametrize(("name", "source"), _programs(), ids=lambda value: str(value)[:30])
def test_json_reports_exactly_what_the_text_does(name: str, source: str, tmp_path: Path) -> None:
    path = tmp_path / "program.qs"
    path.write_text(source, encoding="utf-8")
    text_code, _, text_err = _cli("check", str(path))
    json_code, json_out, json_err = _cli("check", "--json", str(path))

    assert json_code == text_code
    assert json_err == ""  # everything is in the document
    (report,) = json.loads(json_out)["files"]
    errors = [d for d in report["diagnostics"] if d["severity"] == "error"]
    assert report["ok"] == (not errors) == (text_code == 0)
    assert [(d["line"], d["column"]) for d in errors] == _text_positions(text_err)


@pytest.mark.parametrize("kind", sorted(_BROKEN))
def test_each_pass_reports_its_kind(kind: str) -> None:
    found = findings.check(_BROKEN[kind])
    assert found and {finding.kind for finding in found} == {kind}


def test_notes_travel_with_their_error() -> None:
    (first, *_) = findings.check(_BROKEN["data-snooping"])
    assert first.hint is not None and first.hint.startswith("sweep on the training part")
    assert [note.message for note in first.related] == [
        "the loop starts here",
        "'test' is sealed here",
    ]
    assert all(note.length >= 1 for note in first.related)


def test_the_document_shape(tmp_path: Path) -> None:
    good = tmp_path / "good.qs"
    good.write_text("print(1);\n", encoding="utf-8")
    code, out, _ = _cli("check", "--json", str(good), str(tmp_path / "missing.qs"))
    document = json.loads(out)
    assert document["version"] == findings.SCHEMA_VERSION
    assert [f["ok"] for f in document["files"]] == [True, False]
    assert document["files"][1]["error"].startswith("no such file")
    assert code == 2  # unreadable, nothing else wrong: a usage error, as for `allie check`


def test_slang_is_honoured(tmp_path: Path) -> None:
    path = tmp_path / "slang.qs"
    path.write_text("ts x = 1;\nprint(x);\n", encoding="utf-8")
    assert _cli("check", "--json", str(path))[0] == 1
    assert _cli("check", "--json", "--slang", str(path))[0] == 0


def test_json_with_audit_is_refused() -> None:
    with pytest.raises(SystemExit) as stopped, redirect_stderr(io.StringIO()):
        main(["check", "--json", "--audit", "examples/hello_world.qs"])
    assert stopped.value.code == 2
