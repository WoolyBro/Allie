"""The playground's Python side, in CPython: playground/src/bridge.py
(what the browser calls) and playground/build.py (what it ships).

The browser itself is tested by Playwright (playground/tests/); these
run everywhere, and pin the two things that would break it silently: a
dependency on llvmlite, and output that isn't valid JSON.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from types import ModuleType

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_DATA = (
    "tests/fixtures/AAPL_sample.csv",
    "examples/data/ACME.csv",
    "examples/data/BOLT.csv",
    "examples/data/CORE.csv",
)


def _lay_out(directory: Path) -> None:
    """The data files, at the paths the browser writes them to."""
    for relative in _DATA:
        (directory / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(_ROOT / relative, directory / relative)


def _module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def bridge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """The bridge in a working directory laid out like the browser's."""
    _lay_out(tmp_path)
    monkeypatch.chdir(tmp_path)
    return _module("bridge", _ROOT / "playground" / "src" / "bridge.py")


_EXAMPLES = (
    "hello_world",
    "blended",
    "cheat_demo",
    "rigor",
    "risk",
    "portfolio",
    "split",
    "walk_forward",
    "snooping_demo",
)


def _example(name: str) -> str:
    return (_ROOT / "examples" / f"{name}.qs").read_text(encoding="utf-8")


def test_an_honest_run_returns_its_output_and_equity_curve(bridge: ModuleType) -> None:
    result = json.loads(bridge.run(_example("hello_world"), "run", "tree"))
    assert result["exit"] == 0 and "BACKTEST RESULTS" in result["stdout"]
    assert result["marks"] == []
    (backtest,) = result["backtests"]
    assert backtest["strategy"] == "MyFirstStrategy" and len(backtest["equity"]) == 60


def test_the_cheat_is_marked_where_the_cli_points(bridge: ModuleType) -> None:
    result = json.loads(bridge.run(_example("cheat_demo"), "run", "ir"))
    assert result["exit"] == 1 and "error: look-ahead bias" in result["stderr"]
    errors = [m for m in result["marks"] if m["severity"] == "error"]
    assert [(m["line"], m["column"], m["length"]) for m in errors] == [(10, 10, 8), (11, 10, 8)]
    assert any(m["severity"] == "info" for m in result["marks"])  # the notes
    assert result["backtests"] == []  # it never ran


@pytest.mark.parametrize(
    ("source", "line", "column"),
    [
        ("let x: Int = 1;\nlet y: Int = x % 0;\n", 2, 16),  # at run time: the operator
        ("let x: Int = 1.5;\n", 1, 14),  # a type error
        ("let x = 1 $ 2;\n", 1, 11),  # a lexical error
    ],
    ids=["runtime", "type", "lexical"],
)
def test_every_kind_of_error_gets_a_mark(
    bridge: ModuleType, source: str, line: int, column: int
) -> None:
    result = json.loads(bridge.run(source, "run", "tree"))
    assert result["exit"] == 1
    assert (result["marks"][0]["line"], result["marks"][0]["column"]) == (line, column)


def test_the_audit_charts_only_the_program_as_written(bridge: ModuleType) -> None:
    result = json.loads(bridge.run(_example("cheat_demo"), "audit", "tree"))
    assert "look-ahead audit: FAILED" in result["stderr"]
    assert len(result["backtests"]) == 1  # not one per rerun


def test_missing_numbers_are_json_null_not_nan(bridge: ModuleType) -> None:
    source = (
        'let p = load("tests/fixtures/AAPL_sample.csv");\n'
        "strategy Never { when p.close < 0.0: buy(); }\n"
        "backtest Never on p from 0 to 60;\n"
    )
    text = bridge.run(source, "run", "tree")
    assert "NaN" not in text
    json.loads(text)  # strict JSON, as JavaScript parses it


def test_the_bridge_needs_no_llvmlite(tmp_path: Path) -> None:
    """The browser has no llvmlite. Block it and run every example."""
    _lay_out(tmp_path)
    script = (
        "import sys, json\n"
        "sys.modules['llvmlite'] = None\n"  # any import of it now fails
        f"sys.path.insert(0, {str(_ROOT)!r})\n"
        f"exec(open({str(_ROOT / 'playground' / 'src' / 'bridge.py')!r}).read())\n"
        "codes = {}\n"
        f"for name in {list(_EXAMPLES)!r}:\n"
        f"    source = open({str(_ROOT / 'examples')!r} + '/' + name + '.qs').read()\n"
        "    codes[name] = json.loads(run(source, 'run', 'ir'))['exit']\n"
        "print(json.dumps(codes))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=tmp_path, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        "hello_world": 0, "blended": 0, "cheat_demo": 1, "rigor": 0, "risk": 0,
        "portfolio": 0, "split": 0, "walk_forward": 0, "snooping_demo": 1,
    }  # fmt: skip


def test_the_build_ships_allie_without_codegen(tmp_path: Path) -> None:
    build = _module("playground_build", _ROOT / "playground" / "build.py")
    build.build(tmp_path / "dist")
    dist = tmp_path / "dist"
    names = zipfile.ZipFile(dist / "allie.zip").namelist()
    assert "allie/cli.py" in names and "allie/stdlib/significance.py" in names
    assert not any(name.startswith("allie/codegen/") for name in names)
    words = json.loads((dist / "words.json").read_text(encoding="utf-8"))
    assert {"strategy", "when", "let"} <= set(words["keywords"]) and "ts" not in words["keywords"]
    assert {"SMA", "deflated_sharpe", "load"} <= set(words["builtins"])
    assert {"Series", "Float", "PriceSeries"} <= set(words["types"])
    examples = json.loads((dist / "examples.json").read_text(encoding="utf-8"))
    assert list(examples) == list(_EXAMPLES)
    assert json.loads((dist / "data.json").read_text(encoding="utf-8")) == list(_DATA)
    for relative in _DATA:
        assert (dist / "data" / relative).read_bytes() == (_ROOT / relative).read_bytes()
