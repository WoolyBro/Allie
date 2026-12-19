"""The VS Code extension's Python-side contracts (editors/vscode/).

Its JavaScript has its own tests (`npm test` there, run in CI by
.github/workflows/vscode.yml). These check what ties it to the compiler:
the generated grammar is current and covers every keyword, and the
extension reads the report version `allie check --json` writes.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from types import ModuleType

import allie
from allie import findings
from allie.lexer.keywords import KEYWORD_ALIASES

_EXTENSION = Path(__file__).resolve().parents[2] / "editors" / "vscode"


def _build_grammar() -> ModuleType:
    spec = importlib.util.spec_from_file_location("build_grammar", _EXTENSION / "build_grammar.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_committed_grammar_is_what_the_generator_writes() -> None:
    committed = (_EXTENSION / "syntaxes" / "allie.tmLanguage.json").read_text(encoding="utf-8")
    assert committed == _build_grammar().render(), "run: python editors/vscode/build_grammar.py"


def test_every_keyword_spelling_is_highlighted() -> None:
    grammar = json.loads(_build_grammar().render())
    rules = grammar["repository"]["keywords-slang"]["patterns"]
    highlighted = {word for rule in rules for word in re.findall(r"\w+", rule["match"])} - {"b"}
    assert highlighted == set(KEYWORD_ALIASES)
    canonical = grammar["repository"]["keywords"]["patterns"]
    assert not any("ts" in re.findall(r"\w+", rule["match"]) for rule in canonical)


def test_the_extension_reads_the_report_version_allie_writes() -> None:
    source = (_EXTENSION / "src" / "check.js").read_text(encoding="utf-8")
    found = re.search(r"const SCHEMA_VERSION = (\d+);", source)
    assert found is not None and int(found[1]) == findings.SCHEMA_VERSION


def test_the_extension_version_follows_allie() -> None:
    manifest = json.loads((_EXTENSION / "package.json").read_text(encoding="utf-8"))
    assert manifest["version"] == allie.__version__
    assert manifest["contributes"]["languages"][0]["extensions"] == [".qs"]
