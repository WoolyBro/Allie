"""Writes syntaxes/allie.tmLanguage.json, the TextMate grammar VS Code
highlights Allie with, from the compiler's own tables: the keyword
table, the type names the checker accepts and the registered builtins.
A new keyword or builtin is highlighted by rerunning this, and
tests/unit/test_vscode_grammar.py fails if the committed grammar and
this script disagree.

    python editors/vscode/build_grammar.py           # write it
    python editors/vscode/build_grammar.py --check   # exit 1 if stale

What it highlights, and how it follows the lexer and parser:

- Keywords, by role. Slang spellings (`ts`, `lowkey`, ...) only in a
  file whose first line is `// allie: slang`, as the lexer decides.
- The contextual words of a split or walk-forward (`at`, `folds`,
  `into`) and of a portfolio backtest (`weights`, `equal`, `rebalance`,
  `never`, `daily`, `weekly`, `monthly`) only inside those statements;
  elsewhere they're ordinary names, as in the parser.
- Nested block comments, strings with escapes (ending at the line's
  end, as the lexer requires), numbers with `_` separators.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TARGET = HERE / "syntaxes" / "allie.tmLanguage.json"

sys.path.insert(0, str(ROOT))
import allie.stdlib as stdlib  # noqa: E402
from allie.lexer.keywords import KEYWORDS, SLANG_PRAGMA  # noqa: E402
from allie.lexer.tokens import TokenType  # noqa: E402
from allie.typechecker.checker import _TYPE_NAMES  # noqa: E402

# The scope each keyword is drawn with. Every keyword must be here: a
# new one stops the build until someone decides how it should look.
_SCOPES: dict[TokenType, str] = {
    TokenType.LET: "storage.type",
    TokenType.FUNC: "storage.type",
    TokenType.STRATEGY: "storage.type",
    TokenType.IMPORT: "keyword.control.import",
    TokenType.IF: "keyword.control",
    TokenType.ELSE: "keyword.control",
    TokenType.WHILE: "keyword.control",
    TokenType.FOR: "keyword.control",
    TokenType.BREAK: "keyword.control",
    TokenType.CONTINUE: "keyword.control",
    TokenType.RETURN: "keyword.control",
    TokenType.WHEN: "keyword.control",
    TokenType.TRUE: "constant.language",
    TokenType.FALSE: "constant.language",
    TokenType.AND: "keyword.operator.word",
    TokenType.OR: "keyword.operator.word",
    TokenType.CROSSES_ABOVE: "keyword.operator.word",
    TokenType.CROSSES_BELOW: "keyword.operator.word",
    TokenType.BACKTEST: "keyword.other",
    TokenType.ON: "keyword.other",
    TokenType.FROM: "keyword.other",
    TokenType.TO: "keyword.other",
    TokenType.WITH: "keyword.other",
}

SPLIT_WORDS = ("at", "folds", "into")
PORTFOLIO_WORDS = ("weights", "equal", "rebalance", "never", "daily", "weekly", "monthly")


def _words(words: list[str] | tuple[str, ...]) -> str:
    return r"\b(?:" + "|".join(sorted(words)) + r")\b"


def _keywords(spelling: int) -> list[dict[str, str]]:
    """One rule per scope, for the canonical (1) or slang (2) spellings."""
    by_scope: dict[str, list[str]] = {}
    for row in KEYWORDS:
        token, word = row[0], row[spelling]
        if token not in _SCOPES:
            raise SystemExit(f"build_grammar.py: no scope for the keyword {row[1]!r}; add one")
        if isinstance(word, str):
            by_scope.setdefault(_SCOPES[token], []).append(word)
    return [
        {"name": f"{scope}.allie", "match": _words(words)}
        for scope, words in sorted(by_scope.items())
    ]


def _code(suffix: str, slang: bool) -> dict[str, Any]:
    """The rules for a program, with or without slang. Two copies,
    because the statements that switch contextual words on must stay in
    the same mode as the file they're in."""
    keywords = _keywords(1) + (_keywords(2) if slang else [])
    code = f"#code{suffix}"
    return {
        f"code{suffix}": {
            "patterns": [
                {"include": "#comments"},
                {"include": "#strings"},
                {"include": "#numbers"},
                {"include": f"#split{suffix}"},
                {"include": f"#backtest{suffix}"},
                {"include": f"#keywords{suffix}"},
                {"include": "#types"},
                {"include": "#builtins"},
                {"include": "#operators"},
            ]
        },
        f"keywords{suffix}": {"patterns": keywords},
        # `split AAPL at ...` / `walk_forward AAPL folds ...`: a statement
        # only when a name follows, as the parser decides.
        f"split{suffix}": {
            "begin": r"\b(split|walk_forward)\b(?=\s+[A-Za-z_])",
            "beginCaptures": {"1": {"name": "keyword.other.allie"}},
            "end": r"(?=;|\{)",
            "patterns": [
                {"name": "keyword.other.allie", "match": _words(SPLIT_WORDS)},
                {"include": code},
            ],
        },
        f"backtest{suffix}": {
            "begin": r"\bbacktest\b",
            "beginCaptures": {"0": {"name": "keyword.other.allie"}},
            "end": r"(?=;)",
            "patterns": [
                {"name": "keyword.other.allie", "match": _words(PORTFOLIO_WORDS)},
                {"include": code},
            ],
        },
    }


def grammar() -> dict[str, Any]:
    builtins = sorted(name for name in stdlib.builtin_function_types() if not name.startswith("_"))
    words = SLANG_PRAGMA.split()  # the lexer compares the first line's words, so match those
    pragma = r"\A[ \t]*" + r"[ \t]+".join(word.replace("/", r"\/") for word in words) + r"[ \t\r]*$"
    return {
        "$schema": "https://raw.githubusercontent.com/martinring/tmlanguage/master/tmlanguage.json",
        "name": "Allie",
        "scopeName": "source.allie",
        "comment": "Generated by editors/vscode/build_grammar.py; edit that, not this.",
        "fileTypes": ["qs"],
        "patterns": [{"include": "#slang-file"}, {"include": "#code"}],
        "repository": {
            # A slang file: from the pragma on the first line to the end.
            "slang-file": {
                "begin": f"(?={pragma})",
                "end": "(?!)",
                "patterns": [{"include": "#code-slang"}],
            },
            **_code("", slang=False),
            **_code("-slang", slang=True),
            "comments": {
                "patterns": [
                    {"name": "comment.line.double-slash.allie", "match": "//.*$"},
                    {"include": "#block-comment"},
                ]
            },
            "block-comment": {
                "name": "comment.block.allie",
                "begin": r"/\*",
                "end": r"\*/",
                "patterns": [{"include": "#block-comment"}],  # they nest
            },
            "strings": {
                "name": "string.quoted.double.allie",
                "begin": '"',
                "end": '"|$',
                "patterns": [{"name": "constant.character.escape.allie", "match": r"\\."}],
            },
            "numbers": {
                "name": "constant.numeric.allie",
                "match": r"\b\d(?:_?\d)*(?:\.\d(?:_?\d)*)?(?:[eE][+-]?\d+)?\b",
            },
            "types": {"name": "support.type.allie", "match": _words(_TYPE_NAMES)},
            "builtins": {"name": "support.function.builtin.allie", "match": _words(builtins)},
            "operators": {
                "name": "keyword.operator.allie",
                "match": r"==|!=|<=|>=|[-+*/%<>=!]",
            },
        },
    }


def render() -> str:
    return json.dumps(grammar(), indent=2) + "\n"


def main(argv: list[str]) -> int:
    text = render()
    if "--check" in argv:
        current = TARGET.read_text(encoding="utf-8") if TARGET.exists() else ""
        if current != text:
            print(f"{TARGET.relative_to(ROOT)} is stale: run {Path(__file__).name}")
            return 1
        return 0
    TARGET.parent.mkdir(exist_ok=True)
    TARGET.write_text(text, encoding="utf-8")
    print(f"wrote {TARGET.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
