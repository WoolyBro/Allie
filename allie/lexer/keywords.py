"""Single source of truth for keyword resolution.

One table, one row per keyword: its token, its canonical spelling, and
an optional slang spelling. Both spellings of a keyword map to the
identical TokenType, so the parser and everything downstream can't tell
which one was written.

Slang is opt-in. By default the lexer looks words up in the canonical
spellings only, and `ts` or `fr` is an ordinary name. A file whose first
line is `// allie: slang` -- or a run with `--slang` -- uses both
spellings. Either way it is one dict lookup per word
(allie.lexer.lexer.Lexer); only which dict changes.

Quant keywords (strategy/when/crosses_above/crosses_below/backtest/on/
from/to/with) and `and`/`or` have no slang spelling.

docs/keywords.md is generated from this table (see
scripts/generate_keywords_doc.py) -- tests/unit/test_lexer.py fails if
the two drift apart.
"""

from __future__ import annotations

from allie.lexer.tokens import TokenType

# (token, canonical spelling, slang spelling or None)
KEYWORDS: tuple[tuple[TokenType, str, str | None], ...] = (
    (TokenType.LET, "let", "ts"),
    (TokenType.FUNC, "func", "be"),
    (TokenType.IF, "if", "lowkey"),
    (TokenType.ELSE, "else", "nahhh"),
    (TokenType.WHILE, "while", "Ahhh"),
    (TokenType.FOR, "for", "grindset"),
    (TokenType.BREAK, "break", "bruh"),
    (TokenType.CONTINUE, "continue", "pullup"),
    (TokenType.RETURN, "return", "yeet"),
    (TokenType.IMPORT, "import", "fax"),
    (TokenType.TRUE, "true", "fr"),
    (TokenType.FALSE, "false", "pmo"),
    (TokenType.AND, "and", None),
    (TokenType.OR, "or", None),
    (TokenType.STRATEGY, "strategy", None),
    (TokenType.WHEN, "when", None),
    (TokenType.CROSSES_ABOVE, "crosses_above", None),
    (TokenType.CROSSES_BELOW, "crosses_below", None),
    (TokenType.BACKTEST, "backtest", None),
    (TokenType.ON, "on", None),
    (TokenType.FROM, "from", None),
    (TokenType.TO, "to", None),
    (TokenType.WITH, "with", None),
)

CANONICAL_KEYWORDS: dict[str, TokenType] = {spelling: token for token, spelling, _ in KEYWORDS}
SLANG_KEYWORDS: dict[str, TokenType] = {slang: token for token, _, slang in KEYWORDS if slang}
# Every spelling: what the lexer uses with slang on.
KEYWORD_ALIASES: dict[str, TokenType] = {**CANONICAL_KEYWORDS, **SLANG_KEYWORDS}
CANONICAL_FOR_SLANG: dict[str, str] = {
    slang: canonical for _, canonical, slang in KEYWORDS if slang
}

SLANG_PRAGMA = "// allie: slang"


def wants_slang(source: str) -> bool:
    """Whether a file turns slang on: its first line is the pragma, give
    or take spacing."""
    first_line = source.lstrip("\ufeff").split("\n", 1)[0]
    return " ".join(first_line.split()) == SLANG_PRAGMA


def slang_hint(word: str) -> str | None:
    """What to say when a slang word turns up with slang off."""
    canonical = CANONICAL_FOR_SLANG.get(word)
    if canonical is None:
        return None
    return (
        f"'{word}' is slang for '{canonical}', and slang is off: write '{canonical}', "
        f"or make `{SLANG_PRAGMA}` the first line of the file"
    )


def render_keywords_table() -> str:
    """Just the table. Shared by docs/keywords.md and the generated
    block in docs/language-reference.md, so the two documents can never
    disagree about which spellings exist."""
    lines = ["| Token | Canonical | Slang (opt-in) |", "|---|---|---|"]
    for token_type, canonical, slang in KEYWORDS:
        slang_cell = f"`{slang}`" if slang else "—"
        lines.append(f"| `{token_type.name}` | `{canonical}` | {slang_cell} |")
    return "\n".join(lines) + "\n"


def render_keywords_markdown() -> str:
    """Render docs/keywords.md's content from KEYWORD_ALIASES -- the
    single source of truth. See scripts/generate_keywords_doc.py."""
    lines = [
        "# Keywords",
        "",
        "Generated from `allie/lexer/keywords.py`'s `KEYWORDS` table -- do not "
        "hand-edit; run `python scripts/generate_keywords_doc.py` after changing "
        "that table. `tests/unit/test_lexer.py` fails if this file drifts from the "
        "code.",
        "",
        "Slang spellings are **off by default**: `ts` and `fr` are ordinary names. "
        "A file whose first line is `// allie: slang` turns them on, and so does "
        "`--slang` on the command line. Both spellings of a keyword produce the same "
        "token, so nothing after the lexer can tell which was written.",
        "",
        "Lookup is case-sensitive: `Ahhh` (while) and `ahhh` are different words.",
        "",
        "Quant keywords (`strategy`, `when`, `crosses_above`, `crosses_below`, "
        "`backtest`, `on`, `from`, `to`, `with`) and `and`/`or` have no slang spelling.",
        "",
    ]
    return "\n".join(lines) + "\n" + render_keywords_table()
