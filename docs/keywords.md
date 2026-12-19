# Keywords

Generated from `allie/lexer/keywords.py`'s `KEYWORDS` table -- do not hand-edit; run `python scripts/generate_keywords_doc.py` after changing that table. `tests/unit/test_lexer.py` fails if this file drifts from the code.

Slang spellings are **off by default**: `ts` and `fr` are ordinary names. A file whose first line is `// allie: slang` turns them on, and so does `--slang` on the command line. Both spellings of a keyword produce the same token, so nothing after the lexer can tell which was written.

Lookup is case-sensitive: `Ahhh` (while) and `ahhh` are different words.

Quant keywords (`strategy`, `when`, `crosses_above`, `crosses_below`, `backtest`, `on`, `from`, `to`, `with`) and `and`/`or` have no slang spelling.

| Token | Canonical | Slang (opt-in) |
|---|---|---|
| `LET` | `let` | `ts` |
| `FUNC` | `func` | `be` |
| `IF` | `if` | `lowkey` |
| `ELSE` | `else` | `nahhh` |
| `WHILE` | `while` | `Ahhh` |
| `FOR` | `for` | `grindset` |
| `BREAK` | `break` | `bruh` |
| `CONTINUE` | `continue` | `pullup` |
| `RETURN` | `return` | `yeet` |
| `IMPORT` | `import` | `fax` |
| `TRUE` | `true` | `fr` |
| `FALSE` | `false` | `pmo` |
| `AND` | `and` | — |
| `OR` | `or` | — |
| `STRATEGY` | `strategy` | — |
| `WHEN` | `when` | — |
| `CROSSES_ABOVE` | `crosses_above` | — |
| `CROSSES_BELOW` | `crosses_below` | — |
| `BACKTEST` | `backtest` | — |
| `ON` | `on` | — |
| `FROM` | `from` | — |
| `TO` | `to` | — |
| `WITH` | `with` | — |
