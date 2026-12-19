# Allie for VS Code

Highlighting and compiler errors for [Allie](https://github.com/WoolyBro/Allie),
the trading-strategy language where look-ahead bias and peeking at the
test set are compile errors.

- **Highlighting** for `.qs` files: keywords, types, builtins, nested
  comments. Slang spellings are highlighted only in a file whose first
  line is `// allie: slang`, and the words of a `split`, `walk_forward`
  or portfolio backtest only inside those statements, exactly as the
  compiler reads them.
- **Errors as you save.** Each time you open or save a file, the
  extension runs `allie check --json` and underlines what it finds:
  syntax, scope and type errors, look-ahead bias and data snooping, with
  the hint in the hover and each note ("the future enters here") as a
  link to the line it names.

Nothing is run: `allie check` only reads the program, so checking can't
place an order, touch a file or take long.

## Setup

The extension needs Allie itself:

```bash
pip install allie-lang
```

If `allie` isn't on your `PATH` (say it's in a virtual environment), set
`allie.command` to how you run it:

```json
"allie.command": ["/path/to/venv/bin/python", "-m", "allie"]
```

**Q# uses `.qs` too.** With Microsoft's Q# extension installed, tell VS
Code which one you mean, in your settings:

```json
"files.associations": { "*.qs": "allie" }
```

## Limits

- Files are checked when opened and saved, not as you type.
- `allie check --audit` (the experiment that reruns a program) isn't
  run; use it from a terminal.
- Columns are counted in characters, as the compiler counts them; on a
  line with characters outside the Basic Multilingual Plane (some
  emoji), an underline can start a column early.

## Development

```bash
npm ci
python build_grammar.py   # after a keyword, type or builtin changes
npm test                  # needs `allie` on PATH, or ALLIE_PYTHON=/path/to/python
npm run package           # writes allie.vsix
```

`syntaxes/allie.tmLanguage.json` is generated from the compiler's
tables by `build_grammar.py`; a test fails if they disagree.
