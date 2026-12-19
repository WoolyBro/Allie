# Changelog

All notable changes to Allie are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions
follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html). While
the version is below 1.0, a minor release may change the language in
ways that break existing programs; each one is listed under **Changed**.

## [0.2.0] - 2026-12-20

A research release: portfolios, a sealed test set and walk-forward, with
data snooping a compile error like look-ahead; editor support; and a
package on PyPI.

### Changed

- **Published as `allie-lang`.** `pip install allie-lang`; the package
  you import and the `allie` command are unchanged. The version is
  written once, in `allie/__init__.py`.
- **Slang keywords are opt-in.** `ts`, `lowkey`, `Ahhh` and the other
  slang spellings are no longer keywords by default, so they can be used
  as ordinary names (`let fr = 1;`). A file whose first line is
  `// allie: slang`, or a run with `--slang`, turns them back on.
  Programs that use slang need one of the two.
- **`load()` uses adjusted prices when the file has them.** If a CSV
  has an adjusted-close column (`Adj Close` and similar spellings), each
  bar's open, high, low and close are scaled by adjusted close / close,
  so splits and dividends don't show up as crashes. Files without one
  load as before.

### Added

- **Portfolio backtests**: `backtest S on [A, B, C] weights equal
  rebalance monthly;` runs one strategy on several assets in one
  account, with set weights or equal ones, rebalancing never, daily,
  weekly or monthly, and a documented policy for days an asset has no
  bar (the calendar is the union of the dates). The result adds a
  per-asset table. Tested against pandas and, for one asset, against the
  single-asset engine fill for fill.
- **Strategies with a price parameter**: `strategy S(p: PriceSeries)`
  computes its conditions at each backtest, for the series it runs on.
- **`split X at 0.7 into train, test;`**: a sealed out-of-sample split.
  Reading the test set, evaluating it in a loop, an `if`, a function or
  an action, evaluating it twice, or using `X` again is a compile error
  (`error: data snooping: ...`), with notes in the style of the
  look-ahead errors. A window chosen on `train` is accepted on `test`
  and still rejected on `train`: the look-ahead analysis now tracks what
  each value was computed from.
- **`walk_forward X folds 4 into train, test { ... }`**: anchored
  walk-forward evaluation, with each fold's test result and one stitched
  out-of-sample equity curve.
- `examples/portfolio.qs`, `split.qs`, `walk_forward.qs` and
  `snooping_demo.qs`, on synthetic data from
  `scripts/make_synthetic_data.py`; all in the playground too.
- `backtest S on X;` with no `from ... to ...` runs on every bar.
- `allie check --json`: every static check's findings as one JSON
  document (kind, position, hint, notes), for editors and CI. It reports
  the same errors at the same places as `allie check`, tested on every
  example.
- `editors/vscode`: a VS Code extension. Highlighting generated from the
  compiler's own tables (slang only after the pragma, contextual words
  only in their statements), and `allie check --json` on open and save,
  with notes as links. Tested against the real CLI and VS Code's own
  tokenizer; CI packages the `.vsix`.
- The REPL keeps its history between sessions (`~/.allie_history`, or
  `ALLIE_HISTORY`) and completes keywords, builtins and the session's
  names with Tab.
- `--slang` on `allie run`, `allie check`, `allie repl` and `main.py`.
- A hint when a slang word is used as a keyword with slang off, naming
  both fixes.
- The README's terminal recording, `docs/media/cheat_demo.{cast,svg}`,
  generated from a real run by `scripts/record_demo.py` (`make
  recording`) and checked against a fresh run by the test suite.
- `docs/LEARNING.md`: what each change does, why, and the questions an
  interviewer would ask about it.
- `scripts/fetch_data.py`: gets daily prices for ten large US stocks
  (from files you download, or a public 2013-2018 dataset), keeps them
  in a git-ignored `data/`, and validates every file: dates, order,
  prices, gaps, missing values, suspected unadjusted splits.
- `docs/case-study.md` (`make case-study`): on real data, two
  tutorial-style pandas look-ahead bugs beside the honest backtest, the
  same strategy rejected by Allie's compiler, and a 160-backtest sweep
  judged with the deflated Sharpe ratio and Holm and Benjamini-Hochberg.
- `playground/`: Allie in the browser, with nothing to install. The tree
  and IR interpreters run on Pyodide; the editor highlights Allie,
  underlines diagnostics where the CLI points, charts every backtest's
  equity, and puts the whole program in a shareable link. Playwright
  smoke tests run in CI; publishing to GitHub Pages is a manual workflow.

### Changed (look-ahead audit)

- `allie check --audit` cuts every loaded file at the same *date* when
  they all have dates, rather than at the same bar count, so files with
  different calendars stay aligned. Single-file programs are unaffected.

### Fixed

- The README's clone instructions named an old directory (`cd Lang`).
- Ctrl-D in the REPL was ignored in a terminal, though `:help` said it
  leaves: it read the same as pressing Enter on an empty line.
- A strategy with two parameters gave a second, bogus "unmatched '}'"
  error after the real one.

## [0.1.0] - 2026-10-22

The first version with a reviewed, tested core:

- Lexer, parser, resolver and a sound static type checker that report
  every error with a caret and a hint.
- An IR with a control-flow graph, a verifier and an optimizer, run by
  an IR interpreter and compiled by an LLVM/MCJIT backend; with the
  tree-walking interpreter, three backends that `--verify` cross-checks.
- A backtesting DSL (`strategy`, `when`, `backtest`) with next-open
  fills, costs, shorts, position sizing and stops.
- Look-ahead bias as a compile error, with a dynamic audit
  (`allie check --audit`) that tests the analysis by experiment.
- Statistical rigor tools: exact shift-based permutation tests, the
  probabilistic and deflated Sharpe ratios, Holm and Benjamini-Hochberg.
- A quant standard library with one missing-value rule, and a benchmark
  harness with confidence intervals.

[0.2.0]: https://github.com/WoolyBro/Allie/compare/fcb550f...v0.2.0
[0.1.0]: https://github.com/WoolyBro/Allie/tree/fcb550f
