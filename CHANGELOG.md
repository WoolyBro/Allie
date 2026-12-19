# Changelog

All notable changes to Allie are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions
follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html). While
the version is below 1.0, a minor release may change the language in
ways that break existing programs; each one is listed under **Changed**.

## [0.2.0] - Unreleased

### Changed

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

### Fixed

- The README's clone instructions named an old directory (`cd Lang`).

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

[0.2.0]: https://github.com/WoolyBro/Allie/compare/fcb550f...HEAD
[0.1.0]: https://github.com/WoolyBro/Allie/tree/fcb550f
