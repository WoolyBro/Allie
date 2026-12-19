# Allie

**Allie is a programming language for testing trading strategies, and it
refuses to run a test that cheats.**

A backtest that peeks at tomorrow's price is like a student who has seen
the exam answers: the score looks brilliant and means nothing. Most
backtesting tools print that score anyway. Allie checks the program
before it runs. If any trading decision could depend on information from
the future, the program is rejected, with the exact line where the future
gets in. And `--audit` proves it, by re-running the test with the future
cut off and showing which decisions change.

![allie check --audit catching a strategy that peeks one day ahead](docs/media/cheat_demo.svg)

*A real run of `allie check --audit examples/cheat_demo.qs`, regenerated
by [`scripts/record_demo.py`](scripts/record_demo.py).*

**On real data**, the cost of this bug is easy to see. A tutorial-style
pandas backtest that decides at a day's close and earns that same day's
return reports an average Sharpe ratio of 3.70 across ten large US stocks
from 2013 to 2018. Done honestly, the same rule scores 0.47 — below the
0.85 of simply holding the stocks. The [case study](docs/case-study.md)
has every number, and the Allie version that refuses to compile.

**Try it in a browser, with nothing to install:** the
[playground](playground/README.md) runs the real compiler through
Pyodide. Pick `cheat_demo`, press Run, and watch it refuse.

Three more things it checks for you:

- **Peeking at the test set.** Hold back the last 30% of the data to
  test on, and the only honest thing to do with it is test, once, at the
  end. Allie seals it: looking at it, sweeping over it or testing twice
  doesn't compile.
- **Luck.** Try twenty versions of a strategy and the best one will look
  good even if all twenty are noise. Allie tells you how likely the
  winner's result is to be real, once you count the twenty tries.
- **Itself.** Allie can run every program three independent ways — two
  interpreters and a compiler to machine code — and refuses to report a
  result they disagree on.

## For engineers

Allie is statically typed, compiles through its own IR to LLVM, and
JIT-executes. It has a general-purpose core (functions, `for`/`while`,
`break`/`continue`, recursion) and a quantitative-finance DSL (`Series`
types, a numpy-backed indicator library, first-class
`strategy`/`when`/`backtest`). Neither half special-cases the other: they
compose because they lower to the same IR. Three things it does that a
backtesting *library* structurally cannot:

- **Look-ahead bias is a compile error, and so is peeking at the test
  set.** A taint analysis rejects any decision that could see a later
  bar, and `allie check --audit` confirms it by experiment. A sealed
  `split` makes data snooping — choosing by test results — a compile
  error too. See below.
- **"Is it real, or the best of many tries?" is built in.** A backtest's
  timing is tested against its own positions shifted in time, a sweep's
  winner has its Sharpe deflated for being the winner, and Holm and
  Benjamini-Hochberg correct for having tried many. All are exact tests,
  each checked by simulation to hold its error rate. See below.
- **`--verify` cross-checks three independent backends** and refuses to
  report a result they disagree on.

```allie
let AAPL = load("tests/fixtures/AAPL_sample.csv");

func spread_bps(fast_avg: Float, slow_avg: Float) -> Float {
    return (fast_avg - slow_avg) / slow_avg * 10000.0;
}

// Ordinary control flow driving the quant stdlib.
let slow: Series[Float] = EMA(AAPL.close, 20);
for let w: Int = 4; w <= 16; w = w + 4 {
    let fast: Series[Float] = EMA(AAPL.close, w);
    if w == 12 { continue; }
    print(spread_bps(mean(fast), mean(slow)));
}

// The quant DSL: crossing signals drive a bar-by-bar backtest.
let fast_signal: Series[Float] = SMA(AAPL.close, 5);
let slow_signal: Series[Float] = SMA(AAPL.close, 20);

strategy Crossover {
    when fast_signal crosses_above slow_signal: buy();
    when fast_signal crosses_below slow_signal: sell();
}

backtest Crossover on AAPL from 0 to 100;
```

```
$ allie run examples/blended.qs
4
64.53966914603127
8
47.55619501084162
16
13.521536279216305
========================================
            BACKTEST RESULTS
========================================
Strategy                       Crossover
Symbol                              AAPL
Period          2024-01-02 to 2024-03-25
Bars                                  60
Fills                      next bar open
Slippage                         5.0 bps
Commission                       0.0 bps
----------------------------------------
Initial Equity                 10,000.00
Final Equity                    9,920.38
Total Return                      -0.80%
Buy & Hold                         1.25%
CAGR                              -3.36%
Volatility                        13.15%
Sharpe                             -0.19
Sortino                            -0.27
Max Drawdown                       6.75%
Exposure                          31.67%
----------------------------------------
Trades                                 1
Win Rate                           0.00%
Profit Factor                       0.00
Avg Trade                         -0.80%
Costs Paid                          9.96
Position at End                     flat
========================================
```

## Install

Requires Python 3.11+.

```bash
pip install allie-lang       # the command and the package are both `allie`
allie --version
```

To work on Allie itself, [`uv`](https://docs.astral.sh/uv/) handles the
rest:

```bash
git clone https://github.com/WoolyBro/Allie.git && cd Allie
make install          # uv sync --group dev
make test             # the test suite
make check            # what CI runs: lint, formatting, types, tests with coverage
make format           # fix lint findings and formatting in place
make demo             # the 60-second demo, one beat per Enter
uv run pre-commit install   # the same lint, format and type checks on every commit
```

## Running programs

```bash
allie run examples/blended.qs                    # tree-walking interpreter
allie run examples/blended.qs --backend ir       # IR interpreter
python main.py examples/blended.qs               # LLVM + MCJIT

# Run on all three and refuse to report unless they agree
allie run examples/blended.qs --verify

allie check examples/*.qs                        # every static check, nothing run
allie check --audit examples/cheat_demo.qs       # ...plus look-ahead, by experiment
allie check --json examples/*.qs                 # the same findings, as JSON, for tools
allie repl                                       # interactive: history, Tab completion, :type
echo 'print(6 * 7);' | allie run -               # a program from stdin

# Seeing inside (independent, combinable)
allie run examples/blended.qs --trace --time
python main.py examples/blended.qs --debug-tokens --debug-ast --debug-ir --no-optimize
```

A runtime error points at the expression that failed, the same way on
every backend:

```
AllieValueError: modulo by zero. Line 3, Column 9
  print(w % z);
          ^
```

Exit codes: 0 success, 1 the program has an error, 2 a usage error, 3 the
backends disagreed under `--verify`, 70 an internal compiler error.

**In an editor:** [`editors/vscode`](editors/vscode/README.md) is a VS
Code extension that highlights Allie and underlines what `allie check`
finds each time you save, look-ahead and data-snooping errors included,
with each note ("the future enters here") a link to its line. Download
the `.vsix` from the latest run of the *VS Code extension* workflow,
then *Extensions → … → Install from VSIX*.

There are **three independent execution backends**, and they're
cross-validated against each other on every test program — same source,
same output, or the build fails. `--verify` exposes that as a property
of *your* run: a number three separately-written evaluators agree on is
much harder to get wrong than one a single implementation produced.

## Strategies are expressions

Operators work on whole series, so an indicator is a line and a signal
is any `Series[Bool]` — combined with `and`/`or`/`!`, crossing another
series or a level. `backtest` evaluates to a result whose fields feed
ordinary code:

```allie
let macd: Series[Float] = EMA(c, 12) - EMA(c, 26);
let rsi: Series[Float] = RSI(c, 14);

strategy Trend {
    when macd crosses_above EMA(macd, 9) and rsi < 70.0: buy();
    when rsi crosses_above 80.0 or c < SMA(c, 20) - 2.0 * rolling_std(c, 20): sell();
}

let train = backtest Trend on AAPL from 0 to split;          // bounds are Int expressions
let test = backtest Trend on AAPL from split to len(c);
print(test.sharpe);
print(sharpe(test.returns, 252) == test.sharpe);             // true: one definition
```

A strategy declared inside a loop captures that iteration's indicators,
so a parameter sweep is a `for` loop, and judging it is `holm` and
`deflated_sharpe` ([below](#is-it-real-or-the-best-of-many-tries)).
[`examples/strategies.qs`](examples/strategies.qs) runs all of it.

The engine errs against the strategy, not for it: orders fill at the
**next bar's open** (a signal computed from a close can't trade at that
close), every fill pays **5 bps of slippage unless the source says
otherwise**, and the results table states both. Long, short, `target(0.5)`
sizing, stop-loss/take-profit, and per-trade statistics are in
[`examples/execution.qs`](examples/execution.qs):

```allie
let r = backtest Trend on AAPL from 0 to len(c)
    with commission: 0.001, stop_loss: 0.02, take_profit: 0.05;
print(r.win_rate);
print(mean(r.trade_returns));
```

## Look-ahead bias is a compile error

`shift(s, -1)[i]` is `s[i+1]` — tomorrow's price, available today. Feed
that into a trading signal and the backtest reports Sharpe 3.31 / CAGR
+41.78%. The same rule on today's close scores 1.14 / +13.39%. Every
number from the first is meaningless, and nothing says so.

```allie
let tomorrow: Series[Float] = shift(AAPL.close, -1);
strategy Clairvoyant {
    when tomorrow crosses_above slow: buy();
}
```

```
$ allie check examples/cheat_demo.qs
error: look-ahead bias: this 'when' condition in strategy 'Clairvoyant' may
contain data from a future bar. A trading decision cannot depend on data the
strategy would not have had at that bar. 'tomorrow' is derived from a
backwards time shift (shift(series, k) with a negative k places bar i+k at
bar i). (8:10)
  help: a positive shift looks back: shift(x, 1) is the previous bar's value
note: 'tomorrow' is given data from a future bar here (5:1)
note: the future enters here: shift by -1 gives each bar the value from 1 bar later (5:31)
```

A taint analysis (`allie/semantic/lookahead.py`) follows future data
from where it enters to wherever a trading decision is made. The
sources are a backward shift, a whole-series statistic, a single bar,
the number of bars, a backtest's results, and state an earlier
backtest's actions left behind. Along the way it passes through
variables, branches and loops, and through user functions, each analyzed
where it's called. The decisions checked are `when` conditions,
conditions inside actions, order sizes, backtest options, and whether a
backtest runs at all. It follows control flow, so a value that a branch
on future data chose is caught too. Future data used for post-hoc
analysis stays legal: the bias is deciding on it, not touching it.

The subtler leak is a statistic of the whole series. `when zscore(c) <
-2.0` measures each bar against the mean of *every* bar, later ones
included, and `when c > mean(c)` does the same with an average. Every
builtin is classified as trailing or whole-history (a test fails if a new
one isn't), so both are compile errors that name the trailing fix —
`rolling_zscore(c, 20)`, `SMA(c, 20)`.

**And it's checked by experiment.** `allie check --audit` re-runs the
program once for every bar, with the data cut off after that bar, and
reports any decision that changes. That is the definition of look-ahead,
measured rather than proven:

```
look-ahead audit: FAILED -- 3 decisions changed when later bars were removed
  backtest 1 ('Clairvoyant'), bar 23 -- 'when' clause 2: true with all 60 bars, false with only the first 24
  backtest 1 ('Clairvoyant'), bar 37 -- 'when' clause 1: true with all 60 bars, false with only the first 38
  backtest 1 ('Clairvoyant'), bar 37 -- orders placed: target 1 with all 60 bars, none with only the first 38
```

The test suite holds the analysis to that definition. Across hundreds of
generated programs, every one the analysis accepts must pass the audit.
For each kind of source and decision the analysis rejects, there is a
program in which it changes a trade.

## So is peeking at the test set

Look-ahead is one bar seeing the next. Data snooping is the same
mistake one level up: choosing a strategy by looking at the data it will
be judged on. Evaluate twenty candidates on the test set, keep the best,
and the test set has quietly become a training set.

```allie
split ACME at 0.7 into train, test;      // `test` is sealed
for let w: Int = 40; w <= 120; w = w + 20 {
    slow = w;
    let r = backtest Trend on train;     // sweep on the training part, freely
    if r.sharpe > best { best = r.sharpe; chosen = w; }
}
slow = chosen;
backtest Trend on test;                  // once, unconditionally, at the end
```

Anything else with `test` is a compile error: reading its bars,
evaluating it inside a loop or an `if`, evaluating it twice, or reading
`ACME` again after the split. The look-ahead analysis knows the training
bars all come before the test bars, so the window chosen on `train` is
accepted on `test`, and rejected if traded on `train` itself.

```
$ allie check examples/snooping_demo.qs
error: data snooping: the test set 'test' is evaluated inside a loop. In a parameter
sweep, evaluating each candidate on the test set picks the winner by its test
results, which is what the split is there to prevent (21:5)
  help: sweep on the training part, then evaluate the one you chose, once, after the loop
note: the loop starts here (20:1)
note: 'test' is sealed here (17:1)
```

`walk_forward BOLT folds 4 into train, test { ... }` repeats the choice
over time and stitches every test window into one out-of-sample equity
curve ([examples/walk_forward.qs](examples/walk_forward.qs)), and
`backtest Trend on [ACME, BOLT, CORE] weights equal rebalance monthly`
runs one strategy across a portfolio, with a documented policy for days
an asset has no bar ([examples/portfolio.qs](examples/portfolio.qs)).
The examples use synthetic data from
[`scripts/make_synthetic_data.py`](scripts/make_synthetic_data.py).

## Is it real, or the best of many tries?

Sweep five moving-average windows and the best one will look good even
if all five are noise. A backtesting library reports the winner. Allie
gives you three questions to ask it, each answered by a builtin:

```
$ allie run examples/rigor.qs
...
significant after correcting for five tries (Holm, then BH):
Series[False, False, False, False, False]
Series[False, False, False, False, False]
best Sharpe, and the chance its true Sharpe is above 0 -- alone, then deflated:
1.8433820619514698
0.8144428401673096
0.7267297108981385
```

- **Is the timing luck?** `backtest_pvalue(r)` shifts the strategy's own
  positions to every other point in time and asks how often they earn as
  much. Shifting keeps how long positions are held; shuffling bars one by
  one would not. On series as persistent as a trend signal, a shuffle test
  calls chance significant at 5% in 48% of trials. The shift test does so
  in 3%.
- **Does it survive having tried them all?** `holm` and
  `benjamini_hochberg` take a series of p-values the loop collected with
  `append`.
- **Is the winner's Sharpe real?** `deflated_sharpe` judges it against
  the Sharpe the best of that many zero-skill strategies would reach by
  luck. Picking the best of 20 such strategies fools a plain Sharpe test
  64% of the time and the deflated one 0.1% of the time.

Every test is exact (no sampling, no seed), and
`tests/unit/test_rigor_calibration.py` checks each one's error rate by
simulation. On 60 bars nothing survives, and on 60 bars nothing should.

## A quant standard library that handles real data

One rule for missing values everywhere: a `NaN` bar is skipped by
reductions, local to the windows that hold it, and stepped over by
recurrences — so `mean(SMA(c, 20))` is a number, not `NaN`, and one gap no
longer erases an `SMA`. `load` reads what real exports contain (empty and
`NA` cells, byte-order marks, newest-first files) and rejects, by line,
what it can't interpret. The library covers rolling statistics, RSI/ATR,
returns and risk (volatility, Sortino, VaR, expected shortfall, drawdown,
beta), math on numbers and series alike, and matrices built from series
with least squares — checked against pandas and numpy in the tests.
[`examples/risk.qs`](examples/risk.qs) is a risk report, a regression and
a train/test split in 50 lines.

## Architecture

```
 source (.qs)
     │
     ▼  allie/lexer          tokens; opt-in slang spellings resolved here, nowhere else
  Lexer
     │
     ▼  allie/parser         recursive descent → dataclass AST
  Parser ──────────────────► allie/ast
     │
     ▼  allie/semantic       scope stack; break/continue/return/when placement
  Resolver
     │
     ▼  allie/typechecker    static types, local inference; annotates every expression
  Type checker
     │
     ▼  allie/ir             flat instruction list; `for` desugars to `while` here
  IR lowering
     │
     ▼  allie/optimizer      constant folding, DCE, CSE (toggleable)
  Optimizer
     │
     ├─────────────► allie/runtime/interpreter   (tree-walking, off the AST)
     ├─────────────► allie/ir/interpreter        (IR interpreter)
     └─────────────► allie/codegen               (LLVM IR → MCJIT)
                         │
                         ▼  allie/codegen/runtime_bridge
                     Python/numpy for Series, Matrix, and all stdlib calls
```

## Documentation

| doc | what's in it |
|---|---|
| [`docs/how-it-works.md`](docs/how-it-works.md) | **start here** — a program traced through every stage, the interesting design calls, benchmarks, known limits |
| [`docs/language-reference.md`](docs/language-reference.md) | every type, assignability table, every stdlib function, every keyword |
| [`docs/grammar.md`](docs/grammar.md) | the full EBNF |
| [`docs/architecture.md`](docs/architecture.md) | per-stage design decisions, including what each stage deliberately does *not* do |
| [`docs/design-notes.md`](docs/design-notes.md) | each stage in one page: what it does, a real input and output, its hardest bug or decision |
| [`docs/keywords.md`](docs/keywords.md) | generated from `KEYWORD_ALIASES` — never hand-edited |
| [`benchmarks/README.md`](benchmarks/README.md) | methodology and an honest reading of the numbers |
| [`docs/case-study.md`](docs/case-study.md) | the look-ahead bug on ten real stocks, with every number |
| [`docs/LEARNING.md`](docs/LEARNING.md) | each phase of 0.2: what changed, why, the alternative rejected, likely questions |
| [`docs/releasing.md`](docs/releasing.md) | publishing to PyPI: the one-time setup and each release's steps |

## Benchmarks

```bash
make bench          # regenerates benchmarks/results.{md,csv,json}
make bench-quick    # 3-trial smoke run, writes nothing
```

Every implementation is checked to compute the same answer before it's
timed, every ratio carries a 95% confidence interval, and the headline
is computed from the measurements. What the committed run
([`benchmarks/results.md`](benchmarks/results.md), Apple M5) shows:

- **Native code is fast; compiling it isn't free.** A JIT-compiled loop
  iteration takes ~0.4 ns against CPython's ~30 ns. But LLVM spends
  1–4 ms generating code, so on short programs the JIT's *total* time
  is several times CPython's, and `-O2` only pays for itself after
  about a million loop iterations.
- **On quant workloads Allie is 2–5× slower than pandas**, mostly in
  loading the CSV (pandas' parser is C): both sides do the same numpy
  work after that. The case there is the LOC columns and what Allie
  checks, not speed.

[`benchmarks/README.md`](benchmarks/README.md) has the methodology, and
what earlier versions of the harness got wrong.

## Development

```bash
make check            # lint + typecheck + tests with coverage floor
make lint             # ruff
make typecheck        # mypy
make cov              # pytest with the 85% floor enforced
make regen-fixtures   # regenerate integration expected-output files
make regen-golden     # regenerate IR/LLVM golden snapshots
```

CI runs lint, type check, and the full suite with the coverage floor on
Python 3.11 and 3.12.

## License

MIT — see [`LICENSE`](LICENSE).
