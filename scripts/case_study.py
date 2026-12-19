"""Write docs/case-study.md from a real run: the bug, the catch, the luck.

    make case-study                  # python scripts/case_study.py

Reads data/<SYMBOL>.csv (get them with scripts/fetch_data.py) and runs:

1. **The bug.** Two tutorial-style pandas backtests that see the future
   -- trading on the same bar's close, and a centred moving average --
   beside the honest version, on every symbol.
2. **The catch.** The centred-window strategy written in Allie
   (case_study/cheat.qs), which must fail to compile, and the corrected
   strategy (case_study/trend.qs) with the engine's real fills and costs.
3. **The luck.** A sweep of 16 window pairs over every symbol
   (case_study/sweep.qs), judged with the deflated Sharpe ratio and the
   Holm and Benjamini-Hochberg corrections.

Every number in the report comes from this run; the sentences that
interpret them are chosen by the numbers, not written in advance. The
Allie programs run through the real command line, unchanged except that
their `load("data/...")` paths point at --data.
"""

from __future__ import annotations

import argparse
import datetime as dt
import math
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from fetch_data import SYMBOLS, validate  # noqa: E402

from allie.stdlib.io import load  # noqa: E402

PROGRAMS = ROOT / "case_study"
DAYS_PER_YEAR = 252


# ---- 1. the bug: pandas backtests, honest and not ----


def sharpe(daily: pd.Series) -> float:
    """Annualized, risk-free rate 0: Allie's convention (sample std)."""
    daily = daily.dropna()
    return float(daily.mean() / daily.std(ddof=1) * math.sqrt(DAYS_PER_YEAR))


def tutorial_backtests(close: pd.Series) -> dict[str, float]:
    """Long while the close is above its 20-bar average, four ways."""
    ret = close.pct_change()
    trailing = close > close.rolling(20).mean()
    centred = close > close.rolling(21, center=True).mean()
    return {
        # Decides at today's close, then earns today's return: it knew.
        "same_bar": sharpe(trailing.astype(float) * ret),
        # Holds what it decided yesterday, but "yesterday's" average
        # already contained the next ten bars.
        "centred": sharpe(centred.astype(float).shift(1) * ret),
        "honest": sharpe(trailing.astype(float).shift(1) * ret),
        "buy_hold": sharpe(ret),
    }


# ---- 2 and 3: the Allie programs, through the command line ----


def run_allie(command: str, program: str, data: Path) -> subprocess.CompletedProcess[str]:
    """Runs case_study/<program> with its data paths pointed at `data`."""
    source = (PROGRAMS / program).read_text(encoding="utf-8")
    source = source.replace('load("data/', f'load("{data.resolve().as_posix()}/')
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / program
        path.write_text(source, encoding="utf-8")
        return subprocess.run(
            [sys.executable, "-m", "allie", command, str(path)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )


def first_error(stderr: str) -> str:
    """The first diagnostic and its source lines, up to the next one."""
    block: list[str] = []
    for line in stderr.splitlines():
        if block and re.match(r"(error|note):", line):
            break
        block.append(line)
    return "\n".join(block)


def parse_trend(stdout: str) -> dict[str, tuple[float, float, float]]:
    lines = stdout.split()
    return {
        lines[i]: (float(lines[i + 1]), float(lines[i + 2]), float(lines[i + 3]))
        for i in range(0, len(lines), 4)
    }


@dataclass
class Sweep:
    trials: int
    best: str
    fast: int
    slow: int
    best_sharpe: float
    alone: float
    deflated: float
    raw: int
    holm: int
    bh: int


def parse_sweep(stdout: str) -> Sweep:
    values = [
        line for line in stdout.splitlines() if not re.search("[a-z]{3}", line) or line in SYMBOLS
    ]
    trials, best, fast, slow, best_sharpe, alone, deflated, raw, holm, bh = values
    return Sweep(
        int(trials), best, int(fast), int(slow), float(best_sharpe),
        float(alone), float(deflated), int(raw), int(holm), int(bh),
    )  # fmt: skip


# ---- loading speed ----


def load_times(data: Path) -> tuple[float, float]:
    """Median seconds to read all the files: Allie's load(), pandas."""

    def median(read: object) -> float:
        runs = []
        for _ in range(15):
            start = time.perf_counter()
            for symbol in SYMBOLS:
                read(str(data / f"{symbol}.csv"))  # type: ignore[operator]
            runs.append(time.perf_counter() - start)
        return float(np.median(runs))

    return median(load), median(pd.read_csv)


# ---- the report ----


def _has_adjusted_close(path: Path) -> bool:
    return "adj_close" in path.read_text(encoding="utf-8").split("\n", 1)[0]


def _f(x: float, digits: int = 2) -> str:
    return f"{x:.{digits}f}".replace("-", "−")


def _effect(bug: float, honest: float) -> str:
    """How a bug's Sharpe compares with the honest one, in words."""
    if bug > honest + 0.25:
        return "far better than it is"
    if bug < honest - 0.25:
        return "far worse than it is"
    return "about as it is"


def _probability(p: float) -> str:
    """As a percentage, without rounding a near-certainty up to 100%."""
    return "more than 99.9%" if p > 0.999 else f"{p:.1%}"


def _pct(x: float) -> str:
    return f"{x * 100:+.1f}%".replace("-", "−")


def report(data: Path) -> str:
    checks = [validate(data / f"{s}.csv") for s in SYMBOLS]
    closes = {s: pd.Series(load(str(data / f"{s}.csv")).close.data) for s in SYMBOLS}
    bugs = {s: tutorial_backtests(c) for s, c in closes.items()}
    mean = {k: float(np.mean([b[k] for b in bugs.values()])) for k in next(iter(bugs.values()))}
    cheat = run_allie("check", "cheat.qs", data)
    trend_run = run_allie("run", "trend.qs", data)
    sweep_run = run_allie("run", "sweep.qs", data)
    if trend_run.returncode or sweep_run.returncode:
        raise SystemExit(trend_run.stderr + sweep_run.stderr)
    trend = parse_trend(trend_run.stdout)
    sweep = parse_sweep(sweep_run.stdout)
    allie_mean = float(np.mean([t[0] for t in trend.values()]))
    allie_time, pandas_time = load_times(data)
    source = (data / "SOURCE.md").read_text(encoding="utf-8").split("\n\n", 1)[-1].strip()
    period = f"{min(c.first for c in checks)} to {max(c.last for c in checks)}"
    bars = sum(c.bars for c in checks)
    problems = [
        f"{c.symbol}: {'; '.join(c.errors + c.notes)}" for c in checks if c.errors or c.notes
    ]

    lines = [
        "# Case study: three ways a backtest lies, on real data",
        "",
        f"*Generated by `make case-study` on {dt.date.today()}. Every number below comes from "
        "that run; to reproduce it, see the end.*",
        "",
        "## The data",
        "",
        f"{len(SYMBOLS)} large US stocks ({', '.join(SYMBOLS)}), daily bars from {period}, "
        f"{bars:,} bars in all. Source: {source}",
        "",
        "Validation (`scripts/fetch_data.py check`): "
        + ("no problems found." if not problems else "; ".join(problems) + "."),
        "",
        *(
            []
            if all(_has_adjusted_close(data / f"{s}.csv") for s in SYMBOLS)
            else [
                "The files have no adjusted-close column, so every return here leaves "
                "dividends out (prices are adjusted for splits). That lowers buy-and-hold most "
                "for the high-dividend stocks.",
                "",
            ]
        ),
        "These are among today's largest companies, picked with hindsight. That is "
        "survivorship bias: companies that shrank or failed aren't on the list, so holding "
        "these looks better than holding a portfolio chosen in 2013 would have. It is why "
        "every strategy here is compared with buy-and-hold on the same stocks rather than "
        "with zero.",
        "",
        "## 1. The bug",
        "",
        "The strategy: hold the stock while its close is above its 20-day average. Two "
        "common ways to get the backtest wrong in pandas:",
        "",
        "```python",
        "ret = close.pct_change()",
        "held = close > close.rolling(20).mean()",
        "",
        "same_bar = held * ret  # decides at today's close, earns today's return",
        "centred = (close > close.rolling(21, center=True).mean()).shift(1) * ret",
        "honest = held.shift(1) * ret  # decides today, earns tomorrow's return",
        "```",
        "",
        "Annualized Sharpe ratios, no costs:",
        "",
        "| Symbol | Same-bar bug | Centred-window bug | Honest | Buy and hold |",
        "|---|---|---|---|---|",
    ]
    for symbol, b in bugs.items():
        lines.append(
            f"| {symbol} | {_f(b['same_bar'])} | {_f(b['centred'])} | {_f(b['honest'])} "
            f"| {_f(b['buy_hold'])} |"
        )
    lines += [
        f"| **Mean** | **{_f(mean['same_bar'])}** | **{_f(mean['centred'])}** "
        f"| **{_f(mean['honest'])}** | **{_f(mean['buy_hold'])}** |",
        "",
        f"Averaged over the {len(SYMBOLS)} stocks, the honest version of the rule scores "
        f"{_f(mean['honest'])}. The same-bar bug reports {_f(mean['same_bar'])}, which makes "
        f"the strategy look {_effect(mean['same_bar'], mean['honest'])}; the centred window "
        f"reports {_f(mean['centred'])}, which makes it look "
        f"{_effect(mean['centred'], mean['honest'])}. Neither raises an error, and neither "
        "number means anything: each strategy knows the future, whichever way that bends "
        "the result.",
        "",
        f"The honest rule's {_f(mean['honest'])} is "
        + (
            f"below simply holding the same stocks ({_f(mean['buy_hold'])})."
            if mean["honest"] < mean["buy_hold"]
            else f"above simply holding the same stocks ({_f(mean['buy_hold'])})."
        ),
        "",
    ]
    if mean["centred"] < mean["honest"]:
        lines += [
            "Why can a look-ahead bug make a strategy look *worse*? A centred average includes "
            "the next ten closes, so a close above it usually means the price is about to "
            'fall back towards it. "Long while above the average" then holds the stock '
            "just before it drops -- reliably, because it can see the drop coming.",
            "",
        ]
    lines += [
        "## 2. The catch",
        "",
        "The centred-window strategy in Allie ([`case_study/cheat.qs`](../case_study/cheat.qs)). "
        "A centred 21-day average is the trailing one shifted back ten days:",
        "",
        "```allie",
        "let centred: Series[Float] = shift(SMA(c, 21), -10);",
        "strategy CentredTrend {",
        "    when c crosses_above centred: buy();",
        "    when c crosses_below centred: sell();",
        "}",
        "```",
        "",
        f"`allie check` (exit {cheat.returncode}):",
        "",
        "```",
        first_error(cheat.stderr),
        "```",
        "",
        "The same-bar bug can't be written at all: Allie's backtest fills an order at the next "
        "bar's open, so a decision made at a close can never earn that bar's return.",
        "",
        "The corrected strategy ([`case_study/trend.qs`](../case_study/trend.qs)), with the "
        "engine's defaults: next-open fills and 5 bps of slippage per trade.",
        "",
        "| Symbol | Sharpe | CAGR | Buy and hold, total |",
        "|---|---|---|---|",
    ]
    for symbol, (s, cagr, hold) in trend.items():
        lines.append(f"| {symbol} | {_f(s)} | {_pct(cagr)} | {_pct(hold)} |")
    lines += [
        f"| **Mean** | **{_f(allie_mean)}** | | |",
        "",
        f"The mean Sharpe is {_f(allie_mean)}, against {_f(mean['honest'])} for the honest "
        "pandas version"
        + (
            ": on these stocks, next-open fills and costs made little difference."
            if abs(allie_mean - mean["honest"]) < 0.05
            else ": the gap is the price of trading at the next open and paying for it."
            if allie_mean < mean["honest"]
            else ". Trading at the next open, costs included, happens to do better here."
        ),
        "",
        "## 3. The luck",
        "",
        "[`case_study/sweep.qs`](../case_study/sweep.qs) tries 16 pairs of moving-average "
        "windows (fast 5, 10, 20 or 40 days; slow 50, 100, 150 or 200) on every stock: "
        f"{sweep.trials} backtests. The best:",
        "",
        f"- **{sweep.best}, {sweep.fast}/{sweep.slow}-day crossover: Sharpe "
        f"{_f(sweep.best_sharpe)}.**",
        f"- Judged as if it were the only strategy tried, the chance its true Sharpe is above "
        f"zero is {_probability(sweep.alone)} (`probabilistic_sharpe`).",
        f"- Judged as the best of {sweep.trials}, it is {_probability(sweep.deflated)} "
        "(`deflated_sharpe`), "
        + (
            "still above the 95% a 5% test would need."
            if sweep.deflated >= 0.95
            else "short of the 95% a 5% test would need."
        ),
        f"- {sweep.raw} of the {sweep.trials} strategies "
        + (
            "has timing that beats its own"
            if sweep.raw == 1
            else "have timing that beats their own"
        )
        + " shifted positions at the 5% level (`backtest_pvalue`). After correcting for "
        f"{sweep.trials} tests, {sweep.holm} survive Holm and {sweep.bh} survive "
        "Benjamini-Hochberg.",
        "",
        "## Loading the files",
        "",
        f"Reading all {len(SYMBOLS)} files, median of 15 runs: Allie's `load()` "
        f"{allie_time * 1000:.1f} ms, pandas' `read_csv` {pandas_time * 1000:.1f} ms "
        f"({allie_time / pandas_time:.1f}x). `load()` also validates dates, order and every "
        "cell, and applies split adjustment when the file has an adjusted close.",
        "",
        "## Reproduce it",
        "",
        "```bash",
        "python scripts/fetch_data.py nugent      # or: import DIR, with your own CSVs",
        "make case-study",
        "```",
        "",
        "## What this does not show",
        "",
        "- One period and ten stocks. A different decade, or stocks that didn't survive, could "
        "tell a different story.",
        "- The pandas versions ignore costs and fill at the close; only the Allie runs model "
        "next-open fills and slippage.",
        "- A moving-average rule is a simple strategy, chosen to make the mechanics clear, not "
        "to find an edge.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "case-study.md")
    args = parser.parse_args(argv)
    absent = [s for s in SYMBOLS if not (args.data / f"{s}.csv").exists()]
    if absent:
        print(
            f"no data for {', '.join(absent)} in {args.data}. Get it first:\n"
            "  python scripts/fetch_data.py nugent     (or: import DIR)",
            file=sys.stderr,
        )
        return 2
    args.out.write_text(report(args.data), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
