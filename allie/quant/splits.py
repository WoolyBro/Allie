"""Out-of-sample testing: a sealed train/test split, and walk-forward
evaluation built on it.

    split AAPL at 0.7 into train, test;

`train` is an ordinary PriceSeries: the first 70% of AAPL's bars, to
explore, sweep and fit on freely. `test` is a `TestSet`: the rest,
*sealed*. A program may do exactly one thing with it -- backtest a
strategy on it, once, unconditionally, after everything is chosen --
and anything else is a compile error: reading its bars, using it in a
loop (a sweep would pick its winner by test results), or evaluating on
it twice. AAPL itself is used up by the split, so its test bars can't be
read through it either. (allie/semantic/snooping.py holds the rules;
docs/language-reference.md explains them.)

`at` is a fraction of the bars (`0.7`) or a bar index (`700`). An index
stays put when the data is cut, which is what the look-ahead audit does,
so it audits a test-set backtest too; a fraction moves with the data.

## Backtesting on the test set

The strategy must have a price parameter -- `strategy S(p: PriceSeries)`
-- so its conditions are computed for the test bars. They are computed
over the *whole* history, training bars included, and then the test
bars are kept: an SMA(…, 200) starts the test window warmed up, as it
would have been in real time. The look-ahead analysis has already
proved every condition uses only earlier bars, so the training bars are
history here, not a leak.

## Walk-forward

    walk_forward AAPL folds 4 into train, test {
        ... sweep on train, choose ...
        backtest Chosen on test;
    }

The bars are cut into folds + 1 equal blocks. Fold k (1 to folds)
trains on blocks 0 to k-1 -- everything before it, an *anchored*
window -- and tests on block k. The body runs once per fold, with its
own `train` and `test`, and must evaluate on `test` exactly once. After
the last fold, the results of every test window are reported together:
fold by fold, and stitched into one out-of-sample equity curve, each
fold starting from the previous one's equity. That curve is the honest
estimate: every bar of it was traded by a strategy chosen without
seeing it.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from allie.quant.backtest_engine import BacktestResult, bar_returns, compute_metrics
from allie.runtime.errors import AllieValueError
from allie.runtime.values import PriceSeriesValue, SeriesValue


@dataclass(eq=False)
class TestSetValue:
    """The sealed bars `[start, end)` of `prices`. Only a backtest opens
    it, and only once."""

    __test__ = False  # not a pytest test class, despite the name

    prices: PriceSeriesValue
    start: int
    end: int
    name: str
    on_result: Callable[[BacktestResult], None] | None = None
    evaluated: bool = False

    def open_once(self) -> None:
        """Called by the backtest that evaluates it. The type checker
        already allows one; this keeps the REPL, where submissions are
        checked one at a time, to the same rule."""
        if self.evaluated:
            raise AllieValueError(
                f"the test set '{self.name}' has already been evaluated once; evaluating it "
                "again means choosing by its results"
            )
        self.evaluated = True


def open_target(
    target: object, start: int, end: int
) -> tuple[object, int, int, Callable[[BacktestResult], None] | None]:
    """What a backtest `on` this value runs over: a test set's whole
    series and its window (opening it, once), or the value itself with
    the bounds as written. And what to tell when it's done, if anything."""
    if isinstance(target, TestSetValue):
        target.open_once()
        return target.prices, target.start, target.end, target.on_result
    return target, start, end, None


def prefix(prices: PriceSeriesValue, bars: int) -> PriceSeriesValue:
    window = slice(0, bars)
    return PriceSeriesValue(
        open=SeriesValue(prices.open.data[window]),
        high=SeriesValue(prices.high.data[window]),
        low=SeriesValue(prices.low.data[window]),
        close=SeriesValue(prices.close.data[window]),
        volume=SeriesValue(prices.volume.data[window]),
        dates=prices.dates[window] if len(prices.dates) else prices.dates,
    )


def split_point(prices: PriceSeriesValue, at: float | int) -> int:
    """The first test bar. An Int is a bar index, a Float a fraction of
    the bars; either way both sides must keep at least one bar."""
    n = len(prices.close)
    if isinstance(at, bool) or not isinstance(at, (int, float)):
        raise AllieValueError(f"split: 'at' must be a number, got {at!r}")
    if isinstance(at, float):
        if not (math.isfinite(at) and 0.0 < at < 1.0):
            raise AllieValueError(f"split: a fraction must be between 0 and 1, got {at}")
        point = math.floor(at * n)
    else:
        point = at
    if not 1 <= point < n:
        raise AllieValueError(
            f"split: the split falls at bar {point} of {n}, which leaves "
            f"{'no training' if point < 1 else 'no test'} bars"
        )
    return point


def split_train(prices: PriceSeriesValue, at: float | int) -> PriceSeriesValue:
    return prefix(prices, split_point(prices, at))


def split_test(prices: PriceSeriesValue, at: float | int, name: str) -> TestSetValue:
    return TestSetValue(prices, split_point(prices, at), len(prices.close), name)


# ---- walk-forward ----


@dataclass
class _Fold:
    train_bars: int
    result: BacktestResult


@dataclass(eq=False)
class WalkForward:
    """The folds of one `walk_forward` block, and what each test
    window's backtest returned."""

    prices: PriceSeriesValue
    folds: int
    name: str
    results: list[_Fold] = field(default_factory=list)
    fold: int = 0  # the one being run: 1 to folds, once advance() has started it

    def __post_init__(self) -> None:
        n = len(self.prices.close)
        if self.folds < 1:
            raise AllieValueError(f"walk_forward: folds must be at least 1, got {self.folds}")
        if n < self.folds + 1:
            raise AllieValueError(
                f"walk_forward: {self.folds} folds need at least {self.folds + 1} bars, got {n}"
            )
        self.edges = [k * n // (self.folds + 1) for k in range(self.folds + 2)]

    def advance(self) -> bool:
        """Moves to the next fold; False once they've all run. Every
        backend runs the body as `while walk.advance() { ... }`."""
        self.fold += 1
        return self.fold <= self.folds

    def train(self) -> PriceSeriesValue:
        """The current fold's training part: every bar before its test."""
        return prefix(self.prices, self.edges[self.fold])

    def test(self) -> TestSetValue:
        """The current fold's test window, sealed."""
        start, end = self.edges[self.fold], self.edges[self.fold + 1]

        def record(result: BacktestResult) -> None:
            self.results.append(_Fold(train_bars=start, result=result))

        return TestSetValue(self.prices, start, end, self.name, on_result=record)

    def stitched(self) -> BacktestResult | None:
        """Every test window's equity, chained: each fold's returns
        applied to where the previous fold left off."""
        if not self.results:
            return None
        first = self.results[0].result
        cash = first.config.cash  # what the first fold started with, before its first bar
        returns: list[float] = []
        for fold in self.results:
            equity = np.asarray(fold.result.equity_curve, dtype=np.float64)
            start_cash = fold.result.config.cash
            # Its first bar against the cash it started with (a fill at the
            # close costs something on bar 0), then bar to bar.
            returns.append(float(equity[0] / start_cash - 1.0))
            returns.extend(bar_returns(equity).tolist())
        curve = (cash * np.cumprod(1.0 + np.asarray(returns))).tolist()
        trades = sum(fold.result.metrics.num_trades for fold in self.results)
        metrics = compute_metrics(
            curve, num_trades=trades, periods_per_year=first.config.periods_per_year
        )
        last = self.results[-1].result
        period = (first.period[0], last.period[1]) if first.period and last.period else None
        return BacktestResult(
            strategy_name="walk-forward",
            symbol=self.name,
            metrics=metrics,
            trades=[],
            equity_curve=curve,
            config=first.config,
            period=period,
        )

    def report(self) -> str:
        width = 52
        rule, thin = "=" * width, "-" * width
        lines = [rule, f"{'WALK-FORWARD RESULTS':^{width}}".rstrip(), rule]
        lines.append(f"{'Fold':<5}{'Train':>7}  {'Test period':<24}{'Sharpe':>7}{'Return':>9}")
        for number, fold in enumerate(self.results, start=1):
            r = fold.result
            period = (
                f"{r.period[0]} to {r.period[1]}" if r.period else f"{len(r.equity_curve)} bars"
            )
            lines.append(
                f"{number:<5}{fold.train_bars:>7}  {period:<24}"
                f"{_number(r.metrics.sharpe):>7}{_pct(r.metrics.total_return):>9}"
            )
        stitched = self.stitched()
        if stitched is not None:
            m = stitched.metrics
            lines += [
                thin,
                f"Out of sample, {len(stitched.equity_curve)} bars, every one traded by a strategy",
                "chosen without seeing it:",
                f"{'Total Return':<16}{_pct(m.total_return):>{width - 16}}",
                f"{'CAGR':<16}{_pct(m.cagr):>{width - 16}}",
                f"{'Sharpe':<16}{_number(m.sharpe):>{width - 16}}",
                f"{'Max Drawdown':<16}{_pct(m.max_drawdown):>{width - 16}}",
                f"{'Trades':<16}{m.num_trades:>{width - 16}}",
            ]
        lines.append(rule)
        return "\n".join(lines)


def _pct(value: float) -> str:
    return "-" if math.isnan(value) else f"{value * 100:.2f}%"


def _number(value: float) -> str:
    return "-" if math.isnan(value) else f"{value:.2f}"


__all__ = [
    "TestSetValue",
    "WalkForward",
    "open_target",
    "prefix",
    "split_point",
    "split_test",
    "split_train",
]
