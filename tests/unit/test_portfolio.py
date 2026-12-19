"""Portfolio backtests (allie/quant/portfolio.py), checked against
oracles that don't share its code:

- pandas, for a basket held at fixed weights -- rebalanced daily, or
  bought once and left alone, with an asset missing days;
- the single-asset engine, which a one-asset portfolio at weight 1 must
  match exactly, fill for fill, on randomized prices, orders and costs.

Then the alignment policy, the rebalance calendar, and the errors.
Seeded, so a failure reproduces exactly.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from allie.quant.backtest_engine import (
    BacktestConfig,
    WhenSignal,
    current_engine,
    run_backtest,
)
from allie.quant.portfolio import (
    PortfolioAsset,
    align,
    rebalance_bars,
    run_portfolio_backtest,
)
from allie.runtime.errors import AllieValueError
from allie.runtime.values import BoolSeriesValue, PriceSeriesValue, SeriesValue

_FREE = BacktestConfig(slippage=0.0, commission=0.0)
_CASH = _FREE.cash


def _prices(
    closes: np.ndarray, opens: np.ndarray | None = None, dates: np.ndarray | None = None
) -> PriceSeriesValue:
    opens = closes if opens is None else opens
    return PriceSeriesValue(
        open=SeriesValue(opens),
        high=SeriesValue(np.maximum(opens, closes)),
        low=SeriesValue(np.minimum(opens, closes)),
        close=SeriesValue(closes),
        volume=SeriesValue(np.ones(len(closes))),
        dates=np.empty(0, dtype="datetime64[ns]") if dates is None else dates,
    )


def _walk(rng: np.random.Generator, n: int, start: float = 100.0) -> tuple[np.ndarray, np.ndarray]:
    closes = start * np.exp(np.cumsum(0.01 * rng.standard_normal(n)))
    opens = closes * np.exp(0.005 * rng.standard_normal(n))
    return opens, closes


def _order(method: str, *args: float) -> Callable[[], None]:
    def act() -> None:
        engine = current_engine()
        assert engine is not None
        getattr(engine, method)(*args)

    return act


def _on(n: int, bars: list[int]) -> BoolSeriesValue:
    fires = np.zeros(n, dtype=bool)
    fires[bars] = True
    return BoolSeriesValue(fires)


def _buy_at(n: int, bar: int = 0) -> list[WhenSignal]:
    return [WhenSignal(signal=_on(n, [bar]), action=_order("buy"))]


# ---- pandas oracles ----


def test_a_basket_rebalanced_daily_matches_pandas() -> None:
    rng = np.random.default_rng(7)
    n, weights = 200, [0.5, 0.3, 0.1]
    walks = [_walk(rng, n, 50.0 * (k + 1)) for k in range(3)]
    assets = [
        PortfolioAsset(f"A{k}", _prices(closes, opens), w, _buy_at(n))
        for k, ((opens, closes), w) in enumerate(zip(walks, weights, strict=True))
    ]
    result = run_portfolio_backtest("S", assets, "daily", 0, n, config=_FREE)

    # Bought at bar 1's open, then put back to the weights at every open:
    # equity grows open to open by the weighted returns, the rest in cash.
    opens = pd.DataFrame({k: w[0] for k, w in enumerate(walks)})
    closes = pd.DataFrame({k: w[1] for k, w in enumerate(walks)})
    w = pd.Series(weights)
    cash = 1.0 - w.sum()
    growth = cash + (opens.shift(-1) / opens).mul(w, axis=1).sum(axis=1)
    growth.iloc[0] = 1.0  # nothing is held from bar 0's open to bar 1's
    at_open = _CASH * growth.shift(1).fillna(1.0).cumprod()
    expected = at_open * (cash + (closes / opens).mul(w, axis=1).sum(axis=1))
    expected.iloc[0] = _CASH
    np.testing.assert_allclose(result.equity_curve, expected.to_numpy(), rtol=1e-12)


def test_a_basket_bought_once_matches_pandas_with_a_missing_day() -> None:
    rng = np.random.default_rng(11)
    n = 120
    calendar = np.busday_offset(np.datetime64("2024-01-01"), np.arange(n), roll="forward")
    (a_open, a_close), (b_open, b_close) = _walk(rng, n), _walk(rng, n, 30.0)
    gaps = [40, 41, 90]  # B has no bar on these dates
    keep = np.ones(n, dtype=bool)
    keep[gaps] = False
    a = PortfolioAsset("A", _prices(a_close, a_open, calendar), 0.6, _buy_at(n))
    b_prices = _prices(b_close[keep], b_open[keep], calendar[keep])
    b = PortfolioAsset("B", b_prices, 0.3, _buy_at(int(keep.sum())))
    result = run_portfolio_backtest("S", [a, b], "never", 0, n, config=_FREE)

    # Both fill at the second bar's open; B is valued at its last close
    # on the days it has none -- a forward fill.
    shares_a = 0.6 * _CASH / a_open[1]
    shares_b = 0.3 * _CASH / b_open[1]
    b_marked = pd.Series(np.where(keep, b_close, np.nan)).ffill().to_numpy()
    expected = 0.1 * _CASH + shares_a * a_close + shares_b * b_marked
    expected[0] = _CASH
    np.testing.assert_allclose(result.equity_curve, expected, rtol=1e-12)
    assert [asset.bars for asset in result.assets] == [n, n - len(gaps)]


def test_an_order_waits_for_the_assets_next_bar() -> None:
    n = 10
    calendar = np.busday_offset(np.datetime64("2024-01-01"), np.arange(n), roll="forward")
    keep = np.ones(n, dtype=bool)
    keep[[3, 4]] = False  # B misses two days right after its signal
    closes = np.linspace(10.0, 19.0, n)
    a = PortfolioAsset("A", _prices(closes, dates=calendar), 0.5)
    b = PortfolioAsset(
        "B",
        _prices(closes[keep], dates=calendar[keep]),
        0.5,
        [
            WhenSignal(signal=_on(int(keep.sum()), [2]), action=_order("buy")),
            WhenSignal(signal=_on(int(keep.sum()), [5]), action=_order("sell")),
        ],
    )
    result = run_portfolio_backtest("S", [a, b], "never", 0, n, config=_FREE)
    (trade,) = result.trades
    # B's bar 2 is calendar bar 2; its next bar is calendar bar 5; its own
    # bar 5 is calendar bar 7, so the sell fills at calendar bar 8.
    assert (trade.symbol, trade.entry_index, trade.exit_index) == ("B", 5, 8)


def test_a_late_listing_holds_nothing_before_its_first_bar() -> None:
    n = 30
    calendar = np.busday_offset(np.datetime64("2024-01-01"), np.arange(n), roll="forward")
    closes = np.linspace(10.0, 40.0, n)
    a = PortfolioAsset("A", _prices(closes, dates=calendar), 0.5, _buy_at(n))
    b = PortfolioAsset("B", _prices(closes[12:], dates=calendar[12:]), 0.5, _buy_at(n - 12))
    result = run_portfolio_backtest("S", [a, b], "never", 0, n, config=_FREE)
    shares_a = 0.5 * _CASH / closes[1]
    for i in range(1, 13):  # B fills at its second bar, calendar bar 13
        assert result.equity_curve[i] == pytest.approx(0.5 * _CASH + shares_a * closes[i])


# ---- the single-asset engine as the oracle ----


def _random_orders(rng: random.Random, n: int) -> list[WhenSignal]:
    clauses = []
    for method in ("buy", "sell", "short", "cover"):
        bars = sorted(rng.sample(range(n), rng.randint(0, n // 6)))
        clauses.append(WhenSignal(signal=_on(n, bars), action=_order(method)))
    for _ in range(2):
        bars = sorted(rng.sample(range(n), rng.randint(0, n // 10)))
        fraction = round(rng.uniform(-1.5, 1.5), 2)
        clauses.append(WhenSignal(signal=_on(n, bars), action=_order("target", fraction)))
    return clauses


@pytest.mark.parametrize("seed", range(40))
def test_a_one_asset_portfolio_is_the_single_asset_engine(seed: int) -> None:
    rng = random.Random(seed)
    n = rng.randint(20, 120)
    opens, closes = _walk(np.random.default_rng(seed), n)
    prices = _prices(closes, opens)
    config = BacktestConfig(
        slippage=rng.choice([0.0, 0.0005, 0.002]),
        commission=rng.choice([0.0, 0.001]),
        fill=rng.choice(["open", "close"]),
    )
    clauses = _random_orders(rng, n)
    start = rng.randint(0, n // 3)
    end = rng.randint(start + 2, n)

    single = run_backtest("S", "X", prices, clauses, start, end, config=config)
    basket = run_portfolio_backtest(
        "S", [PortfolioAsset("X", prices, 1.0, clauses)], "never", start, end, config=config
    )

    np.testing.assert_allclose(basket.equity_curve, single.equity_curve, rtol=1e-9)
    np.testing.assert_allclose(basket.positions, single.positions, rtol=1e-9, atol=1e-12)
    assert basket.costs == pytest.approx(single.costs, rel=1e-9, abs=1e-9)
    assert len(basket.trades) == len(single.trades)
    for mine, theirs in zip(basket.trades, single.trades, strict=True):
        assert (mine.entry_index, mine.exit_index, mine.direction) == (
            theirs.entry_index,
            theirs.exit_index,
            theirs.direction,
        )
        assert mine.entry_price == pytest.approx(theirs.entry_price, rel=1e-12)
        assert mine.exit_price == pytest.approx(theirs.exit_price, rel=1e-12)
        assert mine.pnl == pytest.approx(theirs.pnl, rel=1e-9, abs=1e-6)
    assert basket.metrics.sharpe == pytest.approx(single.metrics.sharpe, nan_ok=True, rel=1e-9)


def test_weights_scale_each_asset_independently_with_nothing_shared() -> None:
    """Two copies of one asset at 0.5 each trade like one at 1.0."""
    rng = random.Random(3)
    n = 80
    opens, closes = _walk(np.random.default_rng(3), n)
    prices = _prices(closes, opens)
    clauses = _random_orders(rng, n)
    one = run_portfolio_backtest(
        "S", [PortfolioAsset("X", prices, 1.0, clauses)], "never", 0, n, config=_FREE
    )
    two = run_portfolio_backtest(
        "S",
        [PortfolioAsset("X", prices, 0.5, clauses), PortfolioAsset("Y", prices, 0.5, clauses)],
        "never",
        0,
        n,
        config=_FREE,
    )
    np.testing.assert_allclose(two.equity_curve, one.equity_curve, rtol=1e-9)


# ---- the calendar ----


def test_the_calendar_is_the_union_of_the_dates() -> None:
    d = np.array(["2024-01-01", "2024-01-02", "2024-01-04"], dtype="datetime64[ns]")
    e = np.array(["2024-01-02", "2024-01-03"], dtype="datetime64[ns]")
    ones = np.ones(3)
    calendar, maps = align(
        [
            PortfolioAsset("A", _prices(ones, dates=d), 0.5),
            PortfolioAsset("B", _prices(ones[:2], dates=e), 0.5),
        ]
    )
    assert [str(x)[:10] for x in calendar] == [
        "2024-01-01",
        "2024-01-02",
        "2024-01-03",
        "2024-01-04",
    ]
    assert maps[0].tolist() == [0, 1, -1, 2] and maps[1].tolist() == [-1, 0, 1, -1]


def test_monthly_and_weekly_rebalance_on_the_first_bar_of_each_period() -> None:
    dates = np.array(
        ["2024-01-30", "2024-01-31", "2024-02-02", "2024-02-05", "2024-02-06", "2024-03-01"],
        dtype="datetime64[ns]",
    )
    assert rebalance_bars("monthly", dates, 6).tolist() == [False, False, True, False, False, True]
    # 2024-02-05 is a Monday; 2024-03-01 a Friday in a later week.
    assert rebalance_bars("weekly", dates, 6).tolist() == [False, False, False, True, False, True]
    assert rebalance_bars("daily", dates, 6).all()
    assert not rebalance_bars("never", dates, 6).any()


# ---- errors ----


def _asset(name: str, n: int = 5, weight: float = math.nan, dated: bool = False) -> PortfolioAsset:
    dates = (
        np.busday_offset(np.datetime64("2024-01-01"), np.arange(n), roll="forward")
        if dated
        else None
    )
    return PortfolioAsset(name, _prices(np.linspace(1.0, 2.0, n), dates=dates), weight)


@pytest.mark.parametrize(
    ("assets", "rule", "config", "message"),
    [
        ([], "never", _FREE, "at least one asset"),
        ([_asset("A"), _asset("A")], "never", _FREE, "listed twice"),
        ([_asset("A", 5), _asset("B", 6)], "never", _FREE, "same number of bars"),
        ([_asset("A", dated=True), _asset("B")], "never", _FREE, "can't be lined up"),
        ([_asset("A", weight=0.8), _asset("B", weight=0.4)], "never", _FREE, "at most 1"),
        ([_asset("A", weight=-0.1)], "never", _FREE, "0 or more"),
        ([_asset("A")], "monthly", _FREE, "needs dates"),
        ([_asset("A")], "yearly", _FREE, "unknown rebalance rule"),
        ([_asset("A")], "never", BacktestConfig(stop_loss=0.05), "stop_loss"),
    ],
)
def test_what_a_portfolio_rejects(
    assets: list[PortfolioAsset], rule: str, config: BacktestConfig, message: str
) -> None:
    with pytest.raises(AllieValueError, match=message):
        run_portfolio_backtest("S", assets, rule, 0, 10, config=config)
