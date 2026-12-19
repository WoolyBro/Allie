"""Portfolio backtests: one strategy, run on several assets at once, in
one account.

    strategy Trend(p: PriceSeries) {
        when SMA(p.close, 20) crosses_above SMA(p.close, 50): buy();
        when SMA(p.close, 20) crosses_below SMA(p.close, 50): sell();
    }
    backtest Trend on [AAPL, MSFT, NVDA] weights equal rebalance monthly;

The strategy has a price parameter, so its conditions are worked out
once per asset, on that asset's own bars: `p` is AAPL for AAPL's
signals, MSFT for MSFT's. Every backend computes them and hands them to
`run_portfolio_backtest` below, the one portfolio engine, just as every
single-asset backtest goes through `run_backtest`.

## Lining the assets up

Assets don't always trade on the same days: one lists later, another
misses a day. The policy:

- If every asset has dates, the portfolio's calendar is the **union** of
  their dates, in order. On a date an asset has no bar, its conditions
  are false, its orders wait (as for a bar with no usable price), and
  its position is valued at its last close. Before its first bar it
  holds nothing.
- If no asset has dates, they must have the same number of bars, and
  bar i of each is the same moment.
- Some with dates and some without is an error: there is no honest way
  to line them up.

Each asset's conditions are computed on its own bars, *then* placed on
the calendar, so a missing day never puts a gap inside an SMA window.

## The account

One cash balance, and a position in each asset. Each asset has a
**weight** -- `weights equal` gives each 1/N; `weights [0.5, 0.3, 0.2]`
sets them, each 0 or more and adding up to at most 1, the rest staying
in cash. An asset's orders work as in a single-asset backtest, but on
its share of the account: `buy()` holds `weight` times equity in it,
`target(0.5)` half that, `short()` minus `weight`. Fills, slippage and
commission follow the same rules (allie/quant/backtest_engine.py),
sized against the whole account's equity with each asset at its latest
price.

## Rebalancing

Prices move, so a position drifts from its share. `rebalance` says when
it is put back: `never` (only orders trade), `daily` (every bar),
`weekly` or `monthly` (the first bar of each new ISO week or calendar
month; these need dates). A rebalance trades at the same point an order
fills -- the bar's open by default -- and pays the same costs. Only the
calendar decides when, so it can't look ahead.

## What the result reports

The usual metrics, for the account as a whole, plus each asset's
weight, completed trades and profit and loss (`AssetResult`). Buy &
Hold is the weighted basket held from the first bar, never rebalanced.
`stop_loss` and `take_profit` aren't supported here yet: the type
checker rejects them, and so does this module.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from allie.quant.backtest_engine import (
    AssetResult,
    BacktestConfig,
    BacktestRecord,
    BacktestResult,
    Trade,
    WhenSignal,
    _OpenTrade,
    _period,
    _pop_engine,
    _push_engine,
    _sign,
    _tradable,
    compute_metrics,
    notify,
    solve_fill,
)
from allie.runtime.errors import AllieValueError
from allie.runtime.values import PriceSeriesValue

REBALANCE_RULES = ("never", "daily", "weekly", "monthly")


@dataclass
class PortfolioAsset:
    """One asset, as the backends hand it over: its prices, its weight
    (NaN for `weights equal`), and its strategy's clauses, computed on
    its own bars."""

    symbol: str
    prices: PriceSeriesValue
    weight: float
    clauses: list[WhenSignal] = field(default_factory=list)


# ---- lining up ----


def align(assets: Sequence[PortfolioAsset]) -> tuple[np.ndarray, list[np.ndarray]]:
    """The calendar's dates (empty if there are none), and for each asset
    the index of its bar on each calendar bar, or -1 where it has none."""
    dated = [len(asset.prices.dates) > 0 for asset in assets]
    if all(dated):
        calendar = np.unique(np.concatenate([asset.prices.dates for asset in assets]))
        maps = []
        for asset in assets:
            dates = asset.prices.dates
            if np.any(dates[1:] <= dates[:-1]):
                raise AllieValueError(
                    f"backtest: {asset.symbol}'s dates are not in order, so it can't be "
                    "lined up with the others"
                )
            where = np.searchsorted(dates, calendar)
            found = (where < len(dates)) & (dates[np.minimum(where, len(dates) - 1)] == calendar)
            maps.append(np.where(found, where, -1))
        return calendar, maps
    if any(dated):
        with_dates = [a.symbol for a, d in zip(assets, dated, strict=True) if d]
        without = [a.symbol for a, d in zip(assets, dated, strict=True) if not d]
        raise AllieValueError(
            f"backtest: {', '.join(with_dates)} have dates and {', '.join(without)} don't, "
            "so the bars can't be lined up"
        )
    lengths = {len(asset.prices.close) for asset in assets}
    if len(lengths) != 1:
        raise AllieValueError(
            "backtest: without dates the assets must have the same number of bars, got "
            + ", ".join(f"{a.symbol} {len(a.prices.close)}" for a in assets)
        )
    n = lengths.pop()
    return np.empty(0, dtype="datetime64[ns]"), [np.arange(n) for _ in assets]


def rebalance_bars(rule: str, dates: np.ndarray, n: int) -> np.ndarray:
    """Which calendar bars rebalance: the first of each new week or
    month, every bar, or none."""
    if rule not in REBALANCE_RULES:
        raise AllieValueError(
            f"backtest: unknown rebalance rule '{rule}'; it is one of " + ", ".join(REBALANCE_RULES)
        )
    if rule == "never":
        return np.zeros(n, dtype=bool)
    if rule == "daily":
        return np.ones(n, dtype=bool)
    if len(dates) != n:
        raise AllieValueError(f"backtest: rebalance {rule} needs dates, and these prices have none")
    days = dates.astype("datetime64[D]")
    if rule == "monthly":
        period = days.astype("datetime64[M]").astype(np.int64)
    else:  # weekly: a week starts on Monday, and 1970-01-01 was a Thursday
        period = (days.astype(np.int64) + 3) // 7
    changed = np.zeros(n, dtype=bool)
    changed[1:] = period[1:] != period[:-1]
    return changed


def weights_of(assets: Sequence[PortfolioAsset]) -> list[float]:
    given = [asset.weight for asset in assets]
    if all(math.isnan(w) for w in given):
        return [1.0 / len(assets)] * len(assets)
    for asset, w in zip(assets, given, strict=True):
        if not math.isfinite(w) or w < 0.0:
            raise AllieValueError(f"backtest: {asset.symbol}'s weight must be 0 or more, got {w}")
    if sum(given) > 1.0 + 1e-9:
        raise AllieValueError(
            f"backtest: the weights add up to {sum(given):g}; they can add up to at most 1 "
            "(the rest stays in cash)"
        )
    return given


# ---- the engine ----


@dataclass
class _Sleeve:
    """One asset's state in the account."""

    symbol: str
    weight: float
    open_: list[float]
    close: list[float]
    present: list[bool]  # per calendar bar: does it have a bar here
    clauses: list[tuple[list[bool], Callable[[], None]]]
    shares: float = 0.0
    target: float = 0.0  # the fraction of its share held, as of the last fill
    pending: float | None = None
    mark: float = math.nan  # the last usable price
    open_trade: _OpenTrade | None = None
    trip_cash: float = 0.0  # cash in (+) and out (-) since the open trade began
    cash_flow: float = 0.0  # ... since the backtest began
    trades: list[Trade] = field(default_factory=list)
    costs: float = 0.0


class PortfolioEngine:
    """Bar-by-bar driver for a portfolio. The order builtins reach it
    through `current_engine()`, like the single-asset engine, and act on
    the asset whose `when` action is running."""

    def __init__(
        self, sleeves: list[_Sleeve], rebalance: np.ndarray, config: BacktestConfig
    ) -> None:
        self.sleeves = sleeves
        self.rebalance = rebalance
        self.config = config
        self.cash = config.cash
        self.costs = 0.0
        self.ruined_at: int | None = None
        self.orders: list[tuple[int, float]] = []
        self.order_assets: list[str] = []
        self._index = 0
        self._current: _Sleeve | None = None

    # -- orders: what buy()/sell()/short()/cover()/target() call --

    def buy(self) -> None:
        if self._direction() <= 0:
            self._order(1.0)

    def sell(self) -> None:
        if self._direction() > 0:
            self._order(0.0)

    def short(self) -> None:
        if self._direction() >= 0:
            self._order(-1.0)

    def cover(self) -> None:
        if self._direction() < 0:
            self._order(0.0)

    def target(self, fraction: float) -> None:
        if not math.isfinite(fraction):
            raise AllieValueError(f"target: the fraction must be a finite number, got {fraction}")
        self._order(float(fraction))

    def _sleeve(self) -> _Sleeve:
        if self._current is None:  # pragma: no cover - only actions place orders
            raise AllieValueError("an order outside a strategy's action")
        return self._current

    def _direction(self) -> int:
        sleeve = self._sleeve()
        return _sign(sleeve.pending if sleeve.pending is not None else sleeve.shares)

    def _order(self, fraction: float) -> None:
        sleeve = self._sleeve()
        if self.ruined_at is None:
            sleeve.pending = fraction
            self.orders.append((self._index, fraction))
            self.order_assets.append(sleeve.symbol)

    # -- the loop --

    def run(self, n: int) -> tuple[list[float], list[float], list[bool]]:
        fill_at_open = self.config.fill == "open"
        equity_curve: list[float] = []
        positions: list[float] = []
        held: list[bool] = []
        _push_engine(self)
        try:
            for i in range(n):
                self._index = i
                if fill_at_open:
                    self._trade_at([s.open_ for s in self.sleeves], i)
                for sleeve in self.sleeves:
                    if not sleeve.present[i]:
                        continue
                    self._current = sleeve
                    for fires, action in sleeve.clauses:
                        if fires[i]:
                            action()
                self._current = None
                if not fill_at_open:
                    self._trade_at([s.close for s in self.sleeves], i)
                equity, position = self._mark_to_market(i)
                equity_curve.append(equity)
                positions.append(position)
                held.append(any(s.shares for s in self.sleeves))
        finally:
            _pop_engine()
        return equity_curve, positions, held

    def _trade_at(self, prices: list[list[float]], i: int) -> None:
        """Fills waiting orders, then rebalances if this bar does, at
        `prices` (the opens, or the closes)."""
        for sleeve, series in zip(self.sleeves, prices, strict=True):
            if sleeve.present[i] and _tradable(series[i]):
                sleeve.mark = series[i]
        for sleeve, series in zip(self.sleeves, prices, strict=True):
            if sleeve.pending is not None and sleeve.present[i] and _tradable(series[i]):
                fraction, sleeve.pending = sleeve.pending, None
                self._rebalance(sleeve, fraction, series[i], "signal")
        if self.rebalance[i] and self.ruined_at is None:
            for sleeve, series in zip(self.sleeves, prices, strict=True):
                if sleeve.target and sleeve.present[i] and _tradable(series[i]):
                    self._fill(sleeve, sleeve.target, series[i], "rebalance")

    def _equity(self) -> float:
        return self.cash + sum(s.shares * s.mark for s in self.sleeves if s.shares)

    def _mark_to_market(self, i: int) -> tuple[float, float]:
        for sleeve in self.sleeves:
            if sleeve.present[i] and _tradable(sleeve.close[i]):
                sleeve.mark = sleeve.close[i]
        equity = self._equity()
        if equity <= 0.0 and self.ruined_at is None and any(s.shares for s in self.sleeves):
            # The account is wiped out: close it all and stop trading.
            for sleeve in self.sleeves:
                if sleeve.shares:
                    self._fill(sleeve, 0.0, sleeve.mark, "ruin")
                sleeve.pending = None
            self.ruined_at = i
            equity = self.cash
        equity = max(equity, 0.0)
        net = sum(s.shares * s.mark for s in self.sleeves if s.shares)
        return equity, (net / equity if equity > 0 else 0.0)

    # -- fills --

    def _rebalance(self, sleeve: _Sleeve, fraction: float, price: float, reason: str) -> None:
        """A reversal is two fills, the close and then the open, as in the
        single-asset engine."""
        if sleeve.shares and _sign(fraction) != _sign(sleeve.shares):
            self._fill(sleeve, 0.0, price, reason)
        if fraction != 0.0:
            self._fill(sleeve, fraction, price, reason)
        sleeve.target = fraction

    def _fill(self, sleeve: _Sleeve, fraction: float, price: float, reason: str) -> None:
        sleeve.mark = price
        equity = self._equity()
        if fraction != 0.0 and equity <= 0.0:
            return
        fill = solve_fill(fraction * sleeve.weight, sleeve.shares, price, equity, self.config)
        if fill is None:
            return
        delta, fill_price, per_share = fill
        before = sleeve.shares
        cash = -delta * per_share
        self.cash += cash
        sleeve.cash_flow += cash
        sleeve.trip_cash += cash
        sleeve.shares = before + delta if fraction != 0.0 else 0.0
        cost = abs(delta) * (fill_price * self.config.commission + price * self.config.slippage)
        sleeve.costs += cost
        self.costs += cost
        if not before and sleeve.shares:
            sleeve.trip_cash = cash
            sleeve.open_trade = _OpenTrade(
                direction=_sign(sleeve.shares),
                entry_index=self._index,
                entry_price=fill_price,
                entry_equity=equity,
                entry_notional=abs(sleeve.shares) * fill_price,
            )
        elif before and not sleeve.shares:
            opened = sleeve.open_trade
            assert opened is not None
            sleeve.trades.append(
                Trade(
                    entry_index=opened.entry_index,
                    entry_price=opened.entry_price,
                    exit_index=self._index,
                    exit_price=fill_price,
                    direction=opened.direction,
                    # Flat in this asset again: every cash flow since it
                    # opened is the trade's P&L, costs included.
                    pnl=sleeve.trip_cash,
                    entry_notional=opened.entry_notional,
                    exit_reason=reason,
                    symbol=sleeve.symbol,
                )
            )
            sleeve.open_trade = None


def run_portfolio_backtest(
    strategy_name: str,
    assets: Sequence[PortfolioAsset],
    rebalance: str,
    start: int,
    end: int,
    *,
    config: BacktestConfig | None = None,
) -> BacktestResult:
    """**The** portfolio entry point: every backend calls exactly this.
    `start`/`end` are bars of the calendar, clamped as in `run_backtest`."""
    config = config if config is not None else BacktestConfig()
    if not assets:
        raise AllieValueError("backtest: a portfolio needs at least one asset")
    if config.stop_loss is not None or config.take_profit is not None:
        raise AllieValueError(
            "backtest: stop_loss and take_profit aren't supported in a portfolio backtest yet"
        )
    for asset in assets:
        if len(asset.prices.close) == 0:
            raise AllieValueError(f"backtest: {asset.symbol} has no bars")
    names = [asset.symbol for asset in assets]
    if len(set(names)) != len(names):
        raise AllieValueError(f"backtest: an asset is listed twice in [{', '.join(names)}]")
    weights = weights_of(assets)
    for asset in assets:
        for number, clause in enumerate(asset.clauses, start=1):
            if len(clause.signal) != len(asset.prices.close):
                raise AllieValueError(
                    f"backtest: the condition of 'when' clause {number} of '{strategy_name}' "
                    f"has {len(clause.signal)} bars, but {asset.symbol} has "
                    f"{len(asset.prices.close)}"
                )

    dates, maps = align(assets)
    n_bars = len(maps[0])
    clamped_end = min(end, n_bars)
    if start < 0:
        raise AllieValueError(f"backtest: start bar {start} is negative")
    if start >= n_bars:
        raise AllieValueError(f"backtest: start bar {start} is past the last bar ({n_bars - 1})")
    if start >= clamped_end:
        raise AllieValueError(f"backtest: empty bar range (start={start}, end={clamped_end})")
    window = slice(start, clamped_end)
    rebalancing = rebalance_bars(rebalance, dates, n_bars)[window]

    def on_calendar(values: np.ndarray, where: np.ndarray, missing: float | bool) -> np.ndarray:
        """`values`, one per bar of the asset, placed on the calendar."""
        placed: np.ndarray = np.where(where >= 0, values[np.maximum(where, 0)], missing)
        return placed

    sleeves: list[_Sleeve] = []
    aligned_signals: list[np.ndarray] = []
    labels: list[str] = []
    for asset, where, weight in zip(assets, maps, weights, strict=True):
        p = asset.prices
        clauses = []
        for number, clause in enumerate(asset.clauses, start=1):
            fires = on_calendar(clause.signal.data, where, False).astype(bool)
            aligned_signals.append(fires)  # every bar, as a record's signals are
            labels.append(f"'when' clause {number} on {asset.symbol}")
            clauses.append((fires[window].tolist(), clause.action))
        sleeves.append(
            _Sleeve(
                symbol=asset.symbol,
                weight=weight,
                open_=on_calendar(p.open.data, where, math.nan)[window].tolist(),
                close=on_calendar(p.close.data, where, math.nan)[window].tolist(),
                present=(where[window] >= 0).tolist(),
                clauses=clauses,
            )
        )

    engine = PortfolioEngine(sleeves, rebalancing, config)
    n = clamped_end - start
    equity_curve, positions, held = engine.run(n)
    trades = sorted(
        (trade for sleeve in sleeves for trade in sleeve.trades),
        key=lambda t: (t.exit_index, t.symbol),
    )
    metrics = compute_metrics(
        equity_curve, num_trades=len(trades), periods_per_year=config.periods_per_year
    )
    label = "[" + ", ".join(names) + "]"
    result = BacktestResult(
        strategy_name=strategy_name,
        symbol=label,
        metrics=metrics,
        trades=trades,
        equity_curve=equity_curve,
        positions=positions,
        costs=engine.costs,
        buy_hold_return=_basket_buy_and_hold(sleeves),
        config=config,
        period=_period(dates[window], n) if len(dates) else None,
        ruined_at=engine.ruined_at,
        assets=tuple(
            AssetResult(
                symbol=s.symbol,
                weight=s.weight,
                trades=len(s.trades),
                pnl=s.cash_flow + (s.shares * s.mark if s.shares else 0.0),
                costs=s.costs,
                bars=sum(s.present),
            )
            for s in sleeves
        ),
        rebalance=rebalance,
        held=held,
    )
    notify(
        BacktestRecord(
            strategy_name=strategy_name,
            symbol=label,
            start=start,
            end=clamped_end,
            signals=tuple(aligned_signals),
            orders=tuple(engine.orders),
            result=result,
            bars=n_bars,
            signal_labels=tuple(labels),
            order_assets=tuple(engine.order_assets),
        )
    )
    return result


def _basket_buy_and_hold(sleeves: Sequence[_Sleeve]) -> float:
    """Each asset's buy-and-hold return over the bars it has, weighted;
    cash earns nothing."""
    total = 0.0
    for sleeve in sleeves:
        closes = np.asarray(sleeve.close, dtype=np.float64)
        usable = closes[np.isfinite(closes) & (closes > 0)]
        if len(usable) < 2:
            return math.nan
        total += sleeve.weight * float(usable[-1] / usable[0] - 1.0)
    return total


__all__ = [
    "REBALANCE_RULES",
    "PortfolioAsset",
    "PortfolioEngine",
    "align",
    "rebalance_bars",
    "run_portfolio_backtest",
]
