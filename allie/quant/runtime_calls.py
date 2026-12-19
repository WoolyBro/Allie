"""The internal calls the IR lowering emits for the backtest language,
and the one table that runs them.

`strategy`, `backtest`, `split` and `walk_forward` have no instructions
of their own: allie/ir/lowering.py turns each into a few `Call`s to the
names below, each with at most four arguments so it fits the LLVM
bridge's fixed signature. The IR interpreter and the LLVM bridge
(allie/codegen/runtime_bridge.py) both look the name up in `CALLS`, so
there is one implementation, not one per backend; the tree-walking
interpreter calls the same engine functions directly.

A backtest of a strategy with a price parameter is lowered as: compute
each condition by calling it (it is a function of the parameter), then
register the strategy's clauses fresh, then run --

    prices = __prices_of(target)             # a test set's whole series
    cond_i = __when_cond_S_i(prices)         # one per clause
    __strategy_declare("S")                  # forget earlier clauses
    __strategy_clause("S|<when body>", cond)  # one per clause
    __backtest_option(name, value)           # one per `with` option
    __backtest_run("S|SYM", prices, from, to)

-- and a portfolio as one `__portfolio_asset` per asset, each followed by
its `__portfolio_clause`s, then the options and `__portfolio_run`. A
walk-forward is a loop:

    walk = __walk_forward_begin(prices, folds, "test")
    while __walk_forward_next(walk) {
        train = __walk_forward_train(walk); test = __walk_forward_test(walk)
        ... the body ...
    }
    __walk_forward_end(walk)                 # prints the report

Every user expression these take is evaluated in the same order on
every backend: a strategy's conditions (asset by asset, clause by
clause), then the weights, then `from`/`to`, then the options.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from allie.quant.backtest_engine import (
    WhenSignal,
    _pending_options,
    _resolve_when_body,
    add_strategy_clause,
    config_from_options,
    declare_strategy,
    reset_strategy_registry,
    run_registered_backtest,
    set_backtest_option,
)
from allie.quant.portfolio import PortfolioAsset, run_portfolio_backtest
from allie.quant.splits import (
    TestSetValue,
    WalkForward,
    open_target,
    split_test,
    split_train,
)
from allie.runtime.elementwise import as_signal
from allie.runtime.errors import AllieValueError
from allie.runtime.values import PriceSeriesValue

# Name of the call -> what it does.
STRATEGY_DECLARE = "__strategy_declare"
STRATEGY_CLAUSE = "__strategy_clause"
BACKTEST_OPTION = "__backtest_option"
BACKTEST_RUN = "__backtest_run"
PRICES_OF = "__prices_of"
PORTFOLIO_ASSET = "__portfolio_asset"
PORTFOLIO_CLAUSE = "__portfolio_clause"
PORTFOLIO_RUN = "__portfolio_run"
SPLIT_TRAIN = "__split_train"
SPLIT_TEST = "__split_test"
WALK_FORWARD_BEGIN = "__walk_forward_begin"
WALK_FORWARD_NEXT = "__walk_forward_next"
WALK_FORWARD_TRAIN = "__walk_forward_train"
WALK_FORWARD_TEST = "__walk_forward_test"
WALK_FORWARD_END = "__walk_forward_end"

_assets: list[PortfolioAsset] = []


def reset() -> None:
    """Clears what a run left registered; called before every run."""
    reset_strategy_registry()
    _assets.clear()


def backtest_run(spec: str, target: object, start: float, end: float) -> object:
    """`spec` is "strategy|symbol". `target` is a PriceSeries or a test set."""
    prices, first, last, finish = open_target(target, int(start), int(end))
    result = run_registered_backtest(spec, prices, first, last)  # type: ignore[arg-type]
    if finish is not None:
        finish(result)
    return result


def prices_of(target: object) -> object:
    """The series a strategy's conditions are computed on: a test set's
    whole series -- they need the history before the test bars, and the
    look-ahead analysis has proved they read nothing after a bar -- or a
    PriceSeries itself."""
    return target.prices if isinstance(target, TestSetValue) else target


def portfolio_asset(symbol: str, prices: object, weight: float) -> None:
    if not isinstance(prices, PriceSeriesValue):
        raise AllieValueError(
            f"backtest: '{symbol}' must be a PriceSeries (from load(...)), "
            f"got {type(prices).__name__}"
        )
    _assets.append(PortfolioAsset(symbol=symbol, prices=prices, weight=float(weight)))


def portfolio_clause(spec: str, condition: object) -> None:
    """`spec` is "strategy|asset|when body"."""
    _strategy, symbol, body_fn = spec.split("|")
    asset = _assets[-1]
    if asset.symbol != symbol:  # pragma: no cover - the lowering emits them in order
        raise AllieValueError(f"internal: a clause for {symbol} after {asset.symbol}")
    asset.clauses.append(
        WhenSignal(signal=as_signal(condition), action=_resolve_when_body(body_fn))
    )


def portfolio_run(spec: str, start: float, end: float) -> object:
    """`spec` is "strategy|rebalance rule"."""
    strategy_name, rebalance = spec.split("|")
    assets = list(_assets)
    _assets.clear()
    options = dict(_pending_options)
    _pending_options.clear()
    return run_portfolio_backtest(
        strategy_name,
        assets,
        rebalance,
        int(start),
        int(end),
        config=config_from_options(options),
    )


def _prices(keyword: str, value: object) -> PriceSeriesValue:
    if not isinstance(value, PriceSeriesValue):
        raise AllieValueError(
            f"{keyword}: needs a PriceSeries (from load(...)), got {type(value).__name__}"
        )
    return value


def walk_forward_begin(prices: object, folds: object, name: str) -> WalkForward:
    return WalkForward(_prices("walk_forward", prices), int(folds), name)  # type: ignore[call-overload]


def walk_forward_end(walk: object) -> None:
    if not isinstance(walk, WalkForward):  # pragma: no cover - the lowering emits it
        raise AllieValueError("internal: __walk_forward_end needs a walk-forward")
    print(walk.report())


def _walk(walk: object) -> WalkForward:
    if not isinstance(walk, WalkForward):  # pragma: no cover - the lowering emits it
        raise AllieValueError("internal: a walk-forward call needs a walk-forward")
    return walk


CALLS: dict[str, Callable[..., object]] = {
    STRATEGY_DECLARE: declare_strategy,
    STRATEGY_CLAUSE: add_strategy_clause,
    BACKTEST_OPTION: set_backtest_option,
    BACKTEST_RUN: backtest_run,
    PRICES_OF: prices_of,
    PORTFOLIO_ASSET: portfolio_asset,
    PORTFOLIO_CLAUSE: portfolio_clause,
    PORTFOLIO_RUN: portfolio_run,
    SPLIT_TRAIN: lambda prices, at: split_train(_prices("split", prices), at),
    SPLIT_TEST: lambda prices, at, name: split_test(_prices("split", prices), at, name),
    WALK_FORWARD_BEGIN: walk_forward_begin,
    WALK_FORWARD_NEXT: lambda walk: _walk(walk).advance(),
    WALK_FORWARD_TRAIN: lambda walk: _walk(walk).train(),
    WALK_FORWARD_TEST: lambda walk: _walk(walk).test(),
    WALK_FORWARD_END: walk_forward_end,
}

# `weights equal`, passed as each asset's weight.
EQUAL_WEIGHT = math.nan

__all__ = ["CALLS", "EQUAL_WEIGHT", "reset"]
