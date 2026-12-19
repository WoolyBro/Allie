"""Portfolios, splits and walk-forward, end to end: the syntax, the type
rules, every backend agreeing (`--verify`), and the look-ahead audit.

The engines themselves are tested against oracles in test_portfolio.py;
the rules about test sets in test_snooping.py. This file checks the
language around them, and the splitting arithmetic (allie/quant/splits.py).
"""

from __future__ import annotations

import io
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import pytest

import allie.stdlib as stdlib
from allie.ast.nodes import Program
from allie.cli import main
from allie.lexer.lexer import Lexer
from allie.parser.parser import Parser
from allie.quant.backtest_engine import BacktestConfig, BacktestResult, compute_metrics
from allie.quant.splits import TestSetValue, WalkForward, split_point, split_test, split_train
from allie.runtime.errors import AllieValueError
from allie.runtime.values import PriceSeriesValue, SeriesValue
from allie.semantic.audit import audit
from allie.semantic.resolver import Resolver
from allie.typechecker.checker import TypeChecker

_ROOT = Path(__file__).resolve().parents[2]
_HEADER = """\
let AAPL = load("tests/fixtures/AAPL_sample.csv");
let MSFT = load("tests/fixtures/AAPL_sample.csv");
let slow: Int = 10;
strategy Trend(p: PriceSeries) {
    when SMA(p.close, 3) crosses_above SMA(p.close, slow): buy();
    when SMA(p.close, 3) crosses_below SMA(p.close, slow): sell();
}
"""


@pytest.fixture(autouse=True)
def _in_the_repo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(_ROOT)


def _run(tmp_path: Path, source: str, *args: str) -> tuple[int, str, str]:
    path = tmp_path / "program.qs"
    path.write_text(source, encoding="utf-8")
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main([*args[:1], str(path), *args[1:]])
    return code, out.getvalue(), err.getvalue()


def _verified(tmp_path: Path, source: str) -> str:
    code, out, err = _run(tmp_path, source, "run", "--verify")
    assert code == 0, err
    assert "[verified: tree, ir, llvm agree]" in err
    return out


def _checked(source: str) -> Program:
    program = Parser(Lexer(source).scan_tokens()).parse()
    Resolver().resolve(program)
    checker = TypeChecker()
    for name, signature in stdlib.builtin_function_types().items():
        checker.env.define(name, signature)
    checker.check(program)
    return program


# ---- every backend agrees ----


def test_a_portfolio_with_computed_weights_and_options(tmp_path: Path) -> None:
    out = _verified(
        tmp_path,
        _HEADER
        + """
let w: Float = 0.25;
let r = backtest Trend on [AAPL, MSFT] weights [w, w * 2.0] rebalance daily
    with commission: 0.001, slippage: 0.0;
print(r.sharpe);
print(r.trades);
backtest Trend on [AAPL, MSFT] from 5 to 50;
""",
    )
    assert "Asset       Weight  Trades" in out and "50.00%" in out


def test_a_split_at_a_bar_index_and_its_final_evaluation(tmp_path: Path) -> None:
    out = _verified(
        tmp_path,
        _HEADER
        + """
split AAPL at 40 into train, test;
backtest Trend on train;
let r = backtest Trend on test;
print(r.total_return);
""",
    )
    assert "Bars                                  40" in out  # the training part
    assert out.splitlines()[-1] != ""  # the test set's total return, from the expression form


def test_a_walk_forward_with_a_sweep_in_each_fold(tmp_path: Path) -> None:
    out = _verified(
        tmp_path,
        _HEADER
        + """
walk_forward AAPL folds 3 into train, test {
    let best: Float = 0.0 - 1000.0;
    let chosen: Int = 10;
    for let w: Int = 4; w <= 12; w = w + 4 {
        slow = w;
        let r = backtest Trend on train;
        if r.sharpe > best { best = r.sharpe; chosen = w; }
    }
    slow = chosen;
    backtest Trend on test;
}
""",
    )
    assert "WALK-FORWARD RESULTS" in out and out.count("BACKTEST RESULTS") == 3


def test_a_strategy_declared_inside_a_loop_reads_its_variable(tmp_path: Path) -> None:
    out = _verified(
        tmp_path,
        """\
let AAPL = load("tests/fixtures/AAPL_sample.csv");
for let w: Int = 4; w <= 8; w = w + 4 {
    strategy Cross(p: PriceSeries) { when p.close crosses_above SMA(p.close, w): buy(); }
    let r = backtest Cross on AAPL;
    print(r.trades);
}
""",
    )
    assert len(out.split()) == 2


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("print(backtest_pvalue(backtest Trend on [AAPL, MSFT]));", "isn't supported yet"),
        ("backtest Trend on [AAPL, MSFT] weights [0.0 - 0.5, 0.5];", "0 or more"),
        ("split AAPL at 60 into train, test;\nbacktest Trend on test;", "no test bars"),
        ("walk_forward AAPL folds 100 into tr, te { backtest Trend on te; }", "at least 101 bars"),
    ],
)
def test_runtime_errors_agree_on_every_backend(tmp_path: Path, body: str, message: str) -> None:
    code, _, err = _run(tmp_path, _HEADER + body, "run", "--verify")
    assert code == 1, err
    assert message in err


# ---- what the syntax and types reject ----


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("backtest Trend on [AAPL, MSFT] weights [0.5];", "1 weight for 2 symbols"),
        ("backtest Trend on [AAPL] rebalance yearly;", "how often to rebalance"),
        (
            "strategy Two(p: PriceSeries, q: PriceSeries) { when p.close > 1.0: buy(); }",
            "takes one parameter",
        ),
        ("strategy I(p: Int) { when AAPL.close > 1.0: buy(); }", "a PriceSeries; got Int"),
        (
            "strategy Old { when AAPL.close > 1.0: buy(); }\nbacktest Old on [AAPL, MSFT];",
            "needs a strategy with a price parameter",
        ),
        ("backtest Trend on [AAPL] with stop_loss: 0.05;", "isn't supported in a portfolio"),
        ("backtest Trend on [AAPL, MSFT] weights [0.7, 0.6];", "add up to 1.3"),
        ('split AAPL at "x" into tr, te;', "a fraction of the bars"),
        ("walk_forward AAPL folds 2.5 into tr, te { backtest Trend on te; }", "must be an Int"),
        (
            "strategy Act(p: PriceSeries) { when p.close > 1.0: { print(p); } }",
            "its actions can't",
        ),
        ("strategy Trend(p: PriceSeries) { when p.close > 1.0: buy(); }", "already declared"),
    ],
)
def test_what_the_compiler_rejects(tmp_path: Path, body: str, message: str) -> None:
    code, out, err = _run(tmp_path, _HEADER + body, "check")
    assert code != 0 and message in err, err
    assert "unmatched" not in err  # one mistake, one error


def test_split_and_walk_forward_are_still_ordinary_names(tmp_path: Path) -> None:
    out = _verified(
        tmp_path, "let split: Int = 3;\nlet walk_forward: Int = split + 1;\nprint(walk_forward);"
    )
    assert out.strip() == "4"


# ---- the test set evaluates exactly the window ----


def test_a_test_set_backtest_is_the_full_series_backtest_over_its_window(tmp_path: Path) -> None:
    _, on_test, _ = _run(
        tmp_path, _HEADER + "split AAPL at 40 into train, test;\nbacktest Trend on test;", "run"
    )
    _, on_window, _ = _run(tmp_path, _HEADER + "backtest Trend on AAPL from 40 to 60;", "run")

    def table(out: str) -> list[str]:
        return [line for line in out.splitlines() if not line.startswith("Symbol")]

    assert table(on_test) == table(on_window)


# ---- the splitting arithmetic ----


def _series(n: int) -> PriceSeriesValue:
    closes = np.linspace(10.0, 20.0, n)
    return PriceSeriesValue(
        open=SeriesValue(closes),
        high=SeriesValue(closes),
        low=SeriesValue(closes),
        close=SeriesValue(closes),
        volume=SeriesValue(np.ones(n)),
    )


def test_a_split_point_is_a_fraction_or_a_bar_index() -> None:
    prices = _series(10)
    assert split_point(prices, 0.7) == 7 and split_point(prices, 3) == 3
    assert len(split_train(prices, 0.7).close) == 7
    test = split_test(prices, 0.7, "test")
    assert (test.start, test.end) == (7, 10)


@pytest.mark.parametrize("at", [0.0, 1.0, 0.05, 0, 10, float("nan")])
def test_a_split_must_leave_bars_on_both_sides(at: float) -> None:
    with pytest.raises(AllieValueError, match="split"):
        split_point(_series(10), at)


def test_a_test_set_opens_once() -> None:
    test = TestSetValue(_series(10), 7, 10, "test")
    test.open_once()
    with pytest.raises(AllieValueError, match="already been evaluated"):
        test.open_once()


def test_walk_forward_folds_are_anchored_and_cover_the_rest() -> None:
    walk = WalkForward(_series(103), 4, "test")
    windows = []
    while walk.advance():
        train, test = walk.train(), walk.test()
        assert len(train.close) == test.start  # every bar before the test window
        windows.append((test.start, test.end))
    assert windows[0][0] == 103 // 5 and windows[-1][1] == 103
    assert all(a[1] == b[0] for a, b in zip(windows, windows[1:], strict=False))


def test_the_stitched_curve_compounds_each_folds_return() -> None:
    walk = WalkForward(_series(50), 2, "test")
    config = BacktestConfig()
    rng = np.random.default_rng(5)
    finals = []
    while walk.advance():
        test = walk.test()
        curve = (
            config.cash * np.cumprod(1 + 0.01 * rng.standard_normal(test.end - test.start))
        ).tolist()
        finals.append(curve[-1] / config.cash)
        assert test.on_result is not None
        test.on_result(
            BacktestResult(
                strategy_name="S",
                symbol="X",
                metrics=compute_metrics(curve, num_trades=0, periods_per_year=252),
                trades=[],
                equity_curve=curve,
                config=config,
            )
        )
    stitched = walk.stitched()
    assert stitched is not None
    assert stitched.equity_curve[-1] == pytest.approx(config.cash * np.prod(finals), rel=1e-12)
    assert len(stitched.equity_curve) == 50 - 50 // 3


# ---- the look-ahead audit ----


def test_the_audit_compares_a_test_set_split_at_a_bar_index() -> None:
    program = _checked(_HEADER + "split AAPL at 40 into train, test;\nbacktest Trend on test;")
    report = audit(program)
    assert report.clean and report.backtests == 1
    assert report.compared == 59 - 40  # every cut that keeps a test bar


def test_the_audit_finds_a_cheat_in_one_asset_of_a_portfolio() -> None:
    program = _checked(
        _HEADER
        + """
strategy Peek(p: PriceSeries) { when shift(p.close, -1) > p.close: buy(); }
backtest Peek on [AAPL, MSFT];
"""
    )
    report = audit(program, first_leak=True)
    assert not report.clean
    assert report.leaks[0].subject == "'when' clause 1 on AAPL"


def test_the_audit_cuts_every_file_at_the_same_date() -> None:
    """ACME, BOLT and CORE have different dates; cut by position, the
    calendar would shift and an honest portfolio would look like a leak."""
    program = _checked(
        """\
let ACME = load("examples/data/ACME.csv");
let CORE = load("examples/data/CORE.csv");
strategy Trend(p: PriceSeries) {
    when SMA(p.close, 5) crosses_above SMA(p.close, 20): buy();
    when SMA(p.close, 5) crosses_below SMA(p.close, 20): sell();
}
backtest Trend on [ACME, CORE] rebalance monthly;
"""
    )
    report = audit(program, keep=[40, 210, 360, 650])
    assert report.clean, report.render()
    assert report.bars == 756 and report.compared == 4
