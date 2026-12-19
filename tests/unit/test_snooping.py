"""Data snooping as a compile error (allie/semantic/snooping.py), and the
look-ahead analysis's treatment of train/test splits
(allie/semantic/lookahead.py, "Strategies with a price parameter, and
the test set").

Each rule gets a program that breaks it and one that doesn't, so a rule
that rejects everything fails as surely as one that rejects nothing.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import allie.stdlib as stdlib
from allie.ast.nodes import Program
from allie.errors import DiagnosticBag, Severity
from allie.lexer.lexer import Lexer
from allie.parser.parser import Parser
from allie.semantic.lookahead import check_lookahead
from allie.semantic.resolver import Resolver
from allie.typechecker.checker import TypeChecker

_ROOT = Path(__file__).resolve().parents[2]
_PRELUDE = """\
let AAPL = load("tests/fixtures/AAPL_sample.csv");
let MSFT = load("tests/fixtures/AAPL_sample.csv");
let IBM = load("tests/fixtures/AAPL_sample.csv");
let slow: Int = 10;
strategy Trend(p: PriceSeries) {
    when SMA(p.close, 3) crosses_above SMA(p.close, slow): buy();
    when SMA(p.close, 3) crosses_below SMA(p.close, slow): sell();
}
strategy Fixed {
    when IBM.close > 100.0: buy();
}
"""


def _checked(source: str) -> Program:
    program = Parser(Lexer(_PRELUDE + source).scan_tokens()).parse()
    Resolver().resolve(program)
    checker = TypeChecker()
    for name, signature in stdlib.builtin_function_types().items():
        checker.env.define(name, signature)
    checker.check(program)
    return program


def _diagnostics(source: str) -> DiagnosticBag:
    return check_lookahead(_checked(source))


def _errors(source: str) -> list[str]:
    return [d.message for d in _diagnostics(source).diagnostics if d.severity is Severity.ERROR]


def _snooping(source: str) -> list[str]:
    return [m for m in _errors(source) if m.startswith("data snooping:")]


@pytest.fixture(autouse=True)
def _in_the_repo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(_ROOT)


# ---- what a test set allows ----


def test_one_final_evaluation_is_allowed() -> None:
    assert _errors("split AAPL at 0.7 into train, test;\nbacktest Trend on test;") == []


def test_the_expression_form_counts_as_the_evaluation() -> None:
    source = (
        "split AAPL at 0.7 into train, test;\nlet r = backtest Trend on test;\nprint(r.sharpe);"
    )
    assert _errors(source) == []


def test_the_training_part_is_free_to_use() -> None:
    source = """
split AAPL at 0.7 into train, test;
print(mean(train.close));
for let w: Int = 5; w <= 15; w = w + 5 {
    slow = w;
    backtest Trend on train;
}
"""
    assert _snooping(source) == []


@pytest.mark.parametrize(
    "use",
    [
        "print(test);",
        "print(test.close);",
        "let t = test;",
        "print(len(test.close));",
        "print(mean(test.close));",
    ],
)
def test_reading_the_test_set_is_rejected(use: str) -> None:
    (message,) = _snooping(f"split AAPL at 0.7 into train, test;\n{use}")
    assert "'test' is a sealed test set" in message


def test_evaluating_twice_is_rejected_with_a_note_at_the_first() -> None:
    bag = _diagnostics(
        "split AAPL at 0.7 into train, test;\nbacktest Trend on test;\nbacktest Trend on test;"
    )
    errors = [d for d in bag.diagnostics if d.severity is Severity.ERROR]
    assert len(errors) == 1 and "evaluated a second time" in errors[0].message
    notes = [d for d in bag.diagnostics if d.severity is Severity.NOTE]
    assert notes[0].message == "it was evaluated here"
    assert notes[0].span.line == errors[0].span.line - 1


@pytest.mark.parametrize(
    ("wrapper", "reason"),
    [
        ("for let i: Int = 0; i < 2; i = i + 1 {{ {} }}", "inside a loop"),
        ("while slow < 0 {{ {} }}", "inside a loop"),
        ("if slow > 5 {{ {} }}", "inside an 'if'"),
        ("func f() -> Int {{ {} return 0; }}", "inside a function"),
    ],
)
def test_a_conditional_or_repeated_evaluation_is_rejected(wrapper: str, reason: str) -> None:
    source = "split AAPL at 0.7 into train, test;\n" + wrapper.format("backtest Trend on test;")
    (message,) = _snooping(source)
    assert reason in message


def test_an_evaluation_inside_a_strategy_action_is_rejected() -> None:
    source = """
split AAPL at 0.7 into train, test;
strategy Nested {
    when AAPL.close > 0.0: { backtest Trend on test; }
}
"""
    messages = _snooping(source)
    assert any("inside a strategy's action" in m for m in messages)


def test_a_strategy_without_a_price_parameter_cant_evaluate_on_it() -> None:
    (message,) = _snooping("split MSFT at 0.7 into train, test;\nbacktest Fixed on test;")
    assert "needs a strategy with a price parameter" in message


def test_bounds_on_a_test_set_are_rejected() -> None:
    (message,) = _snooping(
        "split AAPL at 0.7 into train, test;\nbacktest Trend on test from 0 to 5;"
    )
    assert "evaluated whole" in message


def test_a_test_set_in_a_portfolio_is_rejected() -> None:
    (message,) = _snooping("split AAPL at 0.7 into train, test;\nbacktest Trend on [test, MSFT];")
    assert "portfolio of test sets" in message


# ---- the split series is used up ----


@pytest.mark.parametrize(
    "use",
    [
        "print(AAPL.close);",
        "backtest Trend on AAPL;",
        "backtest Trend on [AAPL, MSFT];",
        "let x = AAPL;",
    ],
)
def test_the_split_series_cant_be_used_after_the_split(use: str) -> None:
    (message,) = _snooping(f"split AAPL at 0.7 into train, test;\n{use}")
    assert "'AAPL' is split into a training part and a test part" in message


def test_nor_before_it() -> None:
    (message,) = _snooping("print(AAPL.close);\nsplit AAPL at 0.7 into train, test;")
    assert "'AAPL' is split" in message


def test_a_local_of_the_same_name_isnt_the_split_series() -> None:
    source = """
func f(AAPL: Int) -> Int { return AAPL + 1; }
split AAPL at 0.7 into train, test;
print(f(1));
"""
    assert _snooping(source) == []


def test_a_split_goes_at_the_top_level() -> None:
    (message,) = _snooping("if slow > 0 { split AAPL at 0.7 into train, test; }")
    assert "goes at the top level" in message


# ---- walk-forward ----


def test_a_walk_forward_evaluates_each_fold_once() -> None:
    source = """
walk_forward AAPL folds 3 into train, test {
    backtest Trend on train;
    backtest Trend on test;
}
"""
    assert _errors(source) == []


def test_a_walk_forward_that_never_evaluates_is_rejected() -> None:
    (message,) = _snooping(
        "walk_forward AAPL folds 3 into train, test { backtest Trend on train; }"
    )
    assert "never evaluates on 'test'" in message


def test_a_walk_forward_sweep_over_its_test_set_is_rejected() -> None:
    source = """
walk_forward AAPL folds 3 into train, test {
    for let w: Int = 5; w <= 15; w = w + 5 { backtest Trend on test; }
}
"""
    (message,) = _snooping(source)
    assert "inside a loop" in message


# ---- the look-ahead analysis: what was chosen on the training part ----

_SWEEP = """
split AAPL at 0.7 into train, test;
let best: Float = 0.0 - 1000.0;
let chosen: Int = 10;
for let w: Int = 5; w <= 15; w = w + 5 {
    slow = w;
    let r = backtest Trend on train;
    if r.sharpe > best { best = r.sharpe; chosen = w; }
}
slow = chosen;
"""


def test_a_window_chosen_on_train_may_be_evaluated_on_test() -> None:
    assert _errors(_SWEEP + "backtest Trend on test;") == []


def test_but_trading_it_on_train_is_look_ahead() -> None:
    messages = _errors(_SWEEP + "backtest Trend on train;")
    assert len(messages) == 2  # both of Trend's clauses read `slow`
    for message in messages:
        assert message.startswith("look-ahead bias:")
        assert "in the backtest on 'train'" in message


def test_a_statistic_of_the_training_part_is_the_past_for_the_test_bars() -> None:
    source = """
split AAPL at 0.7 into train, test;
let level: Float = mean(train.close);
strategy Above(p: PriceSeries) { when p.close > level: buy(); }
backtest Above on test;
"""
    assert _errors(source) == []


def test_a_statistic_of_another_series_is_not() -> None:
    source = """
split AAPL at 0.7 into train, test;
let level: Float = mean(MSFT.close);
strategy Above(p: PriceSeries) { when p.close > level: buy(); }
backtest Above on test;
"""
    (message,) = _errors(source)
    assert "look-ahead bias" in message and "'level'" in message


def test_one_splits_training_part_is_not_the_past_for_anothers_test_set() -> None:
    source = """
split AAPL at 0.3 into early, late;
split MSFT at 0.9 into train, test;
let level: Float = mean(early.close);
let other: Float = mean(train.close);
strategy Above(p: PriceSeries) { when p.close > level + other: buy(); }
backtest Above on late;
"""
    (message,) = _errors(source)
    assert "look-ahead bias" in message


def test_a_walk_forward_choice_may_be_evaluated_on_that_folds_test() -> None:
    source = """
walk_forward AAPL folds 3 into train, test {
    let best: Float = 0.0 - 1000.0;
    let chosen: Int = 10;
    for let w: Int = 5; w <= 15; w = w + 5 {
        slow = w;
        let r = backtest Trend on train;
        if r.sharpe > best { best = r.sharpe; chosen = w; }
    }
    slow = chosen;
    backtest Trend on test;
}
"""
    assert _errors(source) == []


def test_a_parameterized_strategy_is_checked_on_every_asset() -> None:
    source = """
strategy Peek(p: PriceSeries) { when shift(p.close, -1) > p.close: buy(); }
backtest Peek on [AAPL, MSFT];
"""
    messages = _errors(source)
    assert len(messages) == 2
    assert {"on 'AAPL'" in messages[0], "on 'MSFT'" in messages[1]} == {True}


def test_a_portfolio_weight_is_a_decision() -> None:
    source = "backtest Trend on [AAPL, MSFT] weights [mean(AAPL.close) / 1000.0, 0.5];"
    (message,) = _errors(source)
    assert "this portfolio weight" in message
