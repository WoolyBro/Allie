"""Data snooping, as a compile error: the rules that keep a test set
sealed.

    split AAPL at 0.7 into train, test;

Look-ahead bias is a decision at bar t that saw bar t+1. Data snooping
is its cousin one level up: a *choice* -- which strategy, which window
-- made by looking at the data it will be judged on. Evaluate twenty
candidates on the test set, keep the best, and the test set has become
a training set; its result is no longer an estimate of anything. So a
test set allows exactly one thing:

1. **It can only be backtested.** Any other use -- `test.close`, `len`
   of it, passing it to a function, `let t = test` -- reads its bars.
2. **Once.** A second evaluation chooses between the two by their test
   results.
3. **Unconditionally, after everything is chosen**: not inside a loop
   (a sweep that evaluates each candidate on it picks the winner by
   test results), an `if`, a function (callable any number of times) or
   a strategy's action.
4. **With a strategy that has a price parameter**, so its conditions are
   computed for the test bars, and with no `from ... to`: the test set
   is evaluated whole.

And the series that was split is used up, before the split and after
it: `AAPL.close` anywhere would read the test bars by another name. A
split goes at the top level, so there is one of it. `walk_forward`
follows the same rules, for each fold's `test` (allie/quant/splits.py),
and its body must evaluate on it exactly once.

These are syntactic rules about *where* a name appears, so they are
checked exactly, with no flow analysis. What they can't see: the same
file loaded a second time under another name, or a human rerunning the
program after looking at the result -- no compiler can. Runs inside the
look-ahead analysis (allie/semantic/lookahead.py), so everywhere that
runs, this does; errors use its style, with notes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from allie.ast.nodes import (
    ArrayLiteral,
    Assignment,
    Backtest,
    BacktestStmt,
    Binary,
    Block,
    BreakStmt,
    Call,
    ContinueStmt,
    Expr,
    ExprStmt,
    FieldAccess,
    ForStmt,
    FuncDecl,
    Identifier,
    IfStmt,
    ImportStmt,
    Index,
    LetStmt,
    Logical,
    Program,
    ReturnStmt,
    SplitStmt,
    Stmt,
    StrategyDecl,
    Unary,
    WalkForwardStmt,
    WhileStmt,
    Widen,
)
from allie.errors import DiagnosticBag, SourceSpan

_PREFIX = "data snooping: "

# Why a final evaluation can't sit inside each construct.
_PLACES = {
    "loop": (
        "inside a loop. In a parameter sweep, evaluating each candidate on the test set "
        "picks the winner by its test results, which is what the split is there to prevent",
        "sweep on the training part, then evaluate the one you chose, once, after the loop",
    ),
    "if": (
        "inside an 'if', so whether it runs could depend on what has been seen",
        "evaluate unconditionally, once, after everything is chosen",
    ),
    "function": (
        "inside a function, which can be called any number of times",
        "evaluate at the top level, once, after everything is chosen",
    ),
    "strategy": (
        "inside a strategy's action, which runs on every bar",
        "evaluate at the top level, once, after everything is chosen",
    ),
}


@dataclass
class _Sealed:
    """A test set: where it was made, how many constructs enclosed that
    point, and where it was evaluated, once it has been."""

    made: SourceSpan
    depth: int
    evaluated: SourceSpan | None = None


@dataclass
class _Scope:
    names: dict[str, _Sealed | None] = field(default_factory=dict)  # None: an ordinary name


class SnoopingCheck:
    def __init__(self) -> None:
        self.diagnostics = DiagnosticBag()
        self._scopes: list[_Scope] = [_Scope()]
        self._control: list[tuple[str, SourceSpan]] = []
        self._strategies: dict[str, StrategyDecl] = {}
        self._consumed: dict[str, SourceSpan] = {}  # name -> the split that used it up
        self._allowed: Expr | None = None  # the split's own source

    def check(self, program: Program, diagnostics: DiagnosticBag) -> None:
        """Checks `program`, reporting into `diagnostics`. State carries
        over between calls, for the REPL's one-submission-at-a-time."""
        self.diagnostics = diagnostics
        for stmt in program.statements:
            if isinstance(stmt, (SplitStmt, WalkForwardStmt)) and isinstance(
                stmt.source, Identifier
            ):
                # Known up front, so a use *before* the split is caught too.
                self._consumed.setdefault(stmt.source.name, stmt.span)
        self._statements(program.statements)

    # ---- scopes ----

    def _declare(self, name: str, sealed: _Sealed | None = None) -> None:
        self._scopes[-1].names[name] = sealed

    def _lookup(self, name: str) -> tuple[_Sealed | None, int] | None:
        """The binding, and the depth of the scope holding it (0: the module)."""
        for depth in range(len(self._scopes) - 1, -1, -1):
            if name in self._scopes[depth].names:
                return self._scopes[depth].names[name], depth
        return None

    def _push(self) -> None:
        self._scopes.append(_Scope())

    def _pop(self) -> None:
        self._scopes.pop()

    # ---- statements ----

    def _statements(self, statements: list[Stmt]) -> None:
        for stmt in statements:
            self._stmt(stmt)

    def _stmt(self, stmt: Stmt) -> None:
        if isinstance(stmt, LetStmt):
            self._expr(stmt.initializer)
            self._declare(stmt.name)
        elif isinstance(stmt, ExprStmt):
            self._expr(stmt.expression)
        elif isinstance(stmt, Block):
            self._push()
            self._statements(stmt.statements)
            self._pop()
        elif isinstance(stmt, IfStmt):
            self._expr(stmt.condition)
            self._control.append(("if", stmt.span))
            self._stmt(stmt.then_branch)
            if stmt.else_branch is not None:
                self._stmt(stmt.else_branch)
            self._control.pop()
        elif isinstance(stmt, WhileStmt):
            self._expr(stmt.condition)
            self._control.append(("loop", stmt.span))
            self._stmt(stmt.body)
            self._control.pop()
        elif isinstance(stmt, ForStmt):
            self._push()
            self._stmt(stmt.initializer)
            self._expr(stmt.condition)
            self._expr(stmt.increment)
            self._control.append(("loop", stmt.span))
            self._stmt(stmt.body)
            self._control.pop()
            self._pop()
        elif isinstance(stmt, FuncDecl):
            self._declare(stmt.name)
            self._push()
            for param in stmt.params:
                self._declare(param.name)
            self._control.append(("function", stmt.span))
            self._statements(stmt.body.statements)
            self._control.pop()
            self._pop()
        elif isinstance(stmt, ReturnStmt):
            if stmt.value is not None:
                self._expr(stmt.value)
        elif isinstance(stmt, StrategyDecl):
            self._strategy(stmt)
        elif isinstance(stmt, BacktestStmt):
            self._backtest(stmt)
        elif isinstance(stmt, SplitStmt):
            self._split(stmt, "split")
            self._expr(stmt.at)
            self._declare(stmt.train)
            self._declare(stmt.test, _Sealed(stmt.span, len(self._control)))
        elif isinstance(stmt, WalkForwardStmt):
            self._walk_forward(stmt)
        elif isinstance(stmt, (BreakStmt, ContinueStmt, ImportStmt)):
            pass
        else:  # pragma: no cover - every statement is handled above
            raise TypeError(f"snooping check: unhandled statement {type(stmt).__name__}")

    def _strategy(self, stmt: StrategyDecl) -> None:
        self._declare(stmt.name)
        self._strategies[stmt.name] = stmt
        for clause in stmt.when_clauses:
            self._push()
            if stmt.param is not None:
                self._declare(stmt.param.name)
            self._expr(clause.condition)
            self._pop()
            self._control.append(("strategy", stmt.span))
            self._stmt(clause.body)
            self._control.pop()

    def _split(self, stmt: SplitStmt | WalkForwardStmt, keyword: str) -> None:
        if len(self._scopes) > 1 or self._control:
            self._error(
                f"'{keyword}' goes at the top level of the program, outside any block",
                stmt.span,
                hint="a split is made once, before anything is chosen",
            )
        self._allowed = stmt.source
        self._expr(stmt.source)
        self._allowed = None

    def _walk_forward(self, stmt: WalkForwardStmt) -> None:
        self._split(stmt, "walk_forward")
        self._expr(stmt.folds)
        self._push()
        self._declare(stmt.train)
        sealed = _Sealed(stmt.span, len(self._control))
        self._declare(stmt.test, sealed)
        self._statements(stmt.body.statements)
        self._pop()
        if sealed.evaluated is None:
            self._error(
                f"the walk-forward never evaluates on '{stmt.test}': each fold needs exactly "
                "one backtest on it",
                stmt.span,
                hint=f"end the body with: backtest Chosen on {stmt.test};",
            )

    # ---- backtests ----

    def _backtest(self, node: BacktestStmt | Backtest) -> None:
        for part in (node.start, node.end, *(option.value for option in node.options)):
            self._expr(part)
        if node.portfolio is not None:
            for weight in node.portfolio.weights or []:
                self._expr(weight)
            for name in node.portfolio.symbols:
                found = self._lookup(name)
                if found is not None and found[0] is not None:
                    self._error(
                        f"'{name}' is a test set, and a portfolio of test sets isn't supported yet",
                        node.portfolio.span,
                        hint=f"evaluate a test set on its own: backtest S on {name};",
                    )
                else:
                    self._check_not_consumed(name, node.portfolio.span)
            return
        found = self._lookup(node.symbol)
        if found is not None and found[0] is not None:
            self._evaluate(node, found[0])
        else:
            self._check_not_consumed(node.symbol, node.span)

    def _evaluate(self, node: BacktestStmt | Backtest, sealed: _Sealed) -> None:
        name = node.symbol
        strategy = self._strategies.get(node.strategy_name)
        if strategy is not None and strategy.param is None:
            self._error(
                f"evaluating on the test set needs a strategy with a price parameter, so its "
                f"conditions are computed for the test bars; '{node.strategy_name}' has none",
                node.span,
                hint=f"strategy {node.strategy_name}(p: PriceSeries) "
                "{ when SMA(p.close, 20) ... }",
                notes=[(f"'{node.strategy_name}' is declared here", strategy.span)],
            )
        if node.bounds_given:
            self._error(
                "the test set is evaluated whole, so a backtest on it takes no 'from ... to'",
                node.start.span,
                hint=f"backtest {node.strategy_name} on {name};",
            )
        if sealed.evaluated is not None:
            self._error(
                f"the test set '{name}' is evaluated a second time; evaluating it twice means "
                "choosing between the two by their test results",
                node.span,
                hint="choose on the training part; evaluate on the test set once",
                notes=[("it was evaluated here", sealed.evaluated)],
            )
            return
        sealed.evaluated = node.span
        if len(self._control) > sealed.depth:
            place, where = self._control[-1]
            reason, hint = _PLACES[place]
            self._error(
                f"the test set '{name}' is evaluated {reason}",
                node.span,
                hint=hint,
                notes=[
                    (f"the {'strategy' if place == 'strategy' else place} starts here", where),
                    (f"'{name}' is sealed here", sealed.made),
                ],
            )

    def _check_not_consumed(self, name: str, span: SourceSpan) -> None:
        found = self._lookup(name)
        if found is None or found[1] != 0 or name not in self._consumed:
            return
        self._error(
            f"'{name}' is split into a training part and a test part, so it can't be used "
            "anywhere else: through it, the test bars could be read",
            span,
            hint="use the training part for everything before the final evaluation",
            notes=[(f"'{name}' is split here", self._consumed[name])],
        )

    # ---- expressions ----

    def _expr(self, expr: Expr) -> None:
        if isinstance(expr, Identifier):
            found = self._lookup(expr.name)
            if found is not None and found[0] is not None:
                self._error(
                    f"'{expr.name}' is a sealed test set: it can only be backtested, once, "
                    "after everything is chosen",
                    expr.span,
                    hint=f"explore and fit on the training part; then: backtest S on {expr.name};",
                    notes=[(f"'{expr.name}' is sealed here", found[0].made)],
                )
            elif expr is not self._allowed:
                self._check_not_consumed(expr.name, expr.span)
        elif isinstance(expr, Assignment):
            self._expr(expr.value)
            found = self._lookup(expr.name)
            if found is not None and found[0] is not None:
                self._error(f"cannot assign to the test set '{expr.name}'", expr.span)
            else:
                self._check_not_consumed(expr.name, expr.span)
        elif isinstance(expr, (Binary, Logical)):
            self._expr(expr.left)
            self._expr(expr.right)
        elif isinstance(expr, (Unary, Widen)):
            self._expr(expr.operand)
        elif isinstance(expr, Call):
            if not isinstance(expr.callee, Identifier):
                self._expr(expr.callee)
            for argument in expr.arguments:
                self._expr(argument)
        elif isinstance(expr, FieldAccess):
            self._expr(expr.obj)
        elif isinstance(expr, Index):
            self._expr(expr.obj)
            self._expr(expr.index)
        elif isinstance(expr, ArrayLiteral):
            for element in expr.elements:
                self._expr(element)
        elif isinstance(expr, Backtest):
            self._backtest(expr)

    # ---- reporting ----

    def _error(
        self,
        message: str,
        span: SourceSpan,
        *,
        hint: str | None = None,
        notes: list[tuple[str, SourceSpan]] | None = None,
    ) -> None:
        self.diagnostics.error(_PREFIX + message, span, hint=hint)
        for text, where in notes or []:
            self.diagnostics.note(text, where)


__all__ = ["SnoopingCheck"]
