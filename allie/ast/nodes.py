"""AST node definitions.

Nodes are plain dataclasses. Every expression has a mutable
`inferred_type` field: the type checker fills it in, and every later
pass -- the look-ahead analysis, IR lowering, the tree-walking
interpreter -- reads it rather than re-deriving types.

Every node carries a SourceSpan for diagnostics. `Expr`/`Stmt` are bare
marker base classes (not dataclasses themselves) so subclasses can freely
mix required and defaulted fields without dataclass field-ordering
constraints.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from allie.errors import SourceSpan

# inferred_type is typed Any (not allie.typechecker.types.Type) to avoid
# a circular import -- the typechecker imports these node classes, so
# these node classes can't import the typechecker back.


class Expr:
    """Marker base for expression nodes -- see docs/grammar.md. The bare
    `span`/`inferred_type` annotations (no defaults, not dataclass fields
    here) exist only so mypy knows every subclass has them; each concrete
    subclass still declares its own fields for real."""

    span: SourceSpan
    inferred_type: Any


class Stmt:
    """Marker base for statement nodes -- see docs/grammar.md. See Expr's
    docstring for why `span` is declared here without making Stmt itself
    a dataclass."""

    span: SourceSpan


@dataclass(kw_only=True)
class TypeAnnotation:
    """Surface-syntax type, e.g. `Int` or `Series[Float]` (grammar's
    `type` production). Kept separate from the resolved
    allie.typechecker.types.Type so the parser doesn't need to import the
    typechecker."""

    name: str
    span: SourceSpan
    type_arg: TypeAnnotation | None = None


# ---- Expressions ----


@dataclass(kw_only=True)
class NumberLiteral(Expr):
    span: SourceSpan
    value: int | float
    inferred_type: Any = field(default=None, repr=False, compare=False)


@dataclass(kw_only=True)
class StringLiteral(Expr):
    span: SourceSpan
    value: str
    inferred_type: Any = field(default=None, repr=False, compare=False)


@dataclass(kw_only=True)
class BoolLiteral(Expr):
    span: SourceSpan
    value: bool
    inferred_type: Any = field(default=None, repr=False, compare=False)


@dataclass(kw_only=True)
class Identifier(Expr):
    span: SourceSpan
    name: str
    inferred_type: Any = field(default=None, repr=False, compare=False)


@dataclass(kw_only=True)
class Assignment(Expr):
    span: SourceSpan
    name: str
    value: Expr
    inferred_type: Any = field(default=None, repr=False, compare=False)


@dataclass(kw_only=True)
class Unary(Expr):
    span: SourceSpan
    operator: str
    operand: Expr
    inferred_type: Any = field(default=None, repr=False, compare=False)


@dataclass(kw_only=True)
class Binary(Expr):
    span: SourceSpan
    operator: str
    left: Expr
    right: Expr
    inferred_type: Any = field(default=None, repr=False, compare=False)


@dataclass(kw_only=True)
class Logical(Expr):
    """`and`/`or` -- kept distinct from Binary so the interpreter/checker
    can special-case short-circuiting without inspecting `operator`."""

    span: SourceSpan
    operator: str
    left: Expr
    right: Expr
    inferred_type: Any = field(default=None, repr=False, compare=False)


@dataclass(kw_only=True)
class Call(Expr):
    span: SourceSpan
    callee: Expr
    arguments: list[Expr]
    inferred_type: Any = field(default=None, repr=False, compare=False)


@dataclass(kw_only=True)
class FieldAccess(Expr):
    """`a.b` -- the grammar's `call → primary (... | "." IDENTIFIER)*`
    alternative that isn't a call. No dedicated grammar production name
    was given for this, so it gets its own node rather than overloading
    Call."""

    span: SourceSpan
    obj: Expr
    name: str
    inferred_type: Any = field(default=None, repr=False, compare=False)


@dataclass(kw_only=True)
class Index(Expr):
    """`obj[index]` -- reads one element of a series. Read-only: series
    are immutable values, so there is no element assignment. `span` is
    the `[` token."""

    span: SourceSpan
    obj: Expr
    index: Expr
    inferred_type: Any = field(default=None, repr=False, compare=False)


@dataclass(kw_only=True)
class BacktestOption:
    """`slippage: 0.001` in a backtest's `with` clause. The value is any
    expression of the option's type (allie.quant.backtest_engine.OPTIONS)."""

    span: SourceSpan
    name: str
    value: Expr


# The end bar of a backtest written without `from ... to ...`: past any
# real data, so the engine's clamp to the bars there are makes it "every
# bar". Fits a 64-bit Int on every backend.
ALL_BARS = 2**62


@dataclass(kw_only=True)
class Portfolio:
    """`on [AAPL, MSFT] weights equal rebalance monthly`: the assets of a
    portfolio backtest (allie/quant/portfolio.py). `weights` is None for
    `weights equal`, the default."""

    span: SourceSpan
    symbols: list[str]
    weights: list[Expr] | None = None
    rebalance: str = "never"


@dataclass(kw_only=True)
class Backtest(Expr):
    """`backtest S on SYMBOL from N to M` used as a value: it runs the
    backtest and evaluates to its result (`r.sharpe`, `r.returns`, ...)
    instead of printing the results table, which the statement form
    does. Fields as in BacktestStmt."""

    span: SourceSpan
    strategy_name: str
    symbol: str
    start: Expr
    end: Expr
    options: list[BacktestOption] = field(default_factory=list)
    portfolio: Portfolio | None = None
    bounds_given: bool = True
    inferred_type: Any = field(default=None, repr=False, compare=False)


@dataclass(kw_only=True)
class Widen(Expr):
    """An implicit Int -> Float conversion. Never written in source: the
    type checker wraps an Int expression in one wherever it lands in a
    Float slot (an annotated `let`, an assignment, an argument, a
    `return`), so every backend performs the conversion at the same
    place instead of each guessing where widening happens."""

    span: SourceSpan
    operand: Expr
    inferred_type: Any = field(default=None, repr=False, compare=False)


@dataclass(kw_only=True)
class ArrayLiteral(Expr):
    span: SourceSpan
    elements: list[Expr]
    inferred_type: Any = field(default=None, repr=False, compare=False)


# ---- Statements ----


@dataclass(kw_only=True)
class Param:
    name: str
    type_annotation: TypeAnnotation | None
    span: SourceSpan


@dataclass(kw_only=True)
class LetStmt(Stmt):
    span: SourceSpan
    name: str
    type_annotation: TypeAnnotation | None
    initializer: Expr


@dataclass(kw_only=True)
class Block(Stmt):
    span: SourceSpan
    statements: list[Stmt]


@dataclass(kw_only=True)
class FuncDecl(Stmt):
    span: SourceSpan
    name: str
    params: list[Param]
    return_type: TypeAnnotation | None
    body: Block


@dataclass(kw_only=True)
class IfStmt(Stmt):
    span: SourceSpan
    condition: Expr
    then_branch: Stmt
    else_branch: Stmt | None


@dataclass(kw_only=True)
class WhileStmt(Stmt):
    span: SourceSpan
    condition: Expr
    body: Stmt


@dataclass(kw_only=True)
class ForStmt(Stmt):
    span: SourceSpan
    initializer: LetStmt
    condition: Expr
    increment: Expr
    body: Stmt


@dataclass(kw_only=True)
class BreakStmt(Stmt):
    span: SourceSpan


@dataclass(kw_only=True)
class ContinueStmt(Stmt):
    span: SourceSpan


@dataclass(kw_only=True)
class ReturnStmt(Stmt):
    span: SourceSpan
    value: Expr | None


@dataclass(kw_only=True)
class ImportStmt(Stmt):
    span: SourceSpan
    path: str


@dataclass(kw_only=True)
class WhenClause:
    """`when <condition>: <action>`. The condition is any Series<Bool>
    expression -- `fast crosses_above slow`, `rsi < 30.0`, or a
    combination with `and`/`or` -- and the action runs at every bar
    where it is true."""

    span: SourceSpan
    condition: Expr
    body: Stmt


@dataclass(kw_only=True)
class StrategyDecl(Stmt):
    """`strategy S { ... }`, or `strategy S(p: PriceSeries) { ... }`, whose
    conditions are computed for each series it's backtested on, with `p`
    bound to that series -- what a portfolio or a test set needs."""

    span: SourceSpan
    name: str
    when_clauses: list[WhenClause]
    param: Param | None = None


@dataclass(kw_only=True)
class BacktestStmt(Stmt):
    """`backtest S on SYMBOL from N to M;`. The bounds are Int
    expressions -- `from 0 to split`, `from split to len(c)`. Without
    them (`bounds_given` false) the parser writes `from 0 to ALL_BARS`:
    every bar. A portfolio backtest has `portfolio` set and no `symbol`."""

    span: SourceSpan
    strategy_name: str
    symbol: str
    start: Expr
    end: Expr
    options: list[BacktestOption] = field(default_factory=list)
    portfolio: Portfolio | None = None
    bounds_given: bool = True


@dataclass(kw_only=True)
class SplitStmt(Stmt):
    """`split AAPL at 0.7 into train, test;` (allie/quant/splits.py)."""

    span: SourceSpan
    source: Expr
    at: Expr
    train: str
    test: str


@dataclass(kw_only=True)
class WalkForwardStmt(Stmt):
    """`walk_forward AAPL folds 4 into train, test { ... }`: the body runs
    once per fold, with that fold's `train` and `test`."""

    span: SourceSpan
    source: Expr
    folds: Expr
    train: str
    test: str
    body: Block


@dataclass(kw_only=True)
class ExprStmt(Stmt):
    span: SourceSpan
    expression: Expr


@dataclass(kw_only=True)
class Program:
    statements: list[Stmt]
