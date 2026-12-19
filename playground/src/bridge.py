"""The playground's Python side. It runs in the browser, inside Pyodide,
and is tested in CPython (tests/unit/test_playground.py).

`run(source, command, backend)` does what the command line does --
`allie run FILE --backend BACKEND`, `allie check FILE` or
`allie check --audit FILE` -- through the same `allie.cli.main`, so the
browser shows exactly the text a terminal would. It also returns what a
terminal can't show: where each diagnostic is (for underlines in the
editor), and each backtest's equity curve (for the chart).

Nothing here imports allie.codegen: the LLVM backend needs llvmlite,
which doesn't run in a browser, so the playground offers the two
interpreters only.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import re
from pathlib import Path

from allie import findings
from allie.cli import main
from allie.quant.backtest_engine import BacktestRecord, observe_backtests

PROGRAM = Path("program.qs")
_COMMANDS = {
    "run": lambda path, backend: ["run", path, "--backend", backend],
    "check": lambda path, backend: ["check", path],
    "audit": lambda path, backend: ["check", "--audit", path],
}


def run(source: str, command: str = "run", backend: str = "tree") -> str:
    """Runs one command on `source`. Returns JSON: the exit code, the
    stdout and stderr a terminal would show, the marks for the editor,
    and every backtest's equity curve."""
    PROGRAM.write_text(source, encoding="utf-8")
    out, err = io.StringIO(), io.StringIO()
    with (
        observe_backtests() as records,
        contextlib.redirect_stdout(out),
        contextlib.redirect_stderr(err),
    ):
        code = main(_COMMANDS[command](str(PROGRAM), backend))
    stderr = err.getvalue()
    return json.dumps(
        {
            "exit": code,
            "stdout": out.getvalue(),
            "stderr": stderr,
            "marks": marks(source) or runtime_marks(stderr),
            # An audit reruns the program once per bar; only its first
            # run is the program as written.
            "backtests": [_summary(r) for r in records[: _first_run(records, command)]],
        }
    )


def _mark(line: int, column: int, length: int, message: str, severity: str) -> dict[str, object]:
    return {
        "line": line,
        "column": column,
        "length": max(length, 1),
        "message": message,
        "severity": severity,
    }


def marks(source: str) -> list[dict[str, object]]:
    """Where the static checks object -- the findings `allie check
    --json` reports (allie/findings.py), each error followed by its notes."""
    found: list[dict[str, object]] = []
    for finding in findings.check(source):
        severity = "error" if finding.severity == "error" else "warning"
        found.append(_mark(finding.line, finding.column, finding.length, finding.message, severity))
        found += [_mark(n.line, n.column, n.length, n.message, "info") for n in finding.related]
    return found


_RUNTIME_POSITION = re.compile(r"Line (\d+), Column (\d+)")


def runtime_marks(stderr: str) -> list[dict[str, object]]:
    """A runtime error, which only the run's output knows about: its
    position, and the caret under it for the length."""
    lines = stderr.splitlines()
    for i, line in enumerate(lines):
        found = _RUNTIME_POSITION.search(line)
        if found:
            carets = next((ln.count("^") for ln in lines[i + 1 : i + 4] if "^" in ln), 1)
            message = line[: found.start()].rstrip(". ")
            return [_mark(int(found[1]), int(found[2]), carets, message, "error")]
    return []


def _first_run(records: list[BacktestRecord], command: str) -> int:
    if command != "audit" or not records:
        return len(records)
    # The full run comes first; the shorter reruns follow it.
    first_length = len(records[0].result.equity_curve)
    cut = next(
        (i for i, r in enumerate(records) if len(r.result.equity_curve) < first_length),
        len(records),
    )
    return cut


def _finite(value: float) -> float | None:
    """JSON has no NaN or infinity; a missing number is null."""
    return value if math.isfinite(value) else None


def _summary(record: BacktestRecord) -> dict[str, object]:
    result, metrics = record.result, record.result.metrics
    return {
        "strategy": record.strategy_name,
        "symbol": record.symbol,
        "period": list(result.period) if result.period else None,
        "equity": [_finite(round(value, 2)) for value in result.equity_curve],
        "sharpe": _finite(metrics.sharpe),
        "total_return": _finite(metrics.total_return),
        "max_drawdown": _finite(metrics.max_drawdown),
        "trades": metrics.num_trades,
    }
