"""Every static check's findings, as data rather than text.

`allie check` prints errors for a person; `allie check --json` prints
these for a program -- an editor, CI, the browser playground. Both run
the same passes in the same order, stopping where `allie check` stops:

1. lexing -- a bad token usually causes the parse errors after it, so
   lex errors alone are reported;
2. parsing, then the resolver (names and scopes);
3. type checking;
4. the look-ahead analysis, with the data-snooping rules inside it.

A finding is one error (or warning) with where it is, a `kind` saying
which pass found it, the hint the CLI prints after `help:`, and the
notes that follow it (`related`) -- where a tainted value was set, where
a test set was sealed. Positions are 1-based lines and columns, as the
CLI prints them, with a length in characters.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import allie.stdlib as stdlib
from allie.errors import Diagnostic, DiagnosticBag, Severity
from allie.lexer.lexer import Lexer
from allie.parser.parser import Parser
from allie.semantic.lookahead import check_lookahead
from allie.semantic.resolver import Resolver
from allie.typechecker.checker import TypeChecker
from allie.typechecker.errors import QSTypeError

# The JSON's shape; bumped if a field changes meaning or goes away.
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class Related:
    """A note attached to a finding: another place in the program."""

    message: str
    line: int
    column: int
    length: int


@dataclass(frozen=True)
class Finding:
    severity: str  # "error" or "warning"
    kind: str  # "lexical", "syntax", "scope", "type", "look-ahead" or "data-snooping"
    message: str
    line: int
    column: int
    length: int
    hint: str | None = None
    related: tuple[Related, ...] = field(default=())

    def to_json(self) -> dict[str, object]:
        return {
            "severity": self.severity,
            "kind": self.kind,
            "message": self.message,
            "line": self.line,
            "column": self.column,
            "length": self.length,
            "hint": self.hint,
            "related": [vars(note) for note in self.related],
        }


def check(source: str, *, slang: bool = False) -> list[Finding]:
    """The findings of every static pass over `source`, in order; empty
    if the program is ready to run."""
    lexer = Lexer(source, slang=slang)
    tokens = lexer.scan_tokens()
    if lexer.errors:
        return [
            Finding("error", "lexical", e.message, e.line, e.column, e.length, e.hint)
            for e in lexer.errors
        ]
    diagnostics = DiagnosticBag()
    program = Parser(tokens, diagnostics).parse()
    if diagnostics.has_errors():
        return _from_bag(diagnostics, "syntax")
    Resolver(diagnostics).resolve(program)
    if diagnostics.has_errors():
        return _from_bag(diagnostics, "scope")
    checker = TypeChecker()
    for name, signature in stdlib.builtin_function_types().items():
        checker.env.define(name, signature)
    try:
        checker.check(program)
    except QSTypeError:
        return [
            Finding("error", "type", e.message, e.line, e.column, e.length, e.hint)
            for e in checker.errors
        ]
    return _from_bag(check_lookahead(program), "look-ahead")


_KINDS_BY_PREFIX = {"look-ahead bias: ": "look-ahead", "data snooping: ": "data-snooping"}


def _from_bag(bag: DiagnosticBag, kind: str) -> list[Finding]:
    """Errors and warnings, each with the notes that follow it."""
    findings: list[Finding] = []
    for diagnostic in bag.diagnostics:
        if diagnostic.severity is Severity.NOTE:
            if findings:
                last = findings[-1]
                findings[-1] = Finding(
                    last.severity,
                    last.kind,
                    last.message,
                    last.line,
                    last.column,
                    last.length,
                    last.hint,
                    (*last.related, _related(diagnostic)),
                )
            continue
        findings.append(_finding(diagnostic, kind))
    return findings


def _finding(diagnostic: Diagnostic, kind: str) -> Finding:
    for prefix, specific in _KINDS_BY_PREFIX.items():
        if diagnostic.message.startswith(prefix):
            kind = specific
    span = diagnostic.span
    return Finding(
        "error" if diagnostic.severity is Severity.ERROR else "warning",
        kind,
        diagnostic.message,
        span.line,
        span.column,
        max(span.length, 1),
        diagnostic.hint,
    )


def _related(note: Diagnostic) -> Related:
    span = note.span
    return Related(note.message, span.line, span.column, max(span.length, 1))


__all__ = ["SCHEMA_VERSION", "Finding", "Related", "check"]
