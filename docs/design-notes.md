# Design notes: one stage at a time

For each stage of Allie's pipeline: what it does, one real example of
what goes in and what comes out, and the hardest bug or decision in it.
Every example below was produced by running the code in this
repository; none is written by hand. For the long version of one
program's journey, see [`how-it-works.md`](how-it-works.md); for every
stage's design decisions, [`architecture.md`](architecture.md).

```
source ─► lexer ─► parser ─► resolver ─► type checker ─► look-ahead + snooping
                                                                │
       ┌──────────── tree interpreter ◄─────────────────────────┤
       │                                                        ▼
       │                                   IR lowering ─► optimizer ─┬─► IR interpreter
       │                                                             └─► LLVM + MCJIT
       └──────► all three call one backtest engine; the audit reruns it
```

Most examples use this five-line program:

```allie
let rate: Float = 0.5 * 2;
let x: Int = 3;
if x > 2 {
    print(x * rate);
}
```

---

## 1. Lexer — `allie/lexer/`

**What it does.** Turns characters into tokens, each with its line and
column. It never stops at the first problem: it records the error and
keeps going, so one run reports every bad character in a file.

**In and out.** `allie run tiny.qs --debug-tokens`:

```
1:1 LET 'let'
1:5 IDENTIFIER 'rate'
1:9 COLON ':'
1:11 IDENTIFIER 'Float'
1:17 EQUALS '='
1:19 NUMBER '0.5'
1:23 STAR '*'
1:25 NUMBER '2'
1:26 SEMICOLON ';'
```

**The hardest decision: slang keywords, without letting them leak.**
Allie has joke spellings for its keywords (`ts` for `let`, `yeet` for
`return`). They were on for every file, which meant `ts` or `fr` could
never be a variable name, and a finance reader met `yeet` before
`return`. Now they're off unless the first line is `// allie: slang`.
All of it is one table (`keywords.py`): both spellings map to the same
token, so no later stage can tell which was written. That rule
("first line, give or take spacing") now lives in three places, the
lexer, the VS Code grammar and the docs. The grammar is generated from
the same table, and a test runs VS Code's own tokenizer on both cases.

## 2. Parser — `allie/parser/parser.py`

**What it does.** Recursive descent: one method per grammar rule.
Builds the syntax tree, with every node knowing where it came from in
the source.

**In and out.** `--debug-ast` (after type checking, so the types show):

```
LetStmt name='rate' @1:1
  type_annotation: TypeAnnotation name='Float' @1:11
  initializer: Binary operator='*' @1:23 : Float
    left: NumberLiteral value=0.5 @1:19 : Float
    right: NumberLiteral value=2 @1:25 : Int
IfStmt @3:1
  condition: Binary operator='>' @3:6 : Bool
    left: Identifier name='x' @3:4 : Int
    right: NumberLiteral value=2 @3:8 : Int
```

**The hardest bug: one mistake, two errors.** The rule is one mistake,
one error message. In 0.2, `strategy S(a: PriceSeries, b: PriceSeries)`
(two parameters, where one is allowed) gave the right error, then a
second, bogus one: "unmatched '}'". The parameter parser threw an
exception to recover, which unwound past the strategy's `{`, so the
parser later found a `}` with no partner. The fix reports the error
and carries on with the first parameter instead of throwing. A test
checks that each of eleven new mistakes gives no "unmatched" error.
Contextual words (`split`, `weights`, `folds`) also had to stay ordinary
names everywhere else: `split` only starts a statement when a name
follows it.

## 3. Resolver — `allie/semantic/resolver.py`

**What it does.** Checks that names exist where they're used, and that
`break`, `continue`, `return` and `when` are inside something they can
belong to.

**In and out.**

```allie
func f(n: Int) -> Int {
    break;
    return n;
}
```

```
error: 'break' outside a loop (2:5)
      break;
      ^^^^^
```

**The hardest bug: a `break` that pointed at the wrong loop.** A
`when` action is a callback the backtest engine calls once per bar.
Inside one, a `break` could bind to a loop around the *strategy
declaration*, a loop that isn't running when the callback is. The flag
meant to stop this was set but never read. Found by checking a claim
in the spec instead of assuming it; function bodies had the same bug.
Now the loop depth resets at every function body and `when` action.

## 4. Type checker — `allie/typechecker/`

**What it does.** Works out the type of every expression and writes it
onto the tree. The LLVM backend needs that later: `+` on Ints is a
different machine instruction from `+` on Floats.

**In and out.**

```allie
let c = [1.0, 2.0, 3.0];
let ok: Bool = c > 2.0;
```

```
TypeError: cannot assign Series<Bool> to Bool. Line 2, Column 18
  let ok: Bool = c > 2.0;
                   ^
  help: this is a whole series; reduce it (e.g. mean(s)) or pick one element with s[i]
```

**The hardest decision: one mistake, one error, again.** A type error
usually causes more: if `x` is wrong, every use of `x` is wrong too.
An expression that fails gets a special *error type* that every later
check accepts without complaint, so the user sees the real mistake
once. In 0.2, the test set got a type of its own, `TestSet`, and the
question was where to reject misusing it. The answer was not here: the
type checker treats a `TestSet` as a `PriceSeries`, so a misuse gets
through to the snooping pass, which can explain it properly (stage 6).

## 5. Look-ahead analysis — `allie/semantic/lookahead.py`

**What it does.** Proves that no trading decision can depend on a
later bar. Every value carries a record of whether it might contain
future data and where that data came in. Every decision (`when`
conditions, order sizes, backtest options) is checked.

**In and out.** `examples/cheat_demo.qs` uses tomorrow's price:

```allie
let tomorrow: Series[Float] = shift(AAPL.close, -1);
strategy Clairvoyant {
    when tomorrow crosses_above slow: buy();
```

```
error: look-ahead bias: this 'when' condition in strategy 'Clairvoyant' may contain data
from a future bar. ... (10:10)
      when tomorrow crosses_above slow: buy();
           ^^^^^^^^
  help: a positive shift looks back: shift(x, 1) is the previous bar's value
note: 'tomorrow' is given data from a future bar here (7:1)
note: the future enters here: shift by -1 gives each bar the value from 1 bar later (7:31)
```

**The hardest decision: "can't prove it's safe" means "rejected".** For
a safety check, a false alarm is a compile error you can see and fix;
a missed leak is a backtest that silently lies. So when the analysis
can't tell (a shift by a variable that might be negative), it rejects.
The hardest case in 0.2 was the most normal workflow: choose a window
by its Sharpe ratio on `train`, then trade it on `test`. That Sharpe
summarizes every training bar, so it's future data for a decision on
the training bars, but past data for the test bars. Values now also
record *what they were computed from* (split 1's training part, its
test part, anything else), and a backtest on split 1's test set ignores
leaks that come only from split 1's training part. A test checks that
a statistic from a *different* split's training part is still rejected.

## 6. Data snooping — `allie/semantic/snooping.py`

**What it does.** Keeps a `split`'s test set sealed: it can be
backtested once, unconditionally, after everything is chosen, and
nothing else.

**In and out.** `examples/snooping_demo.qs` evaluates the test set
inside a sweep:

```
error: data snooping: the test set 'test' is evaluated inside a loop. In a parameter sweep,
evaluating each candidate on the test set picks the winner by its test results, which is
what the split is there to prevent (21:5)
  help: sweep on the training part, then evaluate the one you chose, once, after the loop
note: the loop starts here (20:1)
note: 'test' is sealed here (17:1)
```

**The hardest decision: where the rules live.** They began in the type
checker, where they worked but could only say `TypeError: ...` on one
line. Snooping is the same kind of mistake as look-ahead, one level up,
so its errors should look the same: where the test set was sealed,
where the loop starts. Every rule is about *where* a name appears
(inside a loop? a second time?), so it's checked exactly, with no
guessing about values. The pass runs inside the look-ahead pass, so the
command line, the REPL, the playground and VS Code all get it at once.

## 7. IR lowering — `allie/ir/`

**What it does.** Flattens the tree into a list of simple instructions
over numbered registers, with labels and jumps for control flow.

**In and out.** The five-line program, unoptimized
(`--backend ir --no-optimize --debug-ir`):

```
LoadConst(dest='r0', value=0.5)
LoadConst(dest='r1', value=2)
BinOp(dest='r2', op='*', left='r0', right='r1')
StoreVar(name='rate', src='r2')
LoadConst(dest='r3', value=3)
StoreVar(name='x', src='r3')
LoadVar(dest='r4', name='x')
LoadConst(dest='r5', value=2)
BinOp(dest='r6', op='>', left='r4', right='r5')
JumpIfFalse(cond='r6', label='if_end_1')
LoadVar(dest='r7', name='x')
LoadVar(dest='r8', name='rate')
BinOp(dest='r9', op='*', left='r7', right='r8')
Call(dest='r10', fn_name='print', args=['r9'])
Label(name='if_end_1')
```

**The hardest decision: strategies whose conditions depend on the
asset.** A portfolio runs one strategy on several assets, so
`SMA(p.close, 20)` has to be computed again for each one. In the tree
interpreter that's a closure. In the IR, each `when` condition becomes
its own function, `__when_cond_Trend_0(p)`, called once per asset by
the backtest. The LLVM backend then compiles it like any other
function, with no special case. The order in which conditions, weights
and options are evaluated was fixed and written down, because a
function with a side effect (`print`) would otherwise show the three
backends disagreeing.

## 8. Optimizer — `allie/optimizer/`

**What it does.** Constant folding, dead-code elimination and common
subexpression elimination, each a function from IR to IR.

**In and out.** The same program, optimized:

```
main: constant_fold 15 -> 11 instructions
main: dce 11 -> 2 instructions
main: cse 2 -> 2 instructions
LoadConst(dest='r9', value=3.0)
Call(dest='r10', fn_name='print', args=['r9'])
```

Everything is known in advance, so the whole program becomes
`print(3.0)`.

**The hardest bug: removing an error.** `let x: Int = 1 / 0;` with `x`
never read: dead-code elimination deleted the unused division, so the
IR and LLVM backends finished happily while the tree interpreter, which
doesn't optimize, stopped with "division by zero". `--verify` found it
by comparing the three. A division that might raise is now never
removed: raising is something the program does, even if nobody reads
the result.

## 9. Tree interpreter — `allie/runtime/interpreter/`

**What it does.** Runs the program straight from the tree. It's the
reference the other two backends are compared against.

**In and out.** The five-line program prints `3.0`.

**The hardest decision: compile the tree to closures first.** The first
version looked at each node's type every time it ran it. Now the tree
is walked once, turning each node into a Python function that does just
that node's job, already specialized for the types the checker found.
A loop iteration went from about 4.9 µs to 0.8 µs.

## 10. IR interpreter — `allie/ir/interpreter.py`

**What it does.** Runs the IR, translated once into one small function
per instruction.

**The hardest decision: deliberately not sharing code.** The scalar
operators (`+`, `<`, ...) are written again here instead of imported
from the tree interpreter. Sharing them would be tidier, but a bug in
shared code would make both backends wrong *in the same way*, and
comparing them would never catch it. Operators on whole series are the
exception: every backend calls one numpy implementation, because the
arithmetic there is numpy's, not Allie's.

## 11. LLVM + MCJIT — `allie/codegen/`

**What it does.** Compiles the IR to machine code through LLVM and
runs it. Ints, Floats and Bools are native; anything bigger (a series,
a string) is passed around as a handle, and library calls go back to
Python through a bridge.

**In and out.** The optimized program as LLVM IR, after LLVM's own
`-O2` (the long number is a Python object's address, different every
run):

```llvm
define void @__allie_main() local_unnamed_addr {
entry:
  %.2 = tail call i64 @box_float(double 3.000000e+00)
  %.3 = tail call i64 @call_builtin_bridge(i64 4478603488, i64 %.2, i64 0, i64 0, i64 0, i64 1)
  %.4 = load i8, ptr @__allie_error, align 1
  %.5.not = icmp eq i8 %.4, 0
  br i1 %.5.not, label %common.ret, label %error_exit
```

**The hardest bug: errors that vanished.** When compiled code calls back
into Python and the Python side raises an exception, the exception
doesn't come back: ctypes prints "Exception ignored" and carries on
with a garbage value. So every bridge function catches its own error,
stores it in a "pending" slot and sets the `__allie_error` flag you can
see above. The compiled code checks the flag after each call and
returns, and Python re-raises the stored error. Division needed the
same care: dividing by zero in machine code doesn't raise, it crashes
the process, so the compiler checks the divisor first.

## 12. Backtest engine and portfolios — `allie/quant/`

**What it does.** Runs a strategy over the bars: a signal at a bar's
close fills at the next bar's open, with slippage and commission. A
portfolio does it for several assets in one account; `split` and
`walk_forward` hold data back for testing.

**In and out.** The end of `examples/split.qs`: the window chosen on
the training part, evaluated once on the test set. It lost money, and
the example reports that as it is:

```
Initial Equity                 10,000.00
Final Equity                    9,697.55
Total Return                      -3.02%
Buy & Hold                        21.23%
Sharpe                             -0.05
```

**The hardest decision: what to do when an asset has no bar.** In a
portfolio, one stock may be missing a day, or start trading later.
Using only the dates every asset shares would throw away real bars of
all the others. Filling gaps with the last price would invent trades at
prices that never existed. So the calendar is every date any asset has.
On a day an asset has no bar, its signal is false, its orders wait, and
its position is valued at its last close.

**The hardest bug.** Walk-forward joins its test periods into one
curve. The first version started that curve from fold 1's first-bar
equity, which already included the first bar's return, and then
applied that return again. A test that checks the arithmetic directly
(the final value must equal the starting cash times each fold's growth)
caught it.

## 13. The audit — `allie/semantic/audit.py`

**What it does.** Tests the look-ahead analysis by experiment. It
reruns the program with the data cut after each bar, and reports any
decision that changes when the later bars are removed. A decision that
changes was using the future.

**In and out.** `allie check --audit examples/cheat_demo.qs`:

```
look-ahead audit: FAILED -- 3 decisions changed when later bars were removed
  backtest 1 ('Clairvoyant'), bar 23 -- 'when' clause 2: true with all 60 bars, false with only the first 24
  backtest 1 ('Clairvoyant'), bar 37 -- 'when' clause 1: true with all 60 bars, false with only the first 38
  backtest 1 ('Clairvoyant'), bar 37 -- orders placed: target 1 with all 60 bars, none with only the first 38
```

**The hardest decision: checking the checker.** A static analysis can
claim to be sound and still have holes. The audit makes the claim
testable: a fuzz test generates honest and cheating programs, and every
program the analysis accepts must pass the audit. In 0.2, programs load
several files with different calendars, so cutting "after bar 100"
meant different dates in each file. The audit now cuts every file at
the same *date*.

## Across the stages: one definition of "where the error is"

`allie/findings.py` runs stages 1–6 and returns what they find as data;
`allie check --json` prints it. The command line's text, the
playground's underlines and the VS Code extension's squiggles all come
from the same passes, and a test checks that the JSON and the text
report the same errors at the same places on every example.
