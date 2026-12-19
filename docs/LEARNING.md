# Learning notes

One section per round of changes: what changed, why, the main design
decision and the alternative that was turned down, and three questions a
sharp interviewer might ask, with answers in plain English. The point is
that every part of Allie can be explained at a whiteboard without notes.

---

## Phase 1: first impression

### What changed

- **Slang keywords became opt-in.** `ts` (for `let`), `lowkey` (for `if`)
  and the rest used to be keywords in every file. Now they are keywords
  only in a file whose first line is `// allie: slang`, or when you run
  with `--slang`. Everywhere else they are ordinary names, so
  `let fr = 1;` works.
- **A friendly error for the mix-up.** If slang is off and you write
  `ts x: Int = 1;`, the parser sees the name `ts` followed by a stray `x`.
  Instead of a puzzling "expected `;`", the error adds: *'ts' is slang
  for 'let', and slang is off: write 'let', or make `// allie: slang`
  the first line of the file*.
- **The README now opens for everyone**, with an analogy and a recording
  of Allie catching a cheating strategy, before the technical part.
- **The recording is generated, not hand-made**: `scripts/record_demo.py`
  runs the real command and writes an asciinema file and an animated SVG
  from its real output. A test regenerates it and fails if the committed
  copy is stale.
- A `CHANGELOG.md`, and the stale `cd Lang` in the README fixed.

### Why

The joke keywords were fun but cost credibility with exactly the readers
a finance language wants: someone meeting `yeet` before `return` decides
the project isn't serious. They also took useful names away from
everyone (`be`, `fr`). Making them opt-in keeps the joke for people who
want it and removes the cost for everyone else.

The README was written for compiler people. A university reader or a
quant who isn't a programmer needs to understand in one screen what
Allie is for and why it's different — hence the analogy and the
recording.

### The key decision, and the alternative

**Decision: keep one keyword table, and build two dictionaries from it.**
Each row of `KEYWORDS` in `allie/lexer/keywords.py` is
`(token, canonical spelling, slang spelling)`. From it come
`CANONICAL_KEYWORDS` (just `let`, `if`, ...) and `KEYWORD_ALIASES` (both
spellings). The lexer picks one of the two when it starts and then does
exactly one dictionary lookup per word, the same as before.

**Rejected: a check in the parser** ("if slang is off and this keyword
token was spelled `ts`, report an error"). That would mean the slang
spelling travels past the lexer, so the parser would have to know about
it — the very thing the original design avoided. With the two-dictionary
approach, the parser never learns that slang exists; with slang off, `ts`
is simply an identifier.

**Also rejected: an external screen recorder** (vhs, asciinema) for the
README. They would need installing on every machine that regenerates the
recording, and a hand-made GIF can drift away from what the program
really prints. A 200-line script that uses only the standard library,
plus a test that compares its output with the committed files, keeps the
recording honest forever.

### Questions an interviewer might ask

**1. "Why is the pragma only allowed on the first line?"**

So that you can tell what language a file is written in by looking at
its top, and so the lexer can decide before it reads a single word. If
the pragma could appear anywhere, words before it would be read one way
and words after it another — the same file would mean two different
things. One fixed place keeps it simple: the first line, give or take
spacing (`//   allie: slang` also works).

**2. "Doesn't the hint for slang words slow the parser down?"**

No. The hint is only computed when there's already an error, and then it
looks at two tokens (the one at the error and the one before it) and
does one dictionary lookup each. A program with no errors never runs
that code. It's the same idea as a spell-checker that only makes
suggestions for words it has already marked as wrong.

**3. "How do you know turning slang off didn't break anything?"**

Three kinds of tests. The old tests, which prove slang and canonical
programs give byte-identical results on all three backends, still run,
now with slang switched on. New tests check the other direction: with
slang off, every slang word is an ordinary name and every canonical
keyword is still a keyword. And the whole suite — over 1,300 tests —
passes, including the example programs, none of which needed slang.

---

## Phase 2: a case study on real data

### What changed

- **`scripts/fetch_data.py`** puts daily prices for ten large US stocks
  in `data/` (never committed) and checks every file: dates in order and
  not repeated, prices above zero, highs above lows, long gaps, missing
  values, and one-day moves that look like an unadjusted stock split.
  It can import CSVs you downloaded yourself, or download a public
  dataset of S&P 500 stocks from 2013 to 2018.
- **`load()` uses adjusted prices when a file has them.** If there's an
  "Adj Close" column, every price that day is scaled by adjusted close ÷
  close, so a 4-for-1 split no longer looks like a 75% crash.
- **`docs/case-study.md`**, rebuilt by `make case-study`, shows on real
  data what the README claims: two common pandas bugs (deciding at a
  close and earning that same day's return; a centred moving average),
  the same strategy rejected by Allie, and a sweep of 160 backtests
  judged with the deflated Sharpe ratio.

### Why

"Allie catches look-ahead bias" is easy to say and hard to believe
until you see what the bug does to a real backtest. On ten real stocks,
the same-bar bug turns an honest Sharpe ratio of 0.47 into 3.70 — and
the honest rule turns out to be *worse* than just holding the stocks
(0.85). That one table is more convincing than any paragraph.

### The key decision, and the alternative

**Decision: the report is generated, and its sentences depend on the
numbers.** `scripts/case_study.py` runs everything and writes the whole
document. A sentence like "short of the 95% a 5% test would need" is
chosen by an `if`, so the text can't say something the numbers don't.
That mattered: the first draft said "the numbers simply look better",
and the run showed the centred-window bug makes the Sharpe ratio look
*worse* (−2.43). The text now explains why.

**Rejected: writing the case study by hand from one run.** It would read
more smoothly, but the next person to rerun it with different data would
find prose that no longer matched, and nothing would notice. A test now
checks that the README's numbers are the ones in the generated report.

**Also rejected: Stooq, Yahoo, Tiingo and Alpha Vantage** as the
automatic data source. Stooq now blocks scripts with a browser check
(getting round it would mean defeating bot detection). Yahoo's terms
forbid automated downloading. Tiingo's free plan forbids saving the data
at all. Alpha Vantage's free key returns only 100 days. The public
dataset used instead has an unclear licence, so it is kept local and
never committed, and its provenance is written next to it.

### Questions an interviewer might ask

**1. "How can a look-ahead bug make results look worse?"**

Look-ahead bias doesn't mean "too good"; it means "uses information you
couldn't have had". A centred 21-day average includes the next ten
days. If today's price is above that average, the price is probably
about to come down towards it. So "hold while above the average" buys
right before drops — reliably, because it can see them coming. The
number is wrong in a direction you didn't expect, which is exactly why
you can't trust your eyes to spot these bugs.

**2. "Your case study only covers ten stocks over five years. Isn't that
cherry-picking?"**

It's one sample, and the report says so, along with the survivorship
bias: these are today's biggest companies, chosen with hindsight. But
the point isn't to find a winning strategy. It's to show the *size* of
the difference a bug makes on the same data and the same rule — 3.70
against 0.47 — and that the compiler catches it. That comparison doesn't
depend on the stocks having been well chosen.

**3. "Why is Allie's loader slower than pandas, and does it matter?"**

pandas' CSV reader is written in C; Allie's uses Python's `csv` module
and numpy, and on these files it takes 16 ms against pandas' 8 ms. It
also checks every date and cell and applies split adjustment, which
pandas doesn't. For a research tool, 8 ms extra to read ten years of
data for ten stocks doesn't matter; a silent bad row would.

---

## Phase 3: a playground in the browser

### What changed

`playground/` is a web page where anyone can write and run Allie with
nothing installed. It has an editor with Allie's colours, five examples,
Run / Check / Audit buttons, the same error messages as the terminal
(with the culprit underlined in the editor), a chart of each backtest's
equity, and a Share button that puts the whole program in the link.

### Why

Most people who would be impressed by Allie — a quant, an admissions
reader — won't install Python to find out. A link they can click, where
`cheat_demo` gets stopped in front of them, does more than any README.

### The key decision, and the alternative

**Decision: run the real compiler in the browser, with Pyodide.**
Pyodide is CPython compiled to WebAssembly, with numpy. The page loads
it, unpacks a zip of the `allie` package, and calls `allie.cli.main` —
the same function the `allie` command calls. So the playground can't
drift from the real thing: there is no second implementation to keep in
step. The cost is a 10 MB download the first time; the page says so
while it loads.

**Rejected: a server that runs Allie and sends back the output.** It
would start instantly, and could even run the LLVM backend. But it costs
money to keep running, needs protecting from people running endless
loops on it, and would have to be kept up forever. A static page costs
nothing and can't be abused. The LLVM backend is the one casualty: it
needs `llvmlite`, which can't run in a browser, so the playground offers
the two interpreters, and a test makes sure nothing on its path imports
`llvmlite`.

**Also rejected: loading CodeMirror from a CDN** at run time. Its
packages share one core, and pieces fetched separately can end up with
two copies of it, which breaks in confusing ways. esbuild bundles them
into one file at build time instead, from exact versions in
`package-lock.json`.

### Questions an interviewer might ask

**1. "How does Python run in a browser at all?"**

Browsers run WebAssembly, a compact instruction format that's almost as
fast as native code. Pyodide is the normal CPython interpreter (written
in C) compiled to WebAssembly, plus packages like numpy compiled the
same way. So Allie's Python code runs unchanged; it just thinks it's on
a small computer with its own file system, which is why the page writes
the price file into that file system before running anything.

**2. "How does a shared link work without a database?"**

The link *is* the program. The page compresses the code with the
browser's built-in `CompressionStream` (the same "deflate" as zip
files), turns the bytes into URL-safe text, and puts it after
`#code=`. Opening the link reverses that. Nothing is stored anywhere,
and the part after `#` is never even sent to the server.

**3. "How do you test a web page automatically?"**

Playwright drives a real browser from a script: open the page, wait for
"Ready", choose `cheat_demo`, click Run, and check that the text
"look-ahead bias" appears and the editor underlines the culprit. It
runs in CI on every change that could break the page. The Python half is
also tested without a browser, including one test that blocks
`llvmlite` completely and runs every example, so the browser's
limitation can't sneak back in.

## Phase 4: a research tool — portfolios, a sealed test set, walk-forward

### What changed

- **Portfolios.** `backtest Trend on [ACME, BOLT, CORE] weights equal
  rebalance monthly;` runs one strategy across several assets in one
  account. Each asset gets its own share of the money, positions can be
  put back to those shares every week or month, and the result shows the
  whole account plus a line per asset.
- **Strategies that take the series as a parameter.** `strategy
  Trend(p: PriceSeries) { when SMA(p.close, 20) ... }` works out its
  conditions again for each series it's tested on. Portfolios need this
  (one strategy, many assets), and so does the test set.
- **A sealed test set.** `split ACME at 0.7 into train, test;` gives you
  the first 70% to experiment on and locks the rest. You can test on it
  once, at the end, and that's all: looking at it, sweeping over it or
  testing twice is a compile error that reads like the look-ahead ones.
- **Walk-forward.** `walk_forward BOLT folds 4 into train, test { ... }`
  repeats "choose on the past, test on what comes next" four times, then
  joins the four test periods into one out-of-sample result.
- The audit now cuts several files at the same *date*, and four new
  examples run on synthetic data.

### Why

Look-ahead bias is one bar peeking at the next. Data snooping is the
same cheat one level up: you try twenty ideas, check each on the "test"
data, and keep the best. The test score then means as little as an exam
you've already seen. Almost every backtesting tool leaves avoiding this
to your self-discipline. Allie already made look-ahead a compile error,
so making snooping one too extends the same promise. And a researcher
tests strategies on more than one stock, so a portfolio is the minimum
for this to be a real research tool rather than a demo.

### The key decision, and the alternative

**The look-ahead analysis tracks where each value came from.** The
tricky case is the most common workflow: try five windows on `train`,
keep the best, then test it on `test`. The best window is chosen using a
backtest's Sharpe ratio, which summarizes every training bar. So for the
training bars it *is* future information (trading it on `train` would
be cheating, and is still rejected). For the test bars it isn't, because
all of the training data comes before them. So every value now carries
an *origin* ("computed only from split 1's training part"), and a
backtest on split 1's test set ignores warnings that come only from
split 1's training part. A test checks the boundary: a statistic from a
*different* split's training part is still rejected.

**Rejected: putting the sealing rules in the type checker.** That was
the first version, and it worked, but its errors were one-line
`TypeError`s. The brief asked for errors in the style of the look-ahead
ones, with notes pointing at where the test set was sealed and where the
loop starts. So the rules moved to their own small pass,
`allie/semantic/snooping.py`, run inside the look-ahead analysis. The
rules only ask *where* a name appears, so the check is exact.

**Also rejected, for portfolios: lining assets up on the dates they all
share.** If one stock is missing a day, that would delete the day for
every stock. Filling the gap with the previous price would invent trades
at prices that never existed. Instead the calendar is every date any
asset has; on a day an asset has no bar, its orders wait and its
position keeps its last price.

### Questions an interviewer might ask

**1. "How do you know the portfolio engine is right?"**

Two independent checks. A pandas calculation of a basket held at fixed
weights, written separately, must match the engine's equity curve to
twelve decimal places, including a stock with missing days. And a
portfolio with a single asset at weight 1 must trade exactly like the
existing single-asset engine, fill for fill, on 40 random sets of
prices, orders and costs. The second check matters most: the
single-asset engine is already well tested, so any accounting
difference shows up immediately. One of these oracle tests also found a
real bug, where the walk-forward totals started from the first day's
equity instead of the starting cash.

**2. "Can't someone get around the sealed test set?"**

Yes, from outside the program: load the same file again under another
name, or rerun the program after reading the test result and change
something. No compiler can stop a person learning from what they saw.
What Allie stops is the program itself choosing by test results, which
is how most snooping happens by accident, in a loop that evaluates every
candidate. The docs say plainly what it can't see.

**3. "Why does the test-set backtest compute indicators on the training
bars too?"**

Because that's what would have happened in real life. On the first test
day, a 200-day moving average already has 200 days of history behind
it. If you computed it only on the test bars, the first 199 test days
would have no signal, and the test would be judged on a strategy that
can't trade. Using earlier bars is safe here because the look-ahead
analysis has already proved each condition uses only bars up to the
current one.

## Phase 5: tools — `check --json`, a VS Code extension, a better REPL

### What changed

- **`allie check --json`** prints what the compiler finds as data
  instead of text: for each error, which pass found it, the line and
  column, the hint, and the notes ("the future enters here"). Programs
  can read that; they can't reliably read error messages written for
  people.
- **A VS Code extension** (`editors/vscode/`). It colours Allie code, and
  every time you save it runs `allie check --json` and underlines the
  errors, with each note a link to the line it points at. It's about
  100 lines of JavaScript, and CI packages it into a `.vsix` file you
  can install.
- **The REPL** now remembers what you typed between sessions (press the
  up arrow), and Tab completes names. While testing it in a real
  terminal, a bug turned up: Ctrl-D, which the help says leaves the
  REPL, did nothing.

### Why

A language people use every day needs to work inside their editor. Most
of the time, someone writing a strategy is looking at their editor, not
a terminal, so that's where the look-ahead error should appear. JSON
output is what makes that possible, and it isn't only for VS Code: the
browser playground now reads the same findings, and so could a CI check
or any other editor.

### The key decision, and the alternative

**The JSON is tested against the text, not just on its own.** The
easiest mistake with two output formats is letting them drift apart: a
new kind of error is added to the text and forgotten in the JSON. So the
main test runs `allie check` and `allie check --json` on every example,
every test fixture and one broken program for each kind of error, and
requires the same exit code and the same errors at the same lines and
columns. If they ever disagree, the test fails.

**The highlighting rules are generated, not written by hand.** The
grammar file VS Code reads is built by a script from the compiler's own
lists of keywords, types and builtins, and a test fails if the
committed file is out of date. It also follows the compiler's rules
exactly: `ts` is only highlighted as a keyword in a file that starts
with `// allie: slang`, and `weights` only inside a backtest, because
that's the only place the parser treats them as keywords.

**Rejected: a full language server** (the protocol big editors use for
hover, go-to-definition and so on). It would work in every editor, not
just VS Code, but it's a long-running process with its own protocol and
a lot more code to defend. Checking on save with the existing CLI gives
the feature people notice most, the red underline, for a tiny fraction
of the code. The roadmap says what a language server would add.

### Questions an interviewer might ask

**1. "How do you test a VS Code extension without VS Code?"**

The extension is split in two. `check.js` runs Allie and turns its JSON
into plain objects, with no VS Code involved, so it's tested directly
against the real `allie` command. `extension.js` only connects that to
VS Code; its tests replace the `vscode` module with a small fake that
records what the extension does. One test starts a slow check, then a
fast one, and checks the slow, out-of-date result doesn't overwrite the
newer one. That test was confirmed to fail if the line that prevents it
is deleted. The colouring is tested with `vscode-textmate`, the same
tokenizer VS Code itself uses. What isn't tested is clicking around in
a real VS Code window; the README says so.

**2. "Why did Ctrl-D not work, and why did no test catch it?"**

In a terminal, Python's `input()` returns `""` for an empty line, and
raises `EOFError` for Ctrl-D. The code turned `EOFError` into `""` as
well, then skipped empty lines, so Ctrl-D just showed another prompt.
The tests fed the REPL text from a file, where reaching the end of the
file works differently, so they never pressed Ctrl-D. The new tests run
the REPL in a pseudo-terminal, a fake terminal the test controls, and
send the actual keys: Ctrl-D, the up arrow, Tab.

**3. "Why does the JSON have a version number?"**

The extension and Allie are installed separately, so a user can have a
new extension with an old Allie, or the other way round. If the JSON's
shape changes, the version changes, and the extension says plainly
"update the one that's older", instead of showing confusing errors or
nothing at all. A test checks that the version the extension expects
and the version Allie writes are the same number.

## Phase 6: a package anyone can install

### What changed

- Allie is now packaged as **`allie-lang`**, because the name `allie`
  on PyPI belongs to someone else. You still `import allie` and run
  `allie`: only the name you `pip install` changed.
- The version number is written in one place, `allie/__init__.py`.
  `pyproject.toml` reads it from there, and tests check that the VS
  Code extension and the CHANGELOG agree with it.
- The list of packages to include in the wheel is now found
  automatically instead of written out by hand.
- A **release workflow**: pushing a tag like `v0.2.0` builds the package,
  checks it, installs it in a clean environment, runs the examples on
  all three backends, and uploads it to PyPI.
- Tested by hand too: `pip install .` into a brand-new Python 3.11
  environment (the oldest version Allie supports), then every example,
  run from an empty folder so the source code couldn't be used by
  accident.

### Why

Up to now, trying Allie meant cloning the repository and learning
`uv`. `pip install allie-lang` is one line anyone who has used Python
already knows. The release has to be automatic and checked, because a
version uploaded to PyPI can never be uploaded again, even after
deleting it: a broken release can't be quietly fixed, only replaced
with the next version.

### The key decision, and the alternative

**Trusted Publishing instead of an API token.** The usual way to upload
from CI is to create a PyPI token and store it as a GitHub secret. But a
secret can leak, through a log or a compromised dependency, and it works
from anywhere until someone revokes it. With Trusted Publishing there is
no secret: when the workflow runs, GitHub gives it a short-lived signed
statement ("this is the release.yml workflow in WoolyBro/Allie, in the
`pypi` environment"), and PyPI accepts an upload only with that
statement. The setup is a form on PyPI, done once.

**Rejected: triggering on any tag starting with `v`.** The brief said
`v*`, but the repository already has tags like `v1.0-allie` that mark
the build history. With `v*`, pushing one of those would try to
publish. So the workflow only runs on version-shaped tags (`v1.2.3`),
and its first step stops if the tag doesn't match the version in the
code.

**Also: fixing the README for PyPI without changing it on GitHub.**
PyPI shows only the README, so its 20 relative links (to the case study,
the docs, the examples) would all be broken there. Changing them to full
URLs everywhere would make them point at `main` even when you're
reading an older version. Instead, the release job rewrites them on its
own copy, pinned to the release's tag, just before building. A test
also checks that every relative link in the README points at a file
that exists.

### Questions an interviewer might ask

**1. "What's the difference between an sdist and a wheel?"**

An sdist (source distribution) is a zip of the source code plus the
instructions to build it; installing it means running that build step on
your machine. A wheel is the already-built result, ready to unpack into
`site-packages`, so it installs faster and doesn't need build tools.
Allie's wheel is "pure Python" (`py3-none-any`): its compiled pieces
come from its dependencies (numpy, llvmlite), which publish their own
wheels for each platform.

**2. "How do you know the package works, and not just your checkout?"**

When you run tests inside the repository, Python can import the source
folder directly, so a file missing from the package would go unnoticed.
The check installs the wheel into a new virtual environment, copies
only the examples and their data into an empty folder, and runs them
from there. It also confirmed that `allie.__file__` points into
`site-packages`. The release workflow repeats this on every release.

**3. "What happens if you push the wrong tag?"**

If the tag doesn't match the version in `allie/__init__.py` (say `v0.3.0`
while the code says `0.2.0`), the first step fails and nothing is built.
If it matches, everything is built and tested, but with a required
reviewer on the `pypi` environment, nothing is uploaded until Ayush
clicks Approve. That's the last chance to stop, because PyPI never lets
the same version be uploaded twice.

## Phase 7: design notes, and checking everything again

### What changed

- **`docs/design-notes.md`**: one short section per stage of the
  pipeline (lexer to LLVM, plus the backtest engine and the audit),
  each with what it does, a real input and output copied from a run,
  and the hardest bug or decision in it. It's the page to read before
  an interview.
- **Everything re-run** on the finished 0.2 code:
  - `make check`: 1,572 tests passing, 96.78% coverage;
  - every example with `--verify`: ten agree on all three backends, and
    the two that are meant to fail do, with the intended errors;
  - `make case-study`: every number reproduced exactly; only the date
    and one file-loading time changed;
  - the playground's browser tests: passing;
  - `make bench`: see below.

### Why

A claim in a README is only as good as the last time it was checked.
Seven phases of changes touched almost every stage, so every
user-facing claim had to be checked again on the final code, not
assumed to still hold.

### The key decision, and the alternative

**The benchmark rerun was not committed.** Every time in it was about
twice the committed run's, including the plain pandas baseline, which
runs no Allie code at all. Something that slows down code Allie doesn't
touch can't be Allie. The cause was the laptop: on battery, with Low
Power Mode on, which slows the processor. The comparisons between the
numbers (how much faster the JIT is than the interpreter, how much
slower than pandas) came out the same within their error bars.
Replacing the committed results with a run on a slowed-down processor
would make every absolute time in the docs look twice as bad for a
reason that has nothing to do with the code. So the committed results
stay, and this section reports the rerun as it came out.

**Rejected: committing it anyway, or quietly re-running until it
looked good.** Committing it would mislead in one direction; re-running
until the numbers came back and saying nothing would mislead in the
other. The rule is to report what happened: here, the rerun, its cause
and the fact that the ratios held. Re-running `make bench` plugged in,
with Low Power Mode off, is the fair way to refresh the absolute
numbers.

### Questions an interviewer might ask

**1. "Your benchmark got twice as slow. How do you know it wasn't your
code?"**

Because the baseline slowed down by the same amount. The benchmark
times the same task three ways: Allie, hand-written Python, and Allie's
JIT. The hand-written pandas version doesn't run any Allie code, and
it went from 3.4 to 7.0 ms on the same file. When the control group
changes as much as the experiment, the cause is something they share,
here the processor. The ratios between them, which is what the claims
are about, didn't move outside their confidence intervals.

**2. "What was the hardest bug in the whole project?"**

A good answer picks one and explains how it was found, not just what it
was. For example: dead-code elimination deleted `1 / 0` when its result
was unused, so two backends finished normally while the third reported
division by zero. No single backend looked wrong on its own; it was
only caught because `--verify` runs all three and compares them. The
lesson: an optimization must never remove something the program can
observe, and an error is observable.

**3. "If you had another month, what would you do?"**

Three things, in order of how much a user would notice them: check
files as you type in VS Code, not only on save (the CLI already reads
from stdin, so this is mostly plumbing); rolling walk-forward and stops
inside portfolios, the two research features people would ask for
first; and a faster `load()`, which is most of why Allie is slower than
pandas on real workloads.
