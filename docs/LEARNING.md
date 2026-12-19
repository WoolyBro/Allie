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
