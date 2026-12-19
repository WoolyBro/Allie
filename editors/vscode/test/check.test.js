// src/check.js against the real `allie check --json`.
"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { test } = require("node:test");
const { runCheck, toDiagnostics, SCHEMA_VERSION } = require("../src/check");
const { ROOT, ALLIE, fakeAllie, example } = require("./helpers");

test("a look-ahead error, its hint and its notes, at 0-based positions", async () => {
  const { file, problem } = await runCheck(ALLIE, example("cheat_demo.qs"), ROOT);
  assert.equal(problem, undefined);
  const [first, second] = toDiagnostics(file);
  assert.equal(first.severity, "error");
  assert.equal(first.code, "look-ahead");
  assert.match(first.message, /^look-ahead bias: /);
  assert.match(first.message, /\nhelp: a positive shift looks back/);
  // `allie check` puts it at 10:10, 8 long: line 9, columns 9 to 17 here.
  assert.deepEqual(first.range, { line: 9, start: 9, end: 17 });
  assert.equal(second.range.line, 10);
  assert.deepEqual(
    first.related.map((note) => note.range.line),
    [6, 6],
  );
  assert.match(first.related[1].message, /^the future enters here/);
});

test("data snooping comes through with its own kind", async () => {
  const { file } = await runCheck(ALLIE, example("snooping_demo.qs"), ROOT);
  const kinds = new Set(toDiagnostics(file).map((d) => d.code));
  assert.deepEqual([...kinds], ["data-snooping"]);
});

test("a clean program has no diagnostics", async () => {
  const { file } = await runCheck(ALLIE, example("portfolio.qs"), ROOT);
  assert.equal(file.ok, true);
  assert.deepEqual(toDiagnostics(file), []);
});

test("an unreadable file is a problem, not a crash", async () => {
  const { problem } = await runCheck(ALLIE, path.join(ROOT, "no-such-file.qs"), ROOT);
  assert.match(problem, /^no such file/);
});

test("Allie not installed: says how to fix it", async () => {
  const { problem } = await runCheck(["allie-is-not-installed-here"], example("hello_world.qs"), ROOT);
  assert.match(problem, /pip install allie-lang/);
  assert.match(problem, /allie\.command/);
});

test("output that isn't a report is a problem, with the first line of stderr", async () => {
  const script = "process.stderr.write('\\nallie: error: unrecognized arguments: --json\\n'); process.exit(2)";
  const { problem } = await runCheck([process.execPath, "-e", script], example("hello_world.qs"), ROOT);
  assert.match(problem, /gave no report: allie: error: unrecognized arguments: --json$/);
});

test("a report of another version is refused", async () => {
  const report = JSON.stringify({ version: SCHEMA_VERSION + 1, files: [] });
  const { problem } = await runCheck(fakeAllie(report), example("hello_world.qs"), ROOT);
  assert.match(problem, /reads report version 1, but the installed Allie wrote version 2/);
});

test("a syntax error is a finding, at the place the CLI reports", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "allie-vscode-"));
  const file = path.join(dir, "broken.qs");
  fs.writeFileSync(file, "let x = (1 + ;\n");
  const { file: entry } = await runCheck(ALLIE, file, dir);
  const [diagnostic] = toDiagnostics(entry);
  assert.equal(diagnostic.code, "syntax");
  assert.deepEqual(diagnostic.range, { line: 0, start: 13, end: 14 });
});
