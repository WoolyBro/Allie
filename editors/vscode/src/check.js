// Runs `allie check --json` on a file and turns its report into plain
// diagnostics with 0-based positions, ready for VS Code. Nothing here
// needs VS Code, so the tests run it under plain Node.
"use strict";

const { execFile } = require("node:child_process");

// The report's shape (allie/findings.py). A different version means the
// installed Allie and this extension don't match.
const SCHEMA_VERSION = 1;
const TIMEOUT_MS = 30_000;

/**
 * Runs the check on one file. Never rejects: resolves to `{ file }`, that
 * file's entry in the report, or to `{ problem }`, a sentence saying why
 * there's no report.
 */
function runCheck(command, file, cwd) {
  const [program, ...prefix] = command;
  const args = [...prefix, "check", "--json", file];
  return new Promise((resolve) => {
    execFile(program, args, { cwd, timeout: TIMEOUT_MS, maxBuffer: 16 << 20 }, (error, stdout, stderr) => {
      if (error && error.code === "ENOENT") {
        resolve({
          problem: `couldn't run '${program}'. Install Allie (pip install allie-lang), or set "allie.command" to how you run it.`,
        });
        return;
      }
      // Exit code 1 only means the program has errors: the report is
      // still on stdout. Anything that isn't a report is a problem.
      let report;
      try {
        report = JSON.parse(stdout);
      } catch {
        const why = firstLine(stderr) || (error && error.killed ? "it took too long" : "no output");
        resolve({ problem: `'${command.join(" ")} check --json' gave no report: ${why}` });
        return;
      }
      if (report.version !== SCHEMA_VERSION) {
        resolve({
          problem: `this extension reads report version ${SCHEMA_VERSION}, but the installed Allie wrote version ${report.version}; update the one that's older.`,
        });
        return;
      }
      const entry = report.files[0];
      resolve(entry.error ? { problem: entry.error } : { file: entry });
    });
  });
}

/** One file's findings as diagnostics: 0-based lines and columns. */
function toDiagnostics(entry) {
  return entry.diagnostics.map((finding) => ({
    severity: finding.severity,
    code: finding.kind,
    message: finding.hint ? `${finding.message}\nhelp: ${finding.hint}` : finding.message,
    range: range(finding),
    related: finding.related.map((note) => ({ message: note.message, range: range(note) })),
  }));
}

function range(item) {
  const start = item.column - 1;
  return { line: item.line - 1, start, end: start + item.length };
}

function firstLine(text) {
  return text.split("\n").find((line) => line.trim() !== "") || "";
}

module.exports = { SCHEMA_VERSION, runCheck, toDiagnostics };
