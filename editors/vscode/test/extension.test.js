// src/extension.js with a stand-in for the `vscode` module: just enough
// of its API to see what the extension does when files open, save and
// close. The checks themselves run the real Allie.
"use strict";

const assert = require("node:assert/strict");
const Module = require("node:module");
const { test, beforeEach } = require("node:test");
const { ROOT, ALLIE, fakeAllie, example } = require("./helpers");

class Range {
  constructor(line, start, endLine, end) {
    Object.assign(this, { line, start, endLine, end });
  }
}

function fakeVscode() {
  const handlers = {};
  const sets = [];
  const warnings = [];
  const state = { command: ALLIE, collection: new Map() };
  const on = (name) => (handler) => {
    handlers[name] = handler;
    return { dispose() {} };
  };
  const vscode = {
    Range,
    Location: class {
      constructor(uri, range) {
        Object.assign(this, { uri, range });
      }
    },
    Diagnostic: class {
      constructor(range, message, severity) {
        Object.assign(this, { range, message, severity });
      }
    },
    DiagnosticRelatedInformation: class {
      constructor(location, message) {
        Object.assign(this, { location, message });
      }
    },
    DiagnosticSeverity: { Error: 0, Warning: 1 },
    languages: {
      createDiagnosticCollection: () => ({
        set: (uri, diagnostics) => {
          sets.push(diagnostics);
          state.collection.set(uri.toString(), diagnostics);
        },
        delete: (uri) => state.collection.delete(uri.toString()),
        dispose() {},
      }),
    },
    window: { showWarningMessage: (message) => warnings.push(message) },
    workspace: {
      textDocuments: [],
      getConfiguration: () => ({ get: () => state.command }),
      getWorkspaceFolder: () => ({ uri: { fsPath: ROOT } }),
      onDidOpenTextDocument: on("open"),
      onDidSaveTextDocument: on("save"),
      onDidCloseTextDocument: on("close"),
      onDidChangeConfiguration: on("configuration"),
    },
  };
  return { vscode, handlers, sets, warnings, state };
}

function document(file, languageId = "allie") {
  return { languageId, uri: { scheme: "file", fsPath: file, toString: () => `file://${file}` } };
}

let fake;
let extension;

beforeEach(() => {
  fake = fakeVscode();
  const load = Module._load;
  Module._load = function (request, ...rest) {
    return request === "vscode" ? fake.vscode : load.call(this, request, ...rest);
  };
  delete require.cache[require.resolve("../src/extension")];
  try {
    extension = require("../src/extension");
  } finally {
    Module._load = load;
  }
  extension.activate({ subscriptions: [] });
});

test("opening a file with a look-ahead error underlines both decisions", async () => {
  const file = example("cheat_demo.qs");
  await fake.handlers.open(document(file));
  const diagnostics = fake.state.collection.get(`file://${file}`);
  assert.equal(diagnostics.length, 2);
  const [first] = diagnostics;
  assert.deepEqual(first.range, new Range(9, 9, 9, 17));
  assert.equal(first.severity, fake.vscode.DiagnosticSeverity.Error);
  assert.equal(first.source, "allie");
  assert.equal(first.code, "look-ahead");
  assert.equal(first.relatedInformation.length, 2);
  assert.equal(first.relatedInformation[0].location.uri.fsPath, file);
});

test("saving a clean file clears its diagnostics; closing forgets it", async () => {
  const file = example("split.qs");
  await fake.handlers.save(document(file));
  assert.deepEqual(fake.state.collection.get(`file://${file}`), []);
  fake.handlers.close(document(file));
  assert.equal(fake.state.collection.has(`file://${file}`), false);
});

test("other languages and unsaved buffers are left alone", async () => {
  await fake.handlers.open(document(example("cheat_demo.qs"), "python"));
  await fake.handlers.open({ languageId: "allie", uri: { scheme: "untitled", toString: () => "untitled:1" } });
  assert.equal(fake.sets.length, 0);
});

test("a missing Allie is reported once, not on every save", async () => {
  fake.state.command = ["allie-is-not-installed-here"];
  const doc = document(example("hello_world.qs"));
  await fake.handlers.save(doc);
  await fake.handlers.save(doc);
  assert.equal(fake.warnings.length, 1);
  assert.match(fake.warnings[0], /^Allie: couldn't run 'allie-is-not-installed-here'/);
});

test("a slow, older check can't overwrite a newer one", async () => {
  const file = example("cheat_demo.qs");
  const doc = document(file);
  const report = (count) =>
    JSON.stringify({
      version: 1,
      files: [
        {
          file,
          ok: count === 0,
          diagnostics: Array.from({ length: count }, () => ({
            severity: "error",
            kind: "type",
            message: "stale",
            line: 1,
            column: 1,
            length: 1,
            hint: null,
            related: [],
          })),
        },
      ],
    });
  fake.state.command = fakeAllie(report(3), 400);
  const older = fake.handlers.save(doc);
  fake.state.command = fakeAllie(report(0), 0);
  const newer = fake.handlers.save(doc);
  await Promise.all([older, newer]);
  assert.deepEqual(fake.state.collection.get(`file://${file}`), []);
  assert.equal(fake.sets.length, 1); // the older result was dropped, not applied
});
