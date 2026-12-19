// The extension: checks each Allie file when it's opened and saved, and
// shows what `allie check` finds as squiggles, with the notes ("the
// future enters here") as links. src/check.js does the work; this file
// only connects it to VS Code.
"use strict";

const path = require("node:path");
const vscode = require("vscode");
const { runCheck, toDiagnostics } = require("./check");

function activate(context) {
  const collection = vscode.languages.createDiagnosticCollection("allie");
  // The newest check of each file. A slow, older check that finishes
  // after a newer one must not overwrite its result.
  const newest = new Map();
  let checks = 0;
  let warned = false;

  async function check(document) {
    if (document.languageId !== "allie" || document.uri.scheme !== "file") return;
    const key = document.uri.toString();
    const ticket = ++checks;
    newest.set(key, ticket);

    const command = vscode.workspace.getConfiguration("allie").get("command") || ["allie"];
    const folder = vscode.workspace.getWorkspaceFolder(document.uri);
    const cwd = folder ? folder.uri.fsPath : path.dirname(document.uri.fsPath);
    const outcome = await runCheck(command, document.uri.fsPath, cwd);
    if (newest.get(key) !== ticket) return;

    if (outcome.problem) {
      collection.delete(document.uri);
      if (!warned) {
        warned = true; // once, not on every save
        vscode.window.showWarningMessage(`Allie: ${outcome.problem}`);
      }
      return;
    }
    warned = false;
    const diagnostics = toDiagnostics(outcome.file).map((d) => toVscode(d, document.uri));
    collection.set(document.uri, diagnostics);
  }

  const checkAll = () => vscode.workspace.textDocuments.forEach(check);
  context.subscriptions.push(
    collection,
    vscode.workspace.onDidOpenTextDocument(check),
    vscode.workspace.onDidSaveTextDocument(check),
    vscode.workspace.onDidCloseTextDocument((document) => {
      newest.delete(document.uri.toString());
      collection.delete(document.uri);
    }),
    vscode.workspace.onDidChangeConfiguration((event) => {
      if (event.affectsConfiguration("allie")) checkAll();
    }),
  );
  checkAll();
}

function toVscode(diagnostic, uri) {
  const range = (r) => new vscode.Range(r.line, r.start, r.line, r.end);
  const severity =
    diagnostic.severity === "error" ? vscode.DiagnosticSeverity.Error : vscode.DiagnosticSeverity.Warning;
  const result = new vscode.Diagnostic(range(diagnostic.range), diagnostic.message, severity);
  result.source = "allie";
  result.code = diagnostic.code;
  result.relatedInformation = diagnostic.related.map(
    (note) => new vscode.DiagnosticRelatedInformation(new vscode.Location(uri, range(note.range)), note.message),
  );
  return result;
}

function deactivate() {}

module.exports = { activate, deactivate };
