// The TextMate grammar, run by vscode-textmate and vscode-oniguruma: the
// same tokenizer and regex engine VS Code uses, so a pattern that only
// works in JavaScript's regex engine fails here too.
"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { test, before } = require("node:test");
const textmate = require("vscode-textmate");
const oniguruma = require("vscode-oniguruma");
const { ROOT } = require("./helpers");

const GRAMMAR = path.join(__dirname, "..", "syntaxes", "allie.tmLanguage.json");
let grammar;

before(async () => {
  const wasm = fs.readFileSync(require.resolve("vscode-oniguruma/release/onig.wasm"));
  await oniguruma.loadWASM(wasm.buffer.slice(wasm.byteOffset, wasm.byteOffset + wasm.byteLength));
  const registry = new textmate.Registry({
    onigLib: Promise.resolve({
      createOnigScanner: (patterns) => new oniguruma.OnigScanner(patterns),
      createOnigString: (text) => new oniguruma.OnigString(text),
    }),
    loadGrammar: async () => textmate.parseRawGrammar(fs.readFileSync(GRAMMAR, "utf-8"), GRAMMAR),
  });
  grammar = await registry.loadGrammar("source.allie");
});

/** Every token of `source`: its line, where it starts and ends, its innermost scope. */
function tokens(source) {
  let state = textmate.INITIAL;
  const result = [];
  source.split("\n").forEach((line, number) => {
    const { tokens: found, ruleStack } = grammar.tokenizeLine(line, state);
    for (const token of found) {
      const scope = token.scopes[token.scopes.length - 1];
      result.push({ number, start: token.startIndex, end: token.endIndex, scope, text: line.slice(token.startIndex, token.endIndex) });
    }
    state = ruleStack;
  });
  return result;
}

/** The scope `word` is drawn with: its `nth` appearance as a whole word. */
function scopeOf(source, word, nth = 0) {
  const escaped = word.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const pattern = new RegExp(`(?<![\\w])${escaped}(?![\\w])`, "g");
  const places = [];
  source.split("\n").forEach((line, number) => {
    for (const match of line.matchAll(pattern)) places.push({ number, index: match.index });
  });
  const place = places[nth];
  assert.ok(place, `no ${JSON.stringify(word)} in ${JSON.stringify(source)}`);
  const token = tokens(source).find(
    (t) => t.number === place.number && t.start <= place.index && place.index < t.end,
  );
  return token.scope;
}

test("keywords by role", () => {
  const source = "let x = true;\nwhile x and y { return; }\nstrategy S { when a crosses_above b { buy(1); } }";
  assert.equal(scopeOf(source, "let"), "storage.type.allie");
  assert.equal(scopeOf(source, "true"), "constant.language.allie");
  assert.equal(scopeOf(source, "while"), "keyword.control.allie");
  assert.equal(scopeOf(source, "and"), "keyword.operator.word.allie");
  assert.equal(scopeOf(source, "crosses_above"), "keyword.operator.word.allie");
  assert.equal(scopeOf(source, "strategy"), "storage.type.allie");
  assert.equal(scopeOf(source, "when"), "keyword.control.allie");
});

test("slang only in a file that turns it on, as the lexer does", () => {
  assert.equal(scopeOf("ts x = 1;", "ts"), "source.allie");
  assert.equal(scopeOf("// allie: slang\nts x = 1;\nlowkey fr { yeet; }", "ts"), "storage.type.allie");
  assert.equal(scopeOf("//   allie:  slang  \nts x = 1;", "ts"), "storage.type.allie");
  assert.equal(scopeOf("// allie: slang\nlowkey fr { yeet; }", "lowkey"), "keyword.control.allie");
  // Not on the first line, or spelt differently: not a pragma.
  assert.equal(scopeOf("print(1);\n// allie: slang\nts x = 1;", "ts"), "source.allie");
  assert.equal(scopeOf("//allie: slang\nts x = 1;", "ts"), "source.allie");
});

test("split and walk_forward words only inside those statements", () => {
  const split = "split ACME at 0.7 into train, test;";
  for (const word of ["split", "at", "into"]) assert.equal(scopeOf(split, word), "keyword.other.allie");
  assert.equal(scopeOf(split, "ACME"), "source.allie");
  const walk = "walk_forward BOLT folds 4 into train, test {\n  let at = 1;\n}";
  assert.equal(scopeOf(walk, "folds"), "keyword.other.allie");
  assert.equal(scopeOf(walk, "at"), "source.allie"); // in the body: a name
  assert.equal(scopeOf("let split = 3;\nlet at = split;", "split"), "source.allie");
  assert.equal(scopeOf("let split = 3;\nlet at = split;", "at"), "source.allie");
});

test("portfolio words only inside a backtest", () => {
  const source = "backtest T on [A, B] weights equal rebalance monthly;\nlet weights = 2;";
  for (const word of ["weights", "equal", "rebalance", "monthly", "backtest", "on"]) {
    assert.equal(scopeOf(source, word), "keyword.other.allie", word);
  }
  assert.equal(scopeOf(source, "weights", 1), "source.allie");
});

test("slang inside a backtest in a slang file", () => {
  const source = "// allie: slang\nlowkey (backtest T on A).sharpe > 1 { yeet; }";
  assert.equal(scopeOf(source, "yeet"), "keyword.control.allie");
});

test("nested block comments, strings, numbers, types, builtins", () => {
  const source = '/* a /* b */ still */ let x: Float = SMA(c, 1_000) + 2.5e-3;\nprint("say \\" hi");';
  assert.equal(scopeOf(source, "still"), "comment.block.allie");
  assert.equal(scopeOf(source, "let"), "storage.type.allie");
  assert.equal(scopeOf(source, "Float"), "support.type.allie");
  assert.equal(scopeOf(source, "SMA"), "support.function.builtin.allie");
  assert.equal(scopeOf(source, "1_000"), "constant.numeric.allie");
  assert.equal(scopeOf(source, "2.5e-3"), "constant.numeric.allie");
  assert.equal(scopeOf(source, "\\\""), "constant.character.escape.allie");
});

test("an unterminated string stops at the end of its line", () => {
  assert.equal(scopeOf('let s = "oops\nlet y = 1;', "let", 1), "storage.type.allie");
});

test("every example tokenizes, and its keywords are highlighted", () => {
  const dir = path.join(ROOT, "examples");
  for (const name of fs.readdirSync(dir).filter((n) => n.endsWith(".qs"))) {
    const source = fs.readFileSync(path.join(dir, name), "utf-8");
    assert.ok(tokens(source).length > 0, name);
    if (/^let /m.test(source)) assert.equal(scopeOf(source, "let"), "storage.type.allie", name);
  }
});
