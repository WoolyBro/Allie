// The Allie playground: CodeMirror for the editor, Pyodide for Python.
// Every Run or Check calls bridge.py's run(), which drives allie.cli.main
// -- the same code as the command line -- and returns its output, where
// each diagnostic is, and each backtest's equity curve.
import { EditorView, basicSetup } from "codemirror";
import { keymap } from "@codemirror/view";
import { setDiagnostics, lintGutter } from "@codemirror/lint";
import { allieLanguage } from "./allie-mode.js";

const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v0.28.3/full/";
const HOME = "/home/pyodide";
const DEFAULT_EXAMPLE = "hello_world";

const $ = (id) => document.getElementById(id);
const controls = ["example", "backend", "run", "check", "audit", "share"].map($);
let editor;
let runAllie; // bridge.py's run(), once Python is up

// ---- start-up ----

async function boot() {
  const [words, examples] = await Promise.all([
    fetch("words.json").then((r) => r.json()),
    fetch("examples.json").then((r) => r.json()),
  ]);
  for (const name of Object.keys(examples)) $("example").add(new Option(name, name));
  const shared = await sharedProgram();
  if (shared) {
    $("example").add(new Option("shared program", "", true, true), 0);
  } else {
    $("example").value = DEFAULT_EXAMPLE;
  }
  editor = new EditorView({
    doc: shared ?? examples[DEFAULT_EXAMPLE],
    parent: $("editor"),
    extensions: [
      basicSetup,
      allieLanguage(words),
      lintGutter(),
      keymap.of([{ key: "Mod-Enter", run: () => (act("run"), true) }]),
    ],
  });
  $("example").addEventListener("change", () => {
    if (examples[$("example").value]) setProgram(examples[$("example").value]);
  });
  $("run").addEventListener("click", () => act("run"));
  $("check").addEventListener("click", () => act("check"));
  $("audit").addEventListener("click", () => act("audit"));
  $("share").addEventListener("click", share);

  status("Starting Python in your browser — about 10 MB the first time…");
  const { loadPyodide } = await import(PYODIDE + "pyodide.mjs");
  const pyodide = await loadPyodide({ indexURL: PYODIDE });
  status("Loading numpy…");
  await pyodide.loadPackage("numpy");
  status("Loading Allie…");
  const [allieZip, paths, bridge] = await Promise.all([
    fetch("allie.zip").then((r) => r.arrayBuffer()),
    fetch("data.json").then((r) => r.json()),
    fetch("bridge.py").then((r) => r.text()),
  ]);
  const files = await Promise.all(paths.map((p) => fetch(`data/${p}`).then((r) => r.text())));
  pyodide.unpackArchive(allieZip, "zip", { extractDir: HOME });
  // The examples load these paths, relative to the working directory.
  paths.forEach((path, i) => {
    pyodide.FS.mkdirTree(`${HOME}/${path.split("/").slice(0, -1).join("/")}`);
    pyodide.FS.writeFile(`${HOME}/${path}`, files[i]);
  });
  pyodide.runPython(`import os, sys\nos.chdir("${HOME}")\nsys.path.insert(0, "${HOME}")`);
  pyodide.runPython(bridge);
  runAllie = pyodide.globals.get("run");
  controls.forEach((c) => (c.disabled = false));
  status("Ready. Press Run (or Ctrl/Cmd+Enter).");
}

function setProgram(text) {
  editor.dispatch({ changes: { from: 0, to: editor.state.doc.length, insert: text } });
  editor.dispatch(setDiagnostics(editor.state, []));
  $("output").replaceChildren();
  $("charts").replaceChildren();
}

function status(text) {
  $("status").textContent = text;
}

// ---- running ----

const LABELS = { run: "Running", check: "Checking", audit: "Auditing (one run per bar)" };

async function act(command) {
  if (!runAllie) return;
  controls.forEach((c) => (c.disabled = true));
  status(`${LABELS[command]}…`);
  await new Promise((resolve) => setTimeout(resolve, 20)); // let the status paint
  const started = performance.now();
  try {
    const result = JSON.parse(runAllie(editor.state.doc.toString(), command, $("backend").value));
    showOutput(result.stdout, result.stderr);
    showMarks(result.marks);
    showCharts(result.backtests);
    const took = Math.round(performance.now() - started);
    status(result.exit === 0 ? `Done in ${took} ms.` : `Exit code ${result.exit}: see below.`);
  } catch (error) {
    status(`Something went wrong in the playground itself: ${error.message}`);
  } finally {
    controls.forEach((c) => (c.disabled = false));
  }
}

// The CLI's colours: error red, note blue, help green.
function lineClass(line) {
  if (/^(error:|look-ahead audit: FAILED|\w+Error:)/.test(line)) return "error";
  if (line.startsWith("note:")) return "note";
  if (line.trimStart().startsWith("help:")) return "help";
  return null;
}

function showOutput(stdout, stderr) {
  const output = $("output");
  output.replaceChildren();
  const text = [stdout, stderr].filter(Boolean).join(stdout && stderr ? "\n" : "");
  for (const line of text.split("\n")) {
    const span = document.createElement("span");
    span.textContent = line + "\n";
    const cls = lineClass(line);
    if (cls) span.className = cls;
    output.append(span);
  }
}

function showMarks(marks) {
  const doc = editor.state.doc;
  const diagnostics = marks
    .filter((m) => m.line >= 1 && m.line <= doc.lines)
    .map((m) => {
      const line = doc.line(m.line);
      const from = Math.min(line.from + m.column - 1, line.to);
      return { from, to: Math.min(from + m.length, line.to), severity: m.severity, message: m.message };
    });
  editor.dispatch(setDiagnostics(editor.state, diagnostics));
}

// ---- charts ----

const percent = (x) => (x === null ? "—" : `${(x * 100).toFixed(1)}%`);

function showCharts(backtests) {
  const charts = $("charts");
  charts.replaceChildren();
  for (const b of backtests.slice(0, 6)) {
    const figure = document.createElement("figure");
    figure.className = "chart";
    figure.style.margin = "0";
    const title = document.createElement("h2");
    title.textContent = `${b.strategy} on ${b.symbol}` + (b.period ? ` · ${b.period[0]} to ${b.period[1]}` : "");
    const caption = document.createElement("p");
    const sharpe = b.sharpe === null ? "—" : b.sharpe.toFixed(2);
    caption.textContent = `Sharpe ${sharpe} · return ${percent(b.total_return)} · max drawdown ${percent(b.max_drawdown)} · ${b.trades} trade${b.trades === 1 ? "" : "s"}`;
    figure.append(title, equityCurve(b.equity), caption);
    charts.append(figure);
  }
}

function equityCurve(equity) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 100 100");
  svg.setAttribute("preserveAspectRatio", "none");
  svg.setAttribute("role", "img");
  const values = equity.filter((v) => v !== null);
  if (values.length < 2) return svg;
  const low = Math.min(...values);
  const high = Math.max(...values);
  const span = high - low || 1;
  const y = (v) => 96 - ((v - low) / span) * 92;
  svg.setAttribute("aria-label", `Equity from ${values[0].toFixed(0)} to ${values.at(-1).toFixed(0)}`);
  const start = document.createElementNS(ns, "line");
  start.setAttribute("x1", "0");
  start.setAttribute("x2", "100");
  start.setAttribute("y1", String(y(values[0])));
  start.setAttribute("y2", String(y(values[0])));
  const line = document.createElementNS(ns, "polyline");
  line.setAttribute(
    "points",
    equity
      .map((v, i) => (v === null ? null : `${((i / (equity.length - 1)) * 100).toFixed(2)},${y(v).toFixed(2)}`))
      .filter(Boolean)
      .join(" "),
  );
  svg.append(start, line);
  return svg;
}

// ---- sharing: the program, compressed, in the URL ----

async function share() {
  const bytes = new TextEncoder().encode(editor.state.doc.toString());
  const packed = await new Response(
    new Blob([bytes]).stream().pipeThrough(new CompressionStream("deflate-raw")),
  ).arrayBuffer();
  location.hash = "code=" + toBase64Url(new Uint8Array(packed));
  try {
    await navigator.clipboard.writeText(location.href);
    status("Link copied: it holds the whole program.");
  } catch {
    status("The address bar now holds a link to this program.");
  }
}

async function sharedProgram() {
  const match = location.hash.match(/^#code=([\w-]+)$/);
  if (!match) return null;
  try {
    const packed = fromBase64Url(match[1]);
    const stream = new Blob([packed]).stream().pipeThrough(new DecompressionStream("deflate-raw"));
    return await new Response(stream).text();
  } catch {
    return null;
  }
}

function toBase64Url(bytes) {
  let binary = "";
  for (let i = 0; i < bytes.length; i += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  }
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function fromBase64Url(text) {
  const binary = atob(text.replace(/-/g, "+").replace(/_/g, "/"));
  return Uint8Array.from(binary, (c) => c.charCodeAt(0));
}

boot().catch((error) => status(`The playground couldn't start: ${error.message}`));
