# Allie playground

Allie in the browser, with nothing to install. Pick an example, press
**Run**, and try **cheat_demo** to see the look-ahead check stop a
strategy that peeks at tomorrow's price.

It runs the real compiler, unchanged: [Pyodide](https://pyodide.org)
puts CPython and numpy in the page, and `src/bridge.py` calls
`allie.cli.main`, the same function as the `allie` command. So the
diagnostics, carets and notes are exactly what a terminal shows. Of the
three engines, the two interpreters run here; the LLVM compiler needs
`llvmlite`, which can't run in a browser.

## Run it locally

```bash
cd playground
npm ci              # the exact versions in package-lock.json
npm run build       # writes dist/
npm run serve       # http://127.0.0.1:4173
```

`npm run build` runs `build.py` (standard-library Python: it zips the
`allie` package without `allie/codegen`, and copies the examples, the
word lists for highlighting, and the synthetic 60-day price file), then
bundles `src/app.js` and CodeMirror into one file with esbuild.

## Test it

```bash
npm test                      # Playwright's own Chromium
PW_CHANNEL=chrome npm test    # or the Chrome you already have
```

The smoke tests open the page, wait for Python to start, run an honest
example (and check its equity chart), run `cheat_demo` (and check the
look-ahead error and the underline), and round-trip a shared link. They
need the network, because the page loads Pyodide from jsDelivr. The
Python side is also tested without a browser, in
`tests/unit/test_playground.py`.

## Publish it

`.github/workflows/playground-deploy.yml` publishes `dist/` to GitHub
Pages, and only when someone runs it by hand. One-time setup: in the
repository's Settings → Pages, set Source to "GitHub Actions". Then
Actions → "Deploy playground" → "Run workflow". The site appears at
`https://<owner>.github.io/<repo>/`.

## How the pieces fit

| File | What it does |
|---|---|
| `src/index.html`, `src/style.css` | The page. One column on a phone, two on a wider screen. |
| `src/app.js` | Starts Pyodide, loads Allie, and wires up the editor, the buttons and the share link. |
| `src/allie-mode.js` | Syntax highlighting, with word lists from the compiler's own tables. |
| `src/bridge.py` | The Python side: runs a command and returns its output, where each diagnostic is, and each backtest's equity curve. |
| `build.py` | Assembles `dist/`. |

A shared link holds the whole program, compressed with the browser's
own `CompressionStream` and put after `#code=`, so nothing is stored
anywhere: the link is the program.
