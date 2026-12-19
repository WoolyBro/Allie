"""Record the README's terminal session: `allie check --audit` catching
the cheat in examples/cheat_demo.qs.

    python scripts/record_demo.py          # or: make recording

Runs the real command and writes two files from its real output:

- docs/media/cheat_demo.cast -- an asciinema v2 recording. Replay it with
  `asciinema play docs/media/cheat_demo.cast`, or turn it into a GIF with
  `agg docs/media/cheat_demo.cast cheat_demo.gif`.
- docs/media/cheat_demo.svg -- the same session as an animated SVG, which
  GitHub shows inline in the README: the command is typed, the output
  appears line by line, and the loop starts again. Readers who ask their
  system for reduced motion see it all at once.

No external tools: the output is captured with subprocess and both files
are written by hand-rolled code below, so the recording can be regenerated
on any machine and checked in CI (tests/unit/test_record_demo.py fails if
the committed files no longer match what the command prints).
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
COMMAND = "allie check --audit examples/cheat_demo.qs"
COLUMNS = 100
TYPE_DELAY = 0.045  # seconds per typed character
LINE_DELAY = 0.07  # seconds between output rows
HOLD = 7.0  # seconds the finished screen stays up before the loop restarts

CHAR_WIDTH = 7.8  # px per column at 13px monospace
ROW_HEIGHT = 18
PADDING = 20

# Colours (GitHub dark): error red, note blue, help green, carets amber.
_STYLES = {
    "error": "#ff7b72",
    "note": "#79c0ff",
    "help": "#7ee787",
    "caret": "#e3b341",
    "plain": "#c9d1d9",
    "prompt": "#7ee787",
}


@dataclass(frozen=True)
class Row:
    text: str
    style: str
    at: float  # seconds into the loop when it appears


def run_command() -> str:
    """The real output, as a terminal would show it (stderr included)."""
    result = subprocess.run(
        [sys.executable, "-m", "allie", *COMMAND.split()[1:]],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout + result.stderr


def _style(line: str) -> str:
    stripped = line.strip()
    if line.startswith(("error:", "look-ahead audit: FAILED")):
        return "error"
    if line.startswith("note:"):
        return "note"
    if stripped.startswith("help:"):
        return "help"
    if stripped and set(stripped) == {"^"}:
        return "caret"
    return "plain"


def screen_rows(output: str) -> list[Row]:
    """Every row of the finished screen, wrapped to COLUMNS like a terminal."""
    typed = len("$ " + COMMAND) * TYPE_DELAY + 0.4
    rows: list[Row] = []
    at = typed
    for line in output.rstrip("\n").split("\n"):
        style = _style(line)
        pieces = textwrap.wrap(line, COLUMNS, drop_whitespace=False, replace_whitespace=False) or [
            ""
        ]
        for piece in pieces:
            rows.append(Row(piece, style, round(at, 3)))
            at += LINE_DELAY
    return rows


def render_cast(rows: list[Row]) -> str:
    """asciinema v2: a JSON header line, then one [time, "o", text] per event."""
    header = {
        "version": 2,
        "width": COLUMNS,
        "height": len(rows) + 2,
        "title": COMMAND,
        "env": {"SHELL": "/bin/zsh", "TERM": "xterm-256color"},
    }
    events: list[list[object]] = [[0.0, "o", "$ "]]
    for i, char in enumerate(COMMAND):
        events.append([round(0.3 + i * TYPE_DELAY, 3), "o", char])
    events.append([round(0.3 + len(COMMAND) * TYPE_DELAY, 3), "o", "\r\n"])
    for row in rows:
        events.append([row.at, "o", row.text + "\r\n"])
    events.append([round(rows[-1].at + HOLD, 3), "o", "$ "])
    return "\n".join(json.dumps(item) for item in [header, *events]) + "\n"


def render_svg(rows: list[Row]) -> str:
    total = rows[-1].at + HOLD
    width = round(COLUMNS * CHAR_WIDTH + 2 * PADDING)
    height = (len(rows) + 1) * ROW_HEIGHT + 2 * PADDING
    keyframes: list[str] = []
    elements: list[str] = []

    def appear(name: str, at: float) -> str:
        start = at / total * 100
        keyframes.append(
            f"@keyframes {name}{{0%,{start:.3f}%{{opacity:0}}"
            f"{start + 0.01:.3f}%,100%{{opacity:1}}}}"
        )
        return f'class="r" style="animation-name:{name}"'

    baseline = PADDING + 13
    prompt = [f'<tspan fill="{_STYLES["prompt"]}">$ </tspan>']
    for i, char in enumerate(COMMAND):
        attrs = appear(f"c{i}", 0.3 + i * TYPE_DELAY)
        prompt.append(f"<tspan {attrs}>{escape(char)}</tspan>")
    elements.append(
        f'<text x="{PADDING}" y="{baseline}" fill="{_STYLES["plain"]}">{"".join(prompt)}</text>'
    )
    for i, row in enumerate(rows, start=1):
        attrs = appear(f"l{i}", row.at)
        weight = ' font-weight="bold"' if row.style == "error" else ""
        elements.append(
            f'<text x="{PADDING}" y="{baseline + i * ROW_HEIGHT}" fill="{_STYLES[row.style]}"'
            f'{weight} {attrs} xml:space="preserve">{escape(row.text)}</text>'
        )
    style = (
        ".r{opacity:0;animation-duration:"
        f"{total:.2f}s;animation-iteration-count:infinite;animation-timing-function:linear}}"
        + "".join(keyframes)
        + "@media (prefers-reduced-motion:reduce){.r{animation:none;opacity:1}}"
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{escape(COMMAND)}">\n'
        f"<title>{escape(COMMAND)}: the look-ahead check and audit catching a cheat</title>\n"
        f"<style>{style}</style>\n"
        f'<rect width="100%" height="100%" rx="8" fill="#0d1117"/>\n'
        f'<g font-family="ui-monospace,SFMono-Regular,Menlo,Consolas,monospace" font-size="13">\n'
        + "\n".join(elements)
        + "\n</g>\n</svg>\n"
    )


def outputs() -> dict[Path, str]:
    rows = screen_rows(run_command())
    media = ROOT / "docs" / "media"
    return {
        media / "cheat_demo.cast": render_cast(rows),
        media / "cheat_demo.svg": render_svg(rows),
    }


def main() -> None:
    for path, text in outputs().items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
