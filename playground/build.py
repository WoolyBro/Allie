"""Assemble the playground in playground/dist/ (`npm run build` runs this,
then bundles src/app.js with esbuild).

    python3 playground/build.py

Standard library only, so it runs with any Python 3.11+. It writes:

- `allie.zip`: the allie package, which Pyodide unpacks and imports in
  the browser -- without allie/codegen, whose LLVM backend can't run
  there.
- `examples.json`: the example programs the picker offers.
- `words.json`: keywords, type names and builtins, for highlighting,
  read from the compiler's own tables so the editor can't fall behind.
- `data/...` and `data.json`: the synthetic price files the examples
  load (the 60-bar fixture and examples/data/), at their repo paths, and
  the list of them -- so they run without fetching market data.
- the static files from src/: index.html, style.css, bridge.py.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DIST = HERE / "dist"
EXAMPLES = (
    "hello_world",
    "blended",
    "cheat_demo",
    "rigor",
    "risk",
    "portfolio",
    "split",
    "walk_forward",
    "snooping_demo",
)
STATIC = ("index.html", "style.css", "bridge.py")
# Repo-relative, as the examples' load(...) calls name them. All synthetic.
DATA = (
    "tests/fixtures/AAPL_sample.csv",
    "examples/data/ACME.csv",
    "examples/data/BOLT.csv",
    "examples/data/CORE.csv",
)

sys.path.insert(0, str(ROOT))
from allie.lexer.keywords import CANONICAL_KEYWORDS  # noqa: E402 -- no numpy needed


def package_zip(target: Path) -> list[str]:
    """Zips allie/ minus codegen and caches; returns the member names."""
    names = []
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted((ROOT / "allie").rglob("*.py")):
            relative = path.relative_to(ROOT)
            if relative.parts[1] == "codegen":
                continue
            bundle.write(path, relative.as_posix())
            names.append(relative.as_posix())
    return names


def builtin_names() -> list[str]:
    """Every registered builtin, found in the stdlib's `register(...)`
    calls -- read as text, so building needs no numpy."""
    names: set[str] = set()
    for path in (ROOT / "allie" / "stdlib").glob("*.py"):
        names.update(re.findall(r'register\(\s*"([A-Za-z_]\w*)"', path.read_text(encoding="utf-8")))
    return sorted(name for name in names if not name.startswith("_"))


def type_names() -> list[str]:
    """The type names a program can write, from the type checker."""
    source = (ROOT / "allie" / "typechecker" / "checker.py").read_text(encoding="utf-8")
    block = re.search(r"_TYPE_NAMES = \((.*?)\)", source, re.DOTALL)
    assert block is not None, "allie/typechecker/checker.py no longer has _TYPE_NAMES"
    return re.findall(r'"(\w+)"', block.group(1))


def build(dist: Path = DIST) -> None:
    if dist.exists():
        shutil.rmtree(dist)
    (dist / "data").mkdir(parents=True)
    package_zip(dist / "allie.zip")
    examples = {
        name: (ROOT / "examples" / f"{name}.qs").read_text(encoding="utf-8") for name in EXAMPLES
    }
    (dist / "examples.json").write_text(json.dumps(examples, indent=1), encoding="utf-8")
    words = {
        "keywords": sorted(CANONICAL_KEYWORDS),
        "types": type_names(),
        "builtins": builtin_names(),
    }
    (dist / "words.json").write_text(json.dumps(words, indent=1), encoding="utf-8")
    for relative in DATA:
        target = dist / "data" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / relative, target)
    (dist / "data.json").write_text(json.dumps(list(DATA)), encoding="utf-8")
    for name in STATIC:
        shutil.copy(HERE / "src" / name, dist / name)
    print(f"built {dist}")


if __name__ == "__main__":
    build()
