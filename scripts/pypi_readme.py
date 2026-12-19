"""Rewrites README.md's relative links as absolute GitHub links, for the
copy PyPI shows.

On GitHub, `[the case study](docs/case-study.md)` opens the file next to
the README; on PyPI, which has only the README, it's a broken link. The
release workflow runs this on its own checkout just before building, so
every link points at the files *of that release*:

    python scripts/pypi_readme.py v0.2.0     # rewrites README.md in place

Links become `.../blob/<tag>/<path>` and images `raw.githubusercontent.com
/.../<tag>/<path>`, which serves them as images. Absolute links and
`#anchors` are left alone. Never commit the result: the repository's
README keeps its relative links.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPOSITORY = "https://github.com/WoolyBro/Allie"
RAW = "https://raw.githubusercontent.com/WoolyBro/Allie"
README = Path(__file__).resolve().parents[1] / "README.md"

# `[label](target)` or `![alt](target)`; a target has no spaces.
LINK = re.compile(r"(!?)\[([^\]]*)\]\(([^)\s]+)\)")
_ABSOLUTE = re.compile(r"[a-z][a-z0-9+.-]*:", re.IGNORECASE)


def relative_targets(text: str) -> list[str]:
    """Every link and image target that names a file in the repository."""
    return [
        target
        for _, _, target in LINK.findall(text)
        if not _ABSOLUTE.match(target) and not target.startswith("#")
    ]


def absolute(text: str, ref: str) -> str:
    def rewrite(match: re.Match[str]) -> str:
        bang, label, target = match.groups()
        if _ABSOLUTE.match(target) or target.startswith("#"):
            return match[0]
        base = f"{RAW}/{ref}" if bang else f"{REPOSITORY}/blob/{ref}"
        return f"{bang}[{label}]({base}/{target.removeprefix('./')})"

    return LINK.sub(rewrite, text)


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: python scripts/pypi_readme.py TAG", file=sys.stderr)
        return 2
    README.write_text(absolute(README.read_text(encoding="utf-8"), argv[0]), encoding="utf-8")
    print(f"README.md: links pinned to {argv[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
