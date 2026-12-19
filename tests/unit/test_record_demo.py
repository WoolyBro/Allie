"""The README's terminal recording shows what the command really prints.

scripts/record_demo.py writes docs/media/cheat_demo.{cast,svg} from a
real run of `allie check --audit examples/cheat_demo.qs`. If the
diagnostics change, these files go stale silently -- so this regenerates
them in memory and compares. Fix a failure with `make recording`.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import xml.dom.minidom
from pathlib import Path
from types import ModuleType

_ROOT = Path(__file__).resolve().parents[2]


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "record_demo", _ROOT / "scripts" / "record_demo.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # @dataclass looks its module up here
    spec.loader.exec_module(module)
    return module


def test_the_committed_recording_matches_a_fresh_run() -> None:
    for path, fresh in _script().outputs().items():
        committed = path.read_text(encoding="utf-8")
        assert committed == fresh, f"{path.name} is stale: run `make recording`"


def test_the_recording_is_valid_asciinema_and_svg() -> None:
    lines = (_ROOT / "docs" / "media" / "cheat_demo.cast").read_text(encoding="utf-8").splitlines()
    header = json.loads(lines[0])
    assert header["version"] == 2 and header["width"] == 100
    events = [json.loads(line) for line in lines[1:]]
    times = [event[0] for event in events]
    assert times == sorted(times)  # a player needs them in order
    text = "".join(event[2] for event in events)
    assert "look-ahead bias" in text and "look-ahead audit: FAILED" in text
    svg = xml.dom.minidom.parse(str(_ROOT / "docs" / "media" / "cheat_demo.svg"))
    assert svg.documentElement.getAttribute("role") == "img"
    assert "prefers-reduced-motion" in svg.getElementsByTagName("style")[0].firstChild.data
