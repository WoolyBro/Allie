"""scripts/fetch_data.py: every source layout becomes load()'s layout,
and the validator reports what's wrong with a file. No network: the
`nugent` route is fed a zip built here."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import sys
import zipfile
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from allie.stdlib.io import load

_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def fetch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    spec = importlib.util.spec_from_file_location("fetch_data", _ROOT / "scripts" / "fetch_data.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "DATA", tmp_path / "data")
    (tmp_path / "data").mkdir()
    return module


_LAYOUTS = {
    "stooq": (
        "Date,Open,High,Low,Close,Volume\n"
        "2024-01-02,10,11,9,10.5,100\n2024-01-03,10.5,12,10,11.5,200\n"
    ),
    "yahoo": (
        "Date,Open,High,Low,Close,Adj Close,Volume\n"
        "2024-01-02,10,11,9,10.5,5.25,100\n2024-01-03,10.5,12,10,11.5,5.75,200\n"
    ),
    "nasdaq": (
        "Date,Close/Last,Volume,Open,High,Low\n"
        "01/03/2024,$11.50,200,$10.50,$12.00,$10.00\n01/02/2024,$10.50,100,$10.00,$11.00,$9.00\n"
    ),
    "nugent": (
        "date,open,high,low,close,volume,Name\n"
        "2024-01-02,10,11,9,10.5,100,X\n2024-01-03,10.5,12,10,11.5,200,X\n"
    ),
}


@pytest.mark.parametrize("layout", sorted(_LAYOUTS))
def test_every_layout_becomes_one_load_can_read(
    fetch: ModuleType, tmp_path: Path, layout: str
) -> None:
    source, target = tmp_path / "in.csv", tmp_path / "out.csv"
    source.write_text(_LAYOUTS[layout], encoding="utf-8")
    fetch.normalise(source, target)
    header = target.read_text(encoding="utf-8").splitlines()[0]
    assert header.startswith("date,open,high,low,close,volume")
    prices = load(str(target))
    assert [str(d)[:10] for d in prices.dates] == ["2024-01-02", "2024-01-03"]
    expected = [5.25, 5.75] if layout == "yahoo" else [10.5, 11.5]  # Yahoo's is adjusted
    np.testing.assert_allclose(prices.close.data, expected)
    np.testing.assert_allclose(prices.volume.data, [100, 200])


def test_import_finds_files_by_ticker(fetch: ModuleType, tmp_path: Path) -> None:
    folder = tmp_path / "downloads"
    folder.mkdir()
    (folder / "AAPL.csv").write_text(_LAYOUTS["stooq"], encoding="utf-8")
    (folder / "msft.us.txt").write_text(_LAYOUTS["stooq"], encoding="utf-8")
    assert fetch.import_dir(folder, ("AAPL", "MSFT", "NVDA")) == ["AAPL", "MSFT"]
    assert (fetch.DATA / "MSFT.csv").exists()
    assert "AAPL, MSFT" in (fetch.DATA / "SOURCE.md").read_text(encoding="utf-8")


def _write(path: Path, rows: list[str]) -> Path:
    path.write_text("date,open,high,low,close,volume\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_a_clean_file_has_no_problems(fetch: ModuleType, tmp_path: Path) -> None:
    report = fetch.validate(
        _write(tmp_path / "OK.csv", ["2024-01-02,10,11,9,10,5", "2024-01-03,10,11,9,10.2,5"])
    )
    assert (report.bars, report.first, report.last) == (2, "2024-01-02", "2024-01-03")
    assert report.errors == [] and report.notes == []


@pytest.mark.parametrize(
    ("rows", "kind", "fragment"),
    [
        (["2024-01-02,10,11,9,10,5", "2024-01-03,10,11,9,0,5"], "errors", "at or below 0"),
        (["2024-01-02,10,11,9,10,5", "2024-01-02,10,11,9,10,5"], "errors", "repeats the date"),
        (["2024-01-02,10,11,9,10,5", "2024-01-03,10,11,9,,5"], "notes", "missing values: close 1"),
        (["2024-01-02,10,9,9,10,5"], "notes", "high below"),
        (["2024-01-02,10,11,9,10,5", "2024-01-12,10,11,9,10,5"], "notes", "longest 10"),
        (
            ["2024-01-02,100,101,99,100,5", "2024-01-03,25,26,24,25.1,20"],
            "notes",
            "split on 2024-01-03",
        ),
    ],
    ids=["non-positive", "duplicate", "missing", "high-low", "gap", "split"],
)
def test_the_validator_reports_each_problem(
    fetch: ModuleType, tmp_path: Path, rows: list[str], kind: str, fragment: str
) -> None:
    report = fetch.validate(_write(tmp_path / "X.csv", rows))
    assert any(fragment in item for item in getattr(report, kind)), report


def test_check_writes_a_table_and_fails_on_errors(fetch: ModuleType) -> None:
    _write(fetch.DATA / "AAPL.csv", ["2024-01-02,10,11,9,10,5", "2024-01-03,10,11,9,10.2,5"])
    assert fetch.check(("AAPL", "MSFT"))
    table = (fetch.DATA / "VALIDATION.md").read_text(encoding="utf-8")
    assert (
        "| AAPL | 2 | 2024-01-02 | 2024-01-03 | none |" in table and "Not in data/: MSFT" in table
    )
    _write(fetch.DATA / "AAPL.csv", ["2024-01-02,10,11,9,-1,5"])
    assert not fetch.check(("AAPL",))


def test_the_nugent_route_unpacks_and_records_its_source(
    fetch: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        bundle.writestr("individual_stocks_5yr/AAPL_data.csv", _LAYOUTS["nugent"])
        bundle.writestr("individual_stocks_5yr/XRX_data.csv", _LAYOUTS["nugent"])
    payload = buffer.getvalue()

    class Response(io.BytesIO):
        def __enter__(self) -> Response:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

    monkeypatch.setattr(fetch.urllib.request, "urlopen", lambda *a, **k: Response(payload))
    assert fetch.fetch_nugent(("AAPL", "MSFT")) == ["AAPL"]
    np.testing.assert_allclose(load(str(fetch.DATA / "AAPL.csv")).close.data, [10.5, 11.5])
    source = (fetch.DATA / "SOURCE.md").read_text(encoding="utf-8")
    assert hashlib.sha256(payload).hexdigest() in source and "private research only" in source
