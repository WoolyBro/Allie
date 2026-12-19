"""Get daily prices for the case study, and check them.

    python scripts/fetch_data.py import DIR    # CSVs you downloaded yourself
    python scripts/fetch_data.py nugent        # a public S&P 500 dataset, 2013-2018
    python scripts/fetch_data.py check         # validate what is already in data/

Every route writes `data/<SYMBOL>.csv` in the layout `load()` reads --
`date,open,high,low,close,volume` (plus `adj_close` when the source has
one), ISO dates, oldest first -- and then validates every file. `data/`
is git-ignored: market data stays on the machine that fetched it and is
never committed, because none of the sources below licenses
redistribution.

## Where the data can come from, and on what terms

Checked in December 2026; terms change, so read them again before
relying on this.

- **Files you download yourself** (`import`). The cleanest route: you
  choose the source and accept its terms. Name each file after its
  ticker (`AAPL.csv`, or Stooq's `aapl.us.txt`). The layouts of Stooq,
  Yahoo Finance and Nasdaq.com's "Download data" button are recognised.
- **Cam Nugent's S&P 500 dataset** (`nugent`): daily prices for the S&P
  500 stocks over five years, February 2013 to February 2018, published
  as a zip in https://github.com/CNuge/kaggle-code (MIT-licensed code).
  No account is needed. The author's script collected it from Yahoo
  Finance, and no licence for the data itself is stated, so it is used
  here for private research only. The download's SHA-256 is recorded in
  `data/SOURCE.md`.
- **Not used, and why.** Stooq now answers scripts with a browser check.
  Yahoo Finance's terms forbid automated downloading. Tiingo's free plan
  forbids saving its data to disk at all. Alpha Vantage's free key
  returns only the latest 100 days.

## What "valid" means

A file must load with `load()` (so dates parse, are unique and in order,
and every cell is a number or a missing value) and have no price at or
below zero. Everything else is reported, not rejected: missing values,
bars whose high is below their open or close, gaps of more than four
calendar days (a long weekend is four), and one-day moves that look like
an unadjusted stock split (close falling to 1/2, 1/3, 1/4, ... of the
previous close, or rising to 2x, 3x, ...).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import sys
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from allie.runtime.errors import AllieRuntimeError  # noqa: E402
from allie.stdlib.io import load  # noqa: E402

DATA = ROOT / "data"
# Large, liquid US stocks from different industries, all in both routes.
SYMBOLS = ("AAPL", "MSFT", "AMZN", "GOOGL", "NVDA", "JPM", "JNJ", "XOM", "PG", "WMT")
NUGENT_URL = (
    "https://raw.githubusercontent.com/CNuge/kaggle-code/master/stock_data/"
    "individual_stocks_5yr.zip"
)

# Header spellings each source uses, mapped to load()'s column names.
_COLUMNS = {
    "date": "date",
    "open": "open",
    "high": "high",
    "low": "low",
    "close": "close",
    "close/last": "close",  # Nasdaq.com
    "volume": "volume",
    "adj close": "adj_close",  # Yahoo
    "adj_close": "adj_close",
    "adjusted close": "adj_close",
}
_OUTPUT = ("date", "open", "high", "low", "close", "volume", "adj_close")
_SPLITS = (2, 3, 4, 5, 7, 8, 10, 15, 20)


# ---- normalising one file ----


def normalise(source: Path, target: Path) -> None:
    """Rewrites a CSV in any recognised layout as `load()`'s layout."""
    with source.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))
    if not rows:
        raise ValueError(f"{source.name} is empty")
    names = [_COLUMNS.get(cell.strip().lower()) for cell in rows[0]]
    missing = {"date", "open", "high", "low", "close", "volume"} - set(names)
    if missing:
        raise ValueError(f"{source.name}: no column for {', '.join(sorted(missing))}")
    keep = [name for name in _OUTPUT if name in names]
    records = []
    for row in rows[1:]:
        if not "".join(row).strip():
            continue
        cells = {name: row[i].strip() for i, name in enumerate(names) if name and i < len(row)}
        record = {name: _number(cells.get(name, "")) for name in keep if name != "date"}
        record["date"] = _iso_date(cells["date"])
        records.append(record)
    records.sort(key=lambda record: record["date"])
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(keep)
        writer.writerows([record[name] for name in keep] for record in records)


def _number(text: str) -> str:
    """`$182.31` and `1,234` as plain numbers; anything else as it is,
    for `load()` to judge."""
    return text.replace("$", "").replace(",", "")


def _iso_date(text: str) -> str:
    """ISO already, or Nasdaq.com's MM/DD/YYYY (US order, its only
    format)."""
    text = text.split(" ")[0]
    if "/" in text and len(text.split("/")[2]) == 4:
        month, day, year = text.split("/")
        return dt.date(int(year), int(month), int(day)).isoformat()
    return text


# ---- the two ways in ----


def import_dir(folder: Path, symbols: tuple[str, ...]) -> list[str]:
    """Normalises each symbol's file from `folder` into data/."""
    found: dict[str, Path] = {}
    for candidate in folder.iterdir():
        name = candidate.name.lower()
        found[name.removesuffix(".csv").removesuffix(".txt").removesuffix(".us")] = candidate
    imported = []
    for symbol in symbols:
        source = found.get(symbol.lower())
        if source is None:
            print(f"  {symbol}: no {symbol}.csv in {folder}, skipped")
            continue
        normalise(source, DATA / f"{symbol}.csv")
        imported.append(symbol)
    _write_source(f"Imported from {folder} on {dt.date.today()}: {', '.join(imported)}.")
    return imported


def fetch_nugent(symbols: tuple[str, ...]) -> list[str]:
    """Downloads the Nugent zip (about 10 MB) and imports the symbols."""
    print(f"  downloading {NUGENT_URL}")
    request = urllib.request.Request(NUGENT_URL, headers={"User-Agent": "allie-fetch-data"})
    with urllib.request.urlopen(request, timeout=120) as response:  # noqa: S310
        payload = response.read()
    digest = hashlib.sha256(payload).hexdigest()
    with tempfile.TemporaryDirectory() as scratch:
        archive = Path(scratch) / "stocks.zip"
        archive.write_bytes(payload)
        with zipfile.ZipFile(archive) as bundle:
            names = {Path(name).name: name for name in bundle.namelist()}
            folder = Path(scratch) / "csv"
            folder.mkdir()
            for symbol in symbols:
                member = names.get(f"{symbol}_data.csv")
                if member is not None:
                    (folder / f"{symbol}.csv").write_bytes(bundle.read(member))
        imported = import_dir(folder, symbols)
    _write_source(
        f"Cam Nugent's S&P 500 dataset, {NUGENT_URL}, downloaded {dt.date.today()}, "
        f"SHA-256 {digest}. Collected from Yahoo Finance by the author; no data "
        f"licence stated, so for private research only. Symbols: {', '.join(imported)}."
    )
    return imported


def _write_source(text: str) -> None:
    (DATA / "SOURCE.md").write_text(f"# Where data/ came from\n\n{text}\n", encoding="utf-8")


# ---- validation ----


@dataclass
class Report:
    symbol: str
    bars: int = 0
    first: str = ""
    last: str = ""
    errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def validate(path: Path) -> Report:
    """Everything worth knowing about one file before trusting it."""
    report = Report(path.stem)
    try:
        prices = load(str(path))
    except AllieRuntimeError as error:
        report.errors.append(str(error))
        return report
    close = prices.close.data
    report.bars = len(close)
    report.first, report.last = (str(day)[:10] for day in prices.dates[[0, -1]])
    columns = {name: getattr(prices, name).data for name in ("open", "high", "low", "close")}
    for name, values in columns.items():
        present = values[np.isfinite(values)]
        if np.any(present <= 0):
            report.errors.append(f"{name} has {int(np.sum(present <= 0))} price(s) at or below 0")
    blank = {name: int(np.sum(~np.isfinite(v))) for name, v in columns.items()}
    if any(blank.values()):
        report.notes.append(
            "missing values: " + ", ".join(f"{n} {c}" for n, c in blank.items() if c)
        )
    high, low, open_ = columns["high"], columns["low"], columns["open"]
    with np.errstate(invalid="ignore"):
        bad = np.sum((high < np.maximum(open_, close)) | (low > np.minimum(open_, close)))
    if bad:
        report.notes.append(f"{int(bad)} bar(s) with a high below the open/close or a low above it")
    gaps = np.diff(prices.dates).astype("timedelta64[D]").astype(int)
    long_gaps = gaps[gaps > 4]
    if len(long_gaps):
        report.notes.append(f"{len(long_gaps)} gap(s) over 4 days, longest {int(long_gaps.max())}")
    for day in _suspected_splits(close, prices.dates):
        report.notes.append(f"possible unadjusted split on {day}")
    return report


def _suspected_splits(close: np.ndarray, dates: np.ndarray) -> list[str]:
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = close[1:] / close[:-1]
    suspects = []
    for i, r in enumerate(ratio):
        if not np.isfinite(r):
            continue
        for k in _SPLITS:
            if abs(r - 1 / k) < 0.03 / k or abs(r - k) < 0.03 * k:
                suspects.append(str(dates[i + 1])[:10])
                break
    return suspects


def check(symbols: tuple[str, ...]) -> bool:
    """Validates data/; prints a table and writes data/VALIDATION.md."""
    reports = [validate(DATA / f"{s}.csv") for s in symbols if (DATA / f"{s}.csv").exists()]
    lines = ["| Symbol | Bars | From | To | Problems |", "|---|---|---|---|---|"]
    for r in reports:
        problems = "; ".join(r.errors + r.notes) or "none"
        lines.append(f"| {r.symbol} | {r.bars} | {r.first} | {r.last} | {problems} |")
    absent = [s for s in symbols if not (DATA / f"{s}.csv").exists()]
    if absent:
        lines.append(f"\nNot in data/: {', '.join(absent)}")
    table = "\n".join(lines)
    print(table)
    (DATA / "VALIDATION.md").write_text(f"# Validation\n\n{table}\n", encoding="utf-8")
    return bool(reports) and not any(r.errors for r in reports)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("route", choices=("import", "nugent", "check"))
    parser.add_argument("folder", nargs="?", type=Path, help="for import: where your CSVs are")
    parser.add_argument("--symbols", default=",".join(SYMBOLS), help="comma-separated tickers")
    args = parser.parse_args(argv)
    symbols = tuple(s.strip().upper() for s in args.symbols.split(",") if s.strip())
    DATA.mkdir(exist_ok=True)
    if args.route == "import":
        if args.folder is None or not args.folder.is_dir():
            parser.error("import needs the folder your CSVs are in")
        import_dir(args.folder, symbols)
    elif args.route == "nugent":
        fetch_nugent(symbols)
    return 0 if check(symbols) else 1


if __name__ == "__main__":
    raise SystemExit(main())
