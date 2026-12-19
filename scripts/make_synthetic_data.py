"""Writes the synthetic price files the multi-asset examples use.

    python scripts/make_synthetic_data.py          # writes examples/data/*.csv

Three made-up tickers -- ACME, BOLT and CORE -- so no one mistakes them
for real market data, which can't be redistributed here (see
scripts/fetch_data.py for how real data is used: downloaded at run time,
never committed). Each is a seeded random walk in log prices, so the
files are the same on every machine and every run.

CORE is deliberately awkward, to exercise the portfolio's policy for
missing bars (allie/quant/portfolio.py): it lists 30 trading days after
the others and has a handful of days with no bar.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "examples" / "data"
START = np.datetime64("2021-01-04")
DAYS = 756  # three years of weekdays

# ticker: (seed, starting price, drift per day, volatility per day)
TICKERS = {
    "ACME": (11, 120.0, 0.0006, 0.018),
    "BOLT": (23, 45.0, 0.0002, 0.025),
    "CORE": (37, 300.0, 0.0004, 0.012),
}


def weekdays(start: np.datetime64, count: int) -> np.ndarray:
    return np.busday_offset(start, np.arange(count), roll="forward")


def walk(seed: int, price: float, drift: float, vol: float, n: int) -> list[list[object]]:
    rng = np.random.default_rng(seed)
    closes = price * np.exp(np.cumsum(drift + vol * rng.standard_normal(n)))
    opens = np.concatenate([[price], closes[:-1]]) * np.exp(0.002 * rng.standard_normal(n))
    spread = np.abs(vol * rng.standard_normal(n)) * closes
    highs = np.maximum(opens, closes) + spread
    lows = np.minimum(opens, closes) - spread
    volume = rng.integers(500_000, 5_000_000, n)
    return [
        [round(o, 2), round(h, 2), round(lo, 2), round(c, 2), int(v)]
        for o, h, lo, c, v in zip(opens, highs, lows, closes, volume, strict=True)
    ]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    dates = weekdays(START, DAYS)
    for ticker, (seed, price, drift, vol) in TICKERS.items():
        keep = np.ones(DAYS, dtype=bool)
        if ticker == "CORE":
            keep[:30] = False  # lists later
            keep[[200, 201, 350, 500, 640]] = False  # and misses a few days
        rows = walk(seed, price, drift, vol, int(keep.sum()))
        path = OUT / f"{ticker}.csv"
        with path.open("w", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(["date", "open", "high", "low", "close", "volume"])
            for date, row in zip(dates[keep], rows, strict=True):
                writer.writerow([str(date), *row])
        print(f"wrote {path.relative_to(OUT.parents[1])} ({len(rows)} bars)")


if __name__ == "__main__":
    main()
