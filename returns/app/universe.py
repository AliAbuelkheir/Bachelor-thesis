from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path


UNIVERSE_FLAGS = {
    "egx70": "in_egx70",
    "egx100": "in_egx100",
}
REQUIRED_COLUMNS = {
    "isin",
    "reuters_symbol",
    "yahoo_symbol",
    "company_name",
    "in_egx70",
    "in_egx100",
    "as_of",
    "enabled",
}


class UniverseError(ValueError):
    """Raised when a requested local stock universe cannot be used."""


@dataclass(frozen=True)
class Stock:
    isin: str
    reuters_symbol: str
    yahoo_symbol: str
    company_name: str
    in_egx70: bool
    in_egx100: bool
    as_of: str
    enabled: bool


def _parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    raise UniverseError(f"Invalid boolean value in stock universe: {value!r}")


def load_stocks(path: Path) -> list[Stock]:
    if not path.exists():
        raise UniverseError(f"Stock universe file does not exist: {path}")

    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        missing = REQUIRED_COLUMNS.difference(reader.fieldnames or [])
        if missing:
            raise UniverseError(f"Stock universe is missing columns: {sorted(missing)}")
        stocks = [
            Stock(
                isin=row["isin"].strip(),
                reuters_symbol=row["reuters_symbol"].strip(),
                yahoo_symbol=row["yahoo_symbol"].strip(),
                company_name=row["company_name"].strip(),
                in_egx70=_parse_bool(row["in_egx70"]),
                in_egx100=_parse_bool(row["in_egx100"]),
                as_of=row["as_of"].strip(),
                enabled=_parse_bool(row["enabled"]),
            )
            for row in reader
        ]

    if not stocks:
        raise UniverseError("Stock universe file is empty.")
    if any(not stock.isin or not stock.yahoo_symbol for stock in stocks):
        raise UniverseError("Every stock requires non-empty ISIN and Yahoo symbols.")
    if len({stock.isin for stock in stocks}) != len(stocks):
        raise UniverseError("Stock universe contains duplicate ISIN values.")
    if len({stock.yahoo_symbol for stock in stocks}) != len(stocks):
        raise UniverseError("Stock universe contains duplicate Yahoo symbols.")
    return stocks


def stocks_for_universe(path: Path, universe: str) -> list[Stock]:
    flag = UNIVERSE_FLAGS.get(universe.lower())
    if flag is None:
        raise UniverseError(f"Unknown universe: {universe}")
    stocks = [stock for stock in load_stocks(path) if stock.enabled and getattr(stock, flag)]
    if not stocks:
        raise UniverseError(f"Universe has no enabled stocks: {universe}")
    return stocks


def universe_summaries(path: Path) -> list[dict[str, object]]:
    stocks = load_stocks(path)
    summaries = []
    for universe, flag in UNIVERSE_FLAGS.items():
        members = [stock for stock in stocks if stock.enabled and getattr(stock, flag)]
        summaries.append(
            {
                "universe": universe,
                "enabled_stock_count": len(members),
                "as_of": max((stock.as_of for stock in members), default=""),
            }
        )
    return summaries
