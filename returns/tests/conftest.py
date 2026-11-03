from __future__ import annotations

import csv
from collections.abc import Iterable
from pathlib import Path

import pandas as pd
import pytest

from app.universe import Stock
from app.yahoo import OHLC_COLUMNS


def write_stocks(path: Path, rows: Iterable[dict[str, object]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "isin",
        "reuters_symbol",
        "yahoo_symbol",
        "company_name",
        "in_egx70",
        "in_egx100",
        "as_of",
        "enabled",
    ]
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def canonical_rows(stock: Stock, dates: list[str], *, fetched_at: str = "2026-08-31T00:00:00+00:00") -> pd.DataFrame:
    rows = []
    for offset, value in enumerate(dates):
        close = 100.0 + offset
        rows.append(
            {
                "date": value,
                "isin": stock.isin,
                "reuters_symbol": stock.reuters_symbol,
                "yahoo_symbol": stock.yahoo_symbol,
                "open": close - 1,
                "high": close + 1,
                "low": close - 2,
                "close": close,
                "adjusted_close": close,
                "volume": 1000 + offset,
                "currency": "EGP",
                "exchange": "EGX",
                "provider": "yahoo",
                "fetched_at": fetched_at,
            }
        )
    return pd.DataFrame(rows, columns=OHLC_COLUMNS)


@pytest.fixture
def stocks_path(tmp_path: Path) -> Path:
    return write_stocks(
        tmp_path / "stocks.csv",
        [
            {
                "isin": "EG0001",
                "reuters_symbol": "AAA.CA",
                "yahoo_symbol": "AAA.CA",
                "company_name": "Alpha",
                "in_egx70": True,
                "in_egx100": True,
                "as_of": "2026-08-31",
                "enabled": True,
            },
            {
                "isin": "EG0002",
                "reuters_symbol": "BBB.CA",
                "yahoo_symbol": "BBB.CA",
                "company_name": "Beta",
                "in_egx70": True,
                "in_egx100": True,
                "as_of": "2026-08-31",
                "enabled": True,
            },
        ],
    )
