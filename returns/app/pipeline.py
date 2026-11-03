from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

from .schemas import FailedSymbol, FetchSummary
from .store import upsert_ohlc
from .universe import Stock, stocks_for_universe


StockFetcher = Callable[[Stock, date, date], pd.DataFrame]


def fetch_and_store(
    *,
    universe: str,
    start_date: date,
    end_date: date,
    stocks_path: Path,
    ohlc_path: Path,
    fetcher: StockFetcher,
    max_workers: int,
) -> FetchSummary:
    stocks = stocks_for_universe(stocks_path, universe)
    successes: list[pd.DataFrame] = []
    failures: list[FailedSymbol] = []

    with ThreadPoolExecutor(max_workers=min(max_workers, len(stocks))) as executor:
        futures = {executor.submit(fetcher, stock, start_date, end_date): stock for stock in stocks}
        for future in as_completed(futures):
            stock = futures[future]
            try:
                frame = future.result()
                if frame.empty:
                    raise ValueError("Provider returned no usable OHLC rows.")
                successes.append(frame)
            except Exception as exc:
                failures.append(FailedSymbol(yahoo_symbol=stock.yahoo_symbol, reason=str(exc)))

    fetched_at = datetime.now(timezone.utc)
    rows_written = 0
    date_min = None
    date_max = None
    if successes:
        combined = pd.concat(successes, ignore_index=True)
        rows_written = upsert_ohlc(ohlc_path, combined)
        dates = pd.to_datetime(combined["date"], errors="raise")
        date_min = dates.min().date()
        date_max = dates.max().date()

    succeeded = len(successes)
    status = "failed" if succeeded == 0 else "partial" if failures else "complete"
    return FetchSummary(
        status=status,
        universe=universe,
        requested_symbol_count=len(stocks),
        succeeded_symbol_count=succeeded,
        failed_symbol_count=len(failures),
        failed_symbols=sorted(failures, key=lambda failure: failure.yahoo_symbol),
        rows_written=rows_written,
        date_min=date_min,
        date_max=date_max,
        output_path=str(ohlc_path),
        fetched_at=fetched_at,
    )
