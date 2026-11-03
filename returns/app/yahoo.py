from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Any

import pandas as pd
import yfinance as yf

from .config import YAHOO_TIMEOUT_SECONDS
from .universe import Stock


OHLC_COLUMNS = [
    "date",
    "isin",
    "reuters_symbol",
    "yahoo_symbol",
    "open",
    "high",
    "low",
    "close",
    "adjusted_close",
    "volume",
    "currency",
    "exchange",
    "provider",
    "fetched_at",
]


class YahooDataError(RuntimeError):
    """Raised when Yahoo returns no usable daily OHLC bars for a stock."""


def normalize_yahoo_history(
    stock: Stock,
    history: pd.DataFrame,
    metadata: dict[str, Any] | None = None,
    *,
    fetched_at: datetime | None = None,
) -> pd.DataFrame:
    if history.empty:
        raise YahooDataError("Yahoo returned no history.")

    required = ["Open", "High", "Low", "Close", "Adj Close"]
    missing = [column for column in required if column not in history.columns]
    if missing:
        raise YahooDataError(f"Yahoo history is missing columns: {missing}")

    dates = pd.to_datetime(history.index, errors="coerce")
    if getattr(dates, "tz", None) is not None:
        dates = dates.tz_localize(None)

    volume_source = history["Volume"] if "Volume" in history.columns else pd.Series(0, index=history.index)
    normalized = pd.DataFrame(
        {
            "date": dates,
            "open": pd.to_numeric(history["Open"], errors="coerce").to_numpy(),
            "high": pd.to_numeric(history["High"], errors="coerce").to_numpy(),
            "low": pd.to_numeric(history["Low"], errors="coerce").to_numpy(),
            "close": pd.to_numeric(history["Close"], errors="coerce").to_numpy(),
            "adjusted_close": pd.to_numeric(history["Adj Close"], errors="coerce").to_numpy(),
            "volume": pd.to_numeric(volume_source, errors="coerce").fillna(0).to_numpy(),
        }
    )
    normalized = normalized.dropna(subset=["date", "open", "high", "low", "close", "adjusted_close"])
    normalized = normalized.loc[
        (normalized["high"] >= normalized[["open", "close", "low"]].max(axis=1))
        & (normalized["low"] <= normalized[["open", "close", "high"]].min(axis=1))
    ].copy()
    normalized["date"] = normalized["date"].dt.strftime("%Y-%m-%d")
    normalized = normalized.drop_duplicates(subset=["date"], keep="last")
    if normalized.empty:
        raise YahooDataError("Yahoo returned no complete, internally consistent OHLC bars.")

    metadata = metadata or {}
    normalized.insert(1, "isin", stock.isin)
    normalized.insert(2, "reuters_symbol", stock.reuters_symbol)
    normalized.insert(3, "yahoo_symbol", stock.yahoo_symbol)
    normalized["currency"] = str(metadata.get("currency") or "EGP")
    normalized["exchange"] = str(metadata.get("fullExchangeName") or metadata.get("exchangeName") or "EGX")
    normalized["provider"] = "yahoo"
    timestamp = fetched_at or datetime.now(timezone.utc)
    normalized["fetched_at"] = timestamp.isoformat()
    return normalized[OHLC_COLUMNS].sort_values("date").reset_index(drop=True)


def fetch_yahoo_stock(stock: Stock, start_date: date, end_date: date) -> pd.DataFrame:
    ticker = yf.Ticker(stock.yahoo_symbol)
    history = ticker.history(
        start=start_date.isoformat(),
        end=(end_date + timedelta(days=1)).isoformat(),
        interval="1d",
        auto_adjust=False,
        actions=False,
        timeout=YAHOO_TIMEOUT_SECONDS,
        raise_errors=True,
    )
    metadata = ticker.get_history_metadata() or {}
    return normalize_yahoo_history(stock, history, metadata)
