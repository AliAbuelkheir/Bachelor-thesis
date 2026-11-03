from datetime import datetime, timezone

import pandas as pd
import pytest

from app.universe import Stock
from app.yahoo import YahooDataError, normalize_yahoo_history


STOCK = Stock(
    isin="EGS60121C018",
    reuters_symbol="COMI.CA",
    yahoo_symbol="COMI.CA",
    company_name="Commercial International Bank-Egypt",
    in_egx70=False,
    in_egx100=True,
    as_of="2026-08-31",
    enabled=True,
)


def test_normalize_yahoo_history_keeps_inclusive_dates_and_last_duplicate() -> None:
    index = pd.to_datetime(["2026-08-02", "2026-08-03", "2026-08-03"])
    history = pd.DataFrame(
        {
            "Open": [99.0, 100.0, 101.0],
            "High": [102.0, 103.0, 104.0],
            "Low": [98.0, 99.0, 100.0],
            "Close": [101.0, 102.0, 103.0],
            "Adj Close": [101.0, 102.0, 103.0],
            "Volume": [1000, 1100, 1200],
        },
        index=index,
    )

    result = normalize_yahoo_history(
        STOCK,
        history,
        {"currency": "EGP", "fullExchangeName": "EGX"},
        fetched_at=datetime(2026, 8, 31, tzinfo=timezone.utc),
    )

    assert result["date"].tolist() == ["2026-08-02", "2026-08-03"]
    assert result.loc[result["date"].eq("2026-08-03"), "close"].item() == 103.0
    assert set(result["currency"]) == {"EGP"}
    assert set(result["exchange"]) == {"EGX"}


def test_normalize_yahoo_history_rejects_incomplete_bars() -> None:
    history = pd.DataFrame(
        {
            "Open": [100.0],
            "High": [99.0],
            "Low": [98.0],
            "Close": [101.0],
            "Adj Close": [101.0],
        },
        index=pd.to_datetime(["2026-08-03"]),
    )

    with pytest.raises(YahooDataError, match="no complete"):
        normalize_yahoo_history(STOCK, history)
