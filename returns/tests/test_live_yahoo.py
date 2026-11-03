from __future__ import annotations

import os
from datetime import date

import pytest

from app.universe import Stock
from app.yahoo import fetch_yahoo_stock


pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.getenv("RUN_LIVE_OHLC_TESTS") != "1", reason="Set RUN_LIVE_OHLC_TESTS=1 to run."),
]


def test_comi_returns_egx_egp_daily_ohlc() -> None:
    stock = Stock(
        isin="EGS60121C018",
        reuters_symbol="COMI.CA",
        yahoo_symbol="COMI.CA",
        company_name="Commercial International Bank-Egypt",
        in_egx70=False,
        in_egx100=True,
        as_of="2026-08-31",
        enabled=True,
    )

    rows = fetch_yahoo_stock(stock, date(2026, 8, 2), date(2026, 8, 6))

    assert not rows.empty
    assert set(rows["currency"]) == {"EGP"}
    assert all("EGX" in exchange.upper() for exchange in rows["exchange"])
    assert rows[["open", "high", "low", "close", "adjusted_close"]].notna().all().all()
