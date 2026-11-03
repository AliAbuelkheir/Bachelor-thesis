from pathlib import Path

from app.config import STOCKS_PATH
from app.universe import load_stocks, stocks_for_universe, universe_summaries


def test_official_snapshot_membership_counts_and_identity() -> None:
    stocks = load_stocks(STOCKS_PATH)
    egx70 = stocks_for_universe(STOCKS_PATH, "egx70")
    egx100 = stocks_for_universe(STOCKS_PATH, "egx100")

    assert len(stocks) == 101
    assert len(egx70) == 70
    assert len(egx100) == 101
    assert {stock.isin for stock in egx70} <= {stock.isin for stock in egx100}
    assert len({stock.isin for stock in stocks}) == len(stocks)
    assert len({stock.yahoo_symbol for stock in stocks}) == len(stocks)
    assert all(stock.yahoo_symbol.endswith(".CA") for stock in stocks)


def test_verified_yahoo_aliases_are_preserved() -> None:
    stocks = load_stocks(STOCKS_PATH)
    yahoo_by_isin = {stock.isin: stock.yahoo_symbol for stock in stocks}

    expected_aliases = {
        "EGS7D5P1C019": "EGS7D5P1C019.CA",
        "EGS65R01C015": "EGS65R01C015.CA",
        "EGS21351C019": "EGS21351C019.CA",
        "EGS213S1C010": "EGS213S1C010.CA",
        "EGS22171C010": "EGS22171C010.CA",
        "EGS02291C010": "EGS02291C010.CA",
        "EGS21EB1C011": "EGS21EB1C011.CA",
        "EGS490S1C014": "EGS490S1C014.CA",
        "EGS505Z1C018": "EGS505Z1C018.CA",
    }
    assert {isin: yahoo_by_isin[isin] for isin in expected_aliases} == expected_aliases


def test_universe_summaries_expose_snapshot_date() -> None:
    summaries = universe_summaries(STOCKS_PATH)

    assert summaries == [
        {"universe": "egx70", "enabled_stock_count": 70, "as_of": "2026-08-31"},
        {"universe": "egx100", "enabled_stock_count": 101, "as_of": "2026-08-31"},
    ]
