from datetime import date, datetime, timezone
from decimal import Decimal
import unittest
from unittest.mock import Mock, patch

import requests

from sources import (
    Bar,
    History,
    Instrument,
    JsonClient,
    SourceError,
    discover,
    egx_rows,
    fetch_egx,
    fetch_prices,
    fetch_yahoo,
    parse_yahoo,
)

STOCK = Instrument("EGS60121C018", "COMI.CA", "CIB", "stock", "EGP")
ETF = Instrument("EGS69491M015", "EGX30ETF.CA", "EGX 30 INDEX ETF", "etf", "EGP")
DAY = date(2026, 9, 24)


def listed(item, schedule="Egyptian securities-Stocks"):
    return {
        "isin": item.isin,
        "reuters": item.symbol,
        "name": item.name,
        "curr": "L.E",
        "schedule": schedule,
    }


def response(rows):
    return {"success": True, "data": rows, "totalCount": len(rows)}


def yahoo(symbol=STOCK.symbol):
    return {
        "chart": {
            "error": None,
            "result": [
                {
                    "meta": {
                        "symbol": symbol,
                        "exchangeName": "CAI",
                        "currency": "EGP",
                        "exchangeTimezoneName": "Africa/Cairo",
                    },
                    "timestamp": [
                        int(datetime(2026, 9, 24, 9, tzinfo=timezone.utc).timestamp())
                    ],
                    "indicators": {
                        "quote": [
                            {
                                "open": [10],
                                "high": [12],
                                "low": [9],
                                "close": [11],
                                "volume": [100],
                            }
                        ],
                        "adjclose": [{"adjclose": [8]}],
                    },
                }
            ],
        }
    }


def complete(day=DAY):
    return Bar(
        day,
        Decimal(11),
        "yahoo",
        STOCK.symbol,
        Decimal(10),
        Decimal(12),
        Decimal(9),
        volume=100,
    )


class UniverseTests(unittest.TestCase):
    def test_official_stocks_and_etfs_deduplicate_without_funds_or_rights(self):
        rows = [
            listed(STOCK),
            listed(ETF, "ETF"),
            listed(STOCK, "Egyptian securities-Funds"),
            listed(STOCK, "Trading Rights issue"),
        ]
        client = Mock(
            get=Mock(side_effect=[response(rows), response([listed(ETF, "ETF")])])
        )
        self.assertEqual(discover(client), [STOCK, ETF])

    def test_foreign_listed_stock_retains_explicit_usd(self):
        row = dict(listed(STOCK, "Foreign securities-Stocks"), curr="US$")
        client = Mock(
            get=Mock(side_effect=[response([row]), response([listed(ETF, "ETF")])])
        )
        self.assertEqual(discover(client)[0].currency, "USD")

    def test_missing_currency_is_not_assumed_egp(self):
        client = Mock(get=Mock(return_value=response([dict(listed(STOCK), curr=None)])))
        with self.assertRaisesRegex(SourceError, "currency"):
            discover(client)

    def test_official_reuters_trailing_punctuation_is_preserved(self):
        row = dict(listed(STOCK), reuters="NDRL.CA.")
        client = Mock(
            get=Mock(side_effect=[response([row]), response([listed(ETF, "ETF")])])
        )
        self.assertIn("NDRL.CA.", {item.symbol for item in discover(client)})

    def test_conflicting_identity_fails_discovery(self):
        client = Mock(
            get=Mock(
                side_effect=[
                    response([listed(ETF, "ETF")]),
                    response([dict(listed(ETF, "ETF"), name="Different fund")]),
                ]
            )
        )
        with self.assertRaisesRegex(SourceError, "Conflicting"):
            discover(client)

    def test_empty_discovery_fails(self):
        with self.assertRaises(SourceError):
            discover(Mock(get=Mock(return_value=response([]))))

    def test_truncated_or_paginated_payload_is_not_accepted(self):
        for payload in (
            {"success": True, "data": [], "totalCount": 1},
            {"success": True, "data": [{}], "totalPages": 2},
        ):
            with self.subTest(payload=payload), self.assertRaises(SourceError):
                egx_rows(payload)


class HistoryTests(unittest.TestCase):
    def test_raw_ohlc_and_adjusted_close_are_separate(self):
        bar = parse_yahoo(yahoo(), STOCK, STOCK.symbol, DAY, DAY).bars[0]
        self.assertEqual(
            (bar.open, bar.close, bar.adjusted_close),
            (Decimal(10), Decimal(11), Decimal(8)),
        )

    def test_missing_optional_values_remain_unknown(self):
        payload = yahoo()
        indicators = payload["chart"]["result"][0]["indicators"]
        del indicators["adjclose"]
        del indicators["quote"][0]["volume"]
        bar = parse_yahoo(payload, STOCK, STOCK.symbol, DAY, DAY).bars[0]
        self.assertIsNone(bar.adjusted_close)
        self.assertIsNone(bar.volume)

    def test_cairo_day_is_used_instead_of_utc_day(self):
        payload = yahoo()
        payload["chart"]["result"][0]["timestamp"] = [
            int(datetime(2026, 9, 23, 22, tzinfo=timezone.utc).timestamp())
        ]
        self.assertEqual(
            parse_yahoo(payload, STOCK, STOCK.symbol, DAY, DAY).bars[0].trade_date, DAY
        )

    def test_outside_requested_range_is_not_saved(self):
        with self.assertRaisesRegex(SourceError, "no valid"):
            parse_yahoo(
                yahoo(), STOCK, STOCK.symbol, date(2026, 9, 20), date(2026, 9, 23)
            )

    def test_bad_prices_never_enter_storage(self):
        for field, value in [
            ("high", 10),
            ("close", None),
            ("low", -1),
            ("open", "NaN"),
            ("close", "Infinity"),
            ("volume", -1),
            ("volume", 1.5),
        ]:
            payload = yahoo()
            payload["chart"]["result"][0]["indicators"]["quote"][0][field] = [value]
            with self.subTest(field=field, value=value), self.assertRaises(SourceError):
                parse_yahoo(payload, STOCK, STOCK.symbol, DAY, DAY)

    def test_rejects_wrong_identity_currency_and_timezone(self):
        for key, value in [
            ("symbol", "WRONG.CA"),
            ("currency", "USD"),
            ("exchangeName", "NYQ"),
            ("exchangeTimezoneName", "America/New_York"),
        ]:
            payload = yahoo()
            payload["chart"]["result"][0]["meta"][key] = value
            with self.subTest(key=key), self.assertRaises(SourceError):
                parse_yahoo(payload, STOCK, STOCK.symbol, DAY, DAY)

    def test_missing_yahoo_currency_uses_explicit_official_currency(self):
        payload = yahoo()
        payload["chart"]["result"][0]["meta"]["currency"] = None
        self.assertEqual(
            len(parse_yahoo(payload, STOCK, STOCK.symbol, DAY, DAY).bars), 1
        )

    def test_misaligned_arrays_and_duplicate_dates_fail(self):
        payload = yahoo()
        payload["chart"]["result"][0]["timestamp"] *= 2
        with self.assertRaisesRegex(SourceError, "misaligned"):
            parse_yahoo(payload, STOCK, STOCK.symbol, DAY, DAY)
        for indicator in payload["chart"]["result"][0]["indicators"].values():
            for key in indicator[0]:
                indicator[0][key] *= 2
        with self.assertRaisesRegex(SourceError, "Duplicate"):
            parse_yahoo(payload, STOCK, STOCK.symbol, DAY, DAY)

    def test_isin_alias_is_tried_after_reuters_failure(self):
        alias = f"{STOCK.isin}.CA"
        client = Mock(get=Mock(side_effect=[SourceError("HTTP 404"), yahoo(alias)]))
        history = fetch_yahoo(client, STOCK, DAY, DAY)
        self.assertEqual(history.bars[0].source_symbol, alias)
        params = client.get.call_args.args[1]
        self.assertEqual(params["period2"] - params["period1"], 86400)

    def test_egx_fallback_never_fabricates_ohlc(self):
        client = Mock(
            get=Mock(
                return_value=response(
                    [
                        {
                            "isinCode": ETF.isin,
                            "tradeDate": str(DAY),
                            "closePrice": "60.75",
                            "tradeVolume": 50,
                        }
                    ]
                )
            )
        )
        bar = fetch_egx(client, ETF, DAY, DAY).bars[0]
        self.assertEqual((bar.close, bar.volume), (Decimal("60.75"), 50))
        self.assertEqual(
            (bar.open, bar.high, bar.low, bar.adjusted_close), (None, None, None, None)
        )

    def test_full_ohlc_wins_and_fallback_fills_other_dates(self):
        partial = Bar(DAY, Decimal(5), "egx", STOCK.isin)
        extra = Bar(date(2026, 9, 23), Decimal(6), "egx", STOCK.isin)
        with (
            patch("sources.fetch_yahoo", return_value=History([complete()])),
            patch("sources.fetch_egx", return_value=History([partial, extra])),
        ):
            result = fetch_prices(Mock(), STOCK, date(2026, 9, 23), DAY)
        self.assertEqual(result.bars, [extra, complete()])

    def test_yahoo_outage_still_returns_egx_history_with_warning(self):
        partial = Bar(DAY, Decimal(60), "egx", ETF.isin)
        with (
            patch("sources.fetch_yahoo", side_effect=SourceError("HTTP 429")),
            patch("sources.fetch_egx", return_value=History([partial])),
        ):
            result = fetch_prices(Mock(), ETF, DAY, DAY)
        self.assertEqual(result.bars, [partial])
        self.assertEqual(result.warnings, ["yahoo: HTTP 429"])

    def test_retry_is_bounded_and_404_is_not_retried(self):
        client = JsonClient()
        client.session = Mock()
        client.session.get.side_effect = requests.Timeout()
        with patch("sources.time.sleep"), self.assertRaises(SourceError):
            client.get("https://example.com")
        self.assertEqual(client.session.get.call_count, 3)
        client.session.get.reset_mock(side_effect=True)
        client.session.get.return_value = Mock(status_code=404, ok=False)
        with patch("sources.time.sleep"), self.assertRaisesRegex(SourceError, "404"):
            client.get("https://example.com")
        self.assertEqual(client.session.get.call_count, 1)

    def test_rate_limit_recovers(self):
        client = JsonClient()
        client.session = Mock()
        client.session.get.side_effect = [
            Mock(status_code=429),
            Mock(status_code=200, ok=True, json=Mock(return_value={"ok": True})),
        ]
        with patch("sources.time.sleep"):
            self.assertEqual(client.get("https://example.com"), {"ok": True})


if __name__ == "__main__":
    unittest.main()
