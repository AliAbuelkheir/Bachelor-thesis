from argparse import Namespace
from contextlib import redirect_stderr
from datetime import date, datetime
from decimal import Decimal
import io
import unittest
from unittest.mock import Mock, patch

from fetch import arguments, run
from sources import CAIRO, Bar, History, Instrument, SourceError

STOCK = Instrument("EGS60121C018", "COMI.CA", "CIB", "stock", "EGP")
ETF = Instrument("EGS69491M015", "EGX30ETF.CA", "EGX 30 INDEX ETF", "etf", "EGP")
DAY = date(2026, 9, 24)


class FetchTests(unittest.TestCase):
    def setUp(self):
        self.store = Mock(
            start_run=Mock(return_value=1),
            save_prices=Mock(side_effect=lambda item, bars: len(bars)),
        )
        self.args = Namespace(start=DAY, end=DAY, symbols=None)

    def execute(self, histories):
        with (
            patch("fetch.discover", return_value=[STOCK, ETF]),
            patch("fetch.fetch_prices", side_effect=histories),
            redirect_stderr(io.StringIO()),
        ):
            return run(Mock(), self.store, self.args)

    def test_partial_etf_is_saved_and_reported(self):
        full = Bar(
            DAY,
            Decimal(11),
            "yahoo",
            STOCK.symbol,
            Decimal(10),
            Decimal(12),
            Decimal(9),
        )
        partial = Bar(DAY, Decimal(60), "egx", ETF.isin)
        summary = self.execute(
            [History([full]), History([partial], ["Yahoo history unavailable"])]
        )
        self.assertEqual(
            (
                summary["status"],
                summary["ohlc_rows"],
                summary["close_only_rows"],
                summary["written"],
            ),
            ("partial", 1, 1, 2),
        )
        self.store.finish_run.assert_called_once_with(1, summary)

    def test_full_prices_mark_run_complete(self):
        bars = [
            Bar(
                DAY,
                Decimal(11),
                "yahoo",
                item.symbol,
                Decimal(10),
                Decimal(12),
                Decimal(9),
            )
            for item in (STOCK, ETF)
        ]
        summary = self.execute([History([bar]) for bar in bars])
        self.assertEqual(summary["status"], "complete")
        self.assertEqual(summary["written"], 2)

    def test_deadline_reports_every_unprocessed_symbol(self):
        with patch("fetch.time.monotonic", side_effect=[0, 3001, 3002]):
            summary = self.execute([])
        self.assertEqual(summary["status"], "failed")
        self.assertEqual(len(summary["instruments"]), 2)
        self.assertTrue(
            all("budget" in item["warnings"][0] for item in summary["instruments"])
        )
        self.store.save_prices.assert_not_called()

    def test_failed_prices_do_not_remove_instruments(self):
        summary = self.execute(
            [History(warnings=["failed"]), History(warnings=["failed"])]
        )
        self.store.save_instruments.assert_called_once_with([STOCK, ETF])
        self.assertEqual(summary["status"], "failed")
        self.assertEqual(len(summary["instruments"]), 2)
        self.store.save_prices.assert_not_called()

    def test_failed_symbol_does_not_block_next_symbol(self):
        summary = self.execute(
            [
                History(warnings=["failed"]),
                History([Bar(DAY, Decimal(60), "egx", ETF.isin)]),
            ]
        )
        self.assertEqual(
            [item["status"] for item in summary["instruments"]], ["failed", "partial"]
        )
        self.assertEqual(summary["written"], 1)

    def test_discovery_failure_persists_failed_run(self):
        with patch("fetch.discover", side_effect=SourceError("listing unavailable")):
            summary = run(Mock(), self.store, self.args)
        self.assertEqual(summary["status"], "failed")
        self.store.finish_run.assert_called_once()

    def test_unknown_subset_fails_instead_of_succeeding_empty(self):
        self.args.symbols = ["UNKNOWN.CA"]
        summary = self.execute([])
        self.assertEqual(summary["status"], "failed")
        self.assertIn("UNKNOWN.CA", summary["error"])
        self.store.save_prices.assert_not_called()

    def test_database_failure_is_fatal_and_dsn_is_redacted(self):
        self.store.save_prices.side_effect = RuntimeError(
            "postgresql://secret:password@server"
        )
        summary = self.execute([History([Bar(DAY, Decimal(60), "egx", STOCK.isin)])])
        self.assertEqual(summary["status"], "failed")
        self.assertNotIn("password", str(summary))
        self.store.finish_run.assert_called_once()

    def test_current_day_and_inverted_ranges_are_rejected(self):
        for args in (
            ["--end", str(datetime.now(CAIRO).date())],
            ["--start", "2026-09-20", "--end", "2026-09-01"],
        ):
            with (
                self.subTest(args=args),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                arguments(args)


if __name__ == "__main__":
    unittest.main()
