"""Opt-in tests against this project's migrated local Supabase database.

Set TEST_DATABASE_URL explicitly. All test writes are rolled back.
"""

from datetime import date
from decimal import Decimal
import os
import unittest

import psycopg

from sources import Bar, Instrument
from store import Store


@unittest.skipUnless(
    os.environ.get("TEST_DATABASE_URL"),
    "TEST_DATABASE_URL not set; requires running local Supabase",
)
class StoreTests(unittest.TestCase):
    def setUp(self):
        self.store = Store(os.environ["TEST_DATABASE_URL"])
        self.transaction = self.store.connection.transaction(force_rollback=True)
        self.transaction.__enter__()
        self.item = Instrument("ZZ0000000001", "TEST.CA", "Test only", "stock", "EGP")
        self.day = date(2026, 9, 24)
        self.store.save_instruments([self.item])

    def tearDown(self):
        self.transaction.__exit__(None, None, None)
        self.store.close()

    def test_upsert_idempotence_and_quality_precedence(self):
        partial = Bar(self.day, Decimal(5), "egx", self.item.isin)
        full = Bar(
            self.day,
            Decimal(11),
            "yahoo",
            self.item.symbol,
            Decimal(10),
            Decimal(12),
            Decimal(9),
        )
        self.assertEqual(self.store.save_prices(self.item, [partial]), 1)
        self.assertEqual(self.store.save_prices(self.item, [full]), 1)
        self.assertEqual(self.store.save_prices(self.item, [full]), 1)
        self.assertEqual(self.store.save_prices(self.item, [partial]), 0)
        rows = self.store.connection.execute(
            "SELECT close, has_ohlc, source FROM public.daily_prices WHERE isin = %s",
            (self.item.isin,),
        ).fetchall()
        self.assertEqual(rows, [(Decimal(11), True, "yahoo")])

    def test_database_rejects_bad_ohlc(self):
        with (
            self.assertRaises(psycopg.errors.CheckViolation),
            self.store.connection.transaction(),
        ):
            self.store.connection.execute(
                """
                INSERT INTO public.daily_prices (isin, trade_date, open, high, low, close, currency, source, source_symbol)
                VALUES (%s, %s, 10, 9, 8, 11, 'EGP', 'yahoo', 'TEST.CA')
            """,
                (self.item.isin, self.day),
            )

    def test_anonymous_role_cannot_read(self):
        with (
            self.assertRaises(psycopg.errors.InsufficientPrivilege),
            self.store.connection.transaction(),
        ):
            self.store.connection.execute("SET LOCAL ROLE anon")
            self.store.connection.execute("SELECT * FROM public.daily_prices")

    def test_second_writer_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "already running"):
            Store(os.environ["TEST_DATABASE_URL"])


if __name__ == "__main__":
    unittest.main()
