"""Expected-failing regression probes for the September 28 investigation.

Run from market-data: python -m unittest discover -s validation -p reproduce_bugs.py -v
Set DIAG_DATABASE_URL only for an isolated, migrated disposable database.
"""

from dataclasses import fields
from datetime import date
from decimal import Decimal
import json
import os
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from sources import Bar, History, Instrument, fetch_prices
from store import Store

CASES = json.loads(
    Path(__file__).with_name("current-price-conflicts.json").read_text(encoding="utf-8")
)


def bar_from_record(record):
    values = {f.name: record.get(f.name) for f in fields(Bar)}
    values["trade_date"] = date.fromisoformat(values["trade_date"])
    for name in ("open", "high", "low", "close", "adjusted_close"):
        if values[name] is not None:
            values[name] = Decimal(values[name])
    return Bar(**values)


class PriceConflictTests(unittest.TestCase):
    def test_official_traded_quote_is_not_discarded_for_a_conflicting_flat_quote(self):
        for case in CASES:
            full = bar_from_record(case["database"])
            official = bar_from_record(case["official_history"][0])
            item = Instrument(
                case["database"]["isin"], case["symbol"], "Replay", "stock", "EGP"
            )
            with (
                self.subTest(symbol=item.symbol),
                patch("sources.fetch_yahoo", return_value=History([full])),
                patch("sources.fetch_egx", return_value=History([official])),
            ):
                result = fetch_prices(Mock(), item, full.trade_date, full.trade_date)
                # Counterfactual: keep the same records, reverse only source priority.
                with (
                    patch("sources.fetch_yahoo", return_value=History([official])),
                    patch("sources.fetch_egx", return_value=History([full])),
                ):
                    control = fetch_prices(
                        Mock(), item, full.trade_date, full.trade_date
                    )
                self.assertEqual(control.bars[0].close, official.close)
                print(
                    f"{item.symbol}: current={result.bars[0].close}, reversed-priority={control.bars[0].close}"
                )
                self.assertEqual(result.bars[0].close, official.close)
                self.assertEqual(result.bars[0].volume, official.volume)


@unittest.skipUnless(os.environ.get("DIAG_DATABASE_URL"), "isolated database required")
class CorrectionTests(unittest.TestCase):
    def test_official_correction_can_replace_the_known_wrong_saved_quote(self):
        case = next(c for c in CASES if c["symbol"] == "POUL.CA")
        full = bar_from_record(case["database"])
        official = bar_from_record(case["official_history"][0])
        item = Instrument(case["database"]["isin"], "POUL.CA", "Replay", "stock", "EGP")
        store = Store(os.environ["DIAG_DATABASE_URL"])
        try:
            with store.connection.transaction(force_rollback=True):
                store.save_instruments([item])
                store.save_prices(item, [full])
                store.save_prices(item, [official])
                close = store.connection.execute(
                    "SELECT close FROM daily_prices WHERE isin=%s AND trade_date=%s",
                    (item.isin, full.trade_date),
                ).fetchone()[0]
                # Same role/constraints/row: an explicit correction is accepted.
                corrected = store.connection.execute(
                    """UPDATE daily_prices SET open=NULL, high=NULL, low=NULL,
                        close=%s, adjusted_close=NULL, volume=%s, source='egx',
                        source_symbol=%s WHERE isin=%s AND trade_date=%s RETURNING close""",
                    (
                        official.close,
                        official.volume,
                        item.isin,
                        item.isin,
                        full.trade_date,
                    ),
                ).fetchone()[0]
                self.assertEqual(corrected, official.close)
                print(
                    f"Store upsert={close}; explicit SQL correction={corrected}; transaction rolls back"
                )
                self.assertEqual(close, official.close)
        finally:
            store.close()
