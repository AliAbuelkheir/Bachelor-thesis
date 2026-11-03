"""Transactional PostgreSQL persistence, independent of the upstream providers."""

from dataclasses import asdict
from datetime import date

import psycopg
from psycopg.types.json import Jsonb

from sources import Instrument, Bar


class Store:
    def __init__(self, database_url: str):
        self.connection = psycopg.connect(
            database_url,
            autocommit=True,
            connect_timeout=10,
            options="-c statement_timeout=30000 -c lock_timeout=5000",
        )
        if not self.connection.execute(
            "SELECT pg_try_advisory_lock(694913015)"
        ).fetchone()[0]:
            self.connection.close()
            raise RuntimeError("Another Data Agent is already running")

    def close(self):
        self.connection.close()

    def start_run(self, start: date, end: date) -> int:
        # Any previous 'running' run is abandoned: this session owns the lock.
        self.connection.execute("""
            UPDATE public.fetch_runs SET status = 'failed', finished_at = now(),
                summary = summary || '{"error": "Previous agent stopped before completing"}'::jsonb
            WHERE status = 'running'
        """)
        return self.connection.execute(
            """
            INSERT INTO public.fetch_runs (start_date, end_date) VALUES (%s, %s) RETURNING id
        """,
            (start, end),
        ).fetchone()[0]

    def save_instruments(self, instruments: list[Instrument]):
        with self.connection.transaction(), self.connection.cursor() as cursor:
            cursor.executemany(
                """
                INSERT INTO public.instruments (isin, symbol, name, kind, currency, listing_date)
                VALUES (%(isin)s, %(symbol)s, %(name)s, %(kind)s, %(currency)s, %(listing_date)s)
                ON CONFLICT (isin) DO UPDATE SET symbol = EXCLUDED.symbol,
                    name = EXCLUDED.name, kind = EXCLUDED.kind, currency = EXCLUDED.currency,
                    listing_date = EXCLUDED.listing_date, last_seen_at = now()
            """,
                [asdict(item) for item in instruments],
            )

    def save_prices(self, instrument: Instrument, bars: list[Bar]) -> int:
        records = [
            dict(asdict(bar), isin=instrument.isin, currency=instrument.currency)
            for bar in bars
        ]
        with self.connection.transaction(), self.connection.cursor() as cursor:
            cursor.executemany(
                """
                INSERT INTO public.daily_prices
                    (isin, trade_date, open, high, low, close, adjusted_close,
                     volume, currency, source, source_symbol)
                VALUES (%(isin)s, %(trade_date)s, %(open)s, %(high)s, %(low)s, %(close)s,
                    %(adjusted_close)s, %(volume)s, %(currency)s, %(source)s, %(source_symbol)s)
                ON CONFLICT (isin, trade_date) DO UPDATE SET
                    open = EXCLUDED.open, high = EXCLUDED.high, low = EXCLUDED.low,
                    close = EXCLUDED.close, adjusted_close = EXCLUDED.adjusted_close,
                    volume = EXCLUDED.volume, currency = EXCLUDED.currency,
                    source = EXCLUDED.source, source_symbol = EXCLUDED.source_symbol,
                    fetched_at = now()
                WHERE daily_prices.open IS NULL OR EXCLUDED.open IS NOT NULL
            """,
                records,
            )
            return cursor.rowcount

    def finish_run(self, run_id: int, summary: dict):
        self.connection.execute(
            """
            UPDATE public.fetch_runs SET status = %s, finished_at = now(), summary = %s WHERE id = %s
        """,
            (summary["status"], Jsonb(summary), run_id),
        )
