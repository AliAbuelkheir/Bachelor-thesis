"""Read-only checks against the frozen public-page references in this folder."""

from collections import Counter
from decimal import Decimal
import json
from pathlib import Path

import psycopg
from psycopg.rows import dict_row

HERE = Path(__file__).resolve().parent
browser = json.loads((HERE / "browser-reference.json").read_text(encoding="utf-8"))
official = json.loads((HERE / "official-latest.json").read_text(encoding="utf-8"))


def same_price(actual, expected, tolerance=Decimal("0.0001")):
    return actual is not None and abs(actual - Decimal(str(expected))) <= tolerance


with psycopg.connect(
    "postgresql://postgres:postgres@127.0.0.1:55432/postgres",
    row_factory=dict_row,
    connect_timeout=5,
    options="-c statement_timeout=30000 -c default_transaction_read_only=on",
) as conn:

    def query(sql, params=()):
        return conn.execute(sql, params).fetchall()

    report = {
        "totals": query("""
            SELECT count(*) AS rows, count(DISTINCT isin) AS priced_instruments,
                count(*) FILTER (WHERE has_ohlc) AS ohlc_rows,
                count(*) FILTER (WHERE NOT has_ohlc) AS close_only_rows,
                min(trade_date) AS first_date, max(trade_date) AS last_date
            FROM daily_prices
        """)[0],
        "catalog": query(
            "SELECT kind, currency, count(*) FROM instruments GROUP BY 1, 2 ORDER BY 1, 2"
        ),
        "source_counts": query(
            "SELECT source, currency, count(*) FROM daily_prices GROUP BY 1, 2 ORDER BY 1, 2"
        ),
        "fetch_runs": query(
            "SELECT id, status, started_at, finished_at, start_date, end_date, summary FROM fetch_runs ORDER BY id"
        ),
        "no_prices": query(
            "SELECT symbol FROM instruments i WHERE NOT EXISTS (SELECT 1 FROM daily_prices p WHERE p.isin=i.isin) ORDER BY symbol"
        ),
        "invalid_or_unfinished_rows": query("""
            SELECT count(*) AS count FROM daily_prices
            WHERE trade_date >= (now() AT TIME ZONE 'Africa/Cairo')::date
                OR close <= 0 OR close >= 'Infinity'::numeric OR volume < 0
                OR (has_ohlc AND (low > open OR low > close OR high < open OR high < close))
        """)[0]["count"],
        "test_fixture_rows": query(
            "SELECT count(*) AS count FROM instruments WHERE isin='ZZ0000000001'"
        )[0]["count"],
    }
    latest = {
        r["isin"]: r
        for r in query("""
        SELECT i.isin, i.symbol, p.trade_date, p.close, p.volume, p.currency, p.source
        FROM instruments i LEFT JOIN LATERAL (
            SELECT * FROM daily_prices WHERE isin=i.isin ORDER BY trade_date DESC LIMIT 1
        ) p ON true
    """)
    }
    official_checks = []
    for ref in official["rows"]:
        row = latest.get(ref["isin"])
        expected_day = (ref["lasttradedate"] or "")[:10]
        status = "match"
        if not expected_day or ref["lastcp"] is None:
            status = "no_official_quote"
        elif not row or row["trade_date"] is None:
            status = "missing_history"
        elif str(row["trade_date"]) != expected_day:
            status = "date_mismatch"
        elif not same_price(row["close"], ref["lastcp"]):
            status = "close_mismatch"
        elif row["volume"] != ref["lastvol"]:
            status = "volume_mismatch"
        elif row["currency"] != {"L.E": "EGP", "US$": "USD"}[ref["curr"]]:
            status = "currency_mismatch"
        official_checks.append(
            {"symbol": ref["reuters"], "status": status, "expected": ref, "actual": row}
        )
    report["official_latest_counts"] = dict(
        Counter(r["status"] for r in official_checks)
    )
    report["official_latest_checks"] = official_checks

    report["browser_egx"] = []
    for ref in browser["egx_latest"]:
        row = next(r for r in latest.values() if r["symbol"] == ref["symbol"])
        matched = (
            str(row["trade_date"]) == ref["date"]
            and same_price(row["close"], ref["close"])
            and row["volume"] == ref["volume"]
            and row["currency"] == ref["currency"]
        )
        report["browser_egx"].append(
            {"reference": ref, "actual": row, "match": matched}
        )

    stored = {
        str(r["trade_date"]): r
        for r in query(
            """
        SELECT p.* FROM daily_prices p JOIN instruments i USING (isin)
        WHERE i.symbol=%s AND trade_date BETWEEN '2026-09-01' AND '2026-09-27'
    """,
            (browser["yahoo_symbol"],),
        )
    }
    report["browser_yahoo"] = []
    for values in browser["yahoo_rows"]:
        ref = dict(zip(browser["yahoo_columns"], values))
        row = stored.get(ref["date"])
        valid = (
            Decimal(ref["low"])
            <= min(Decimal(ref["open"]), Decimal(ref["close"]))
            <= max(Decimal(ref["open"]), Decimal(ref["close"]))
            <= Decimal(ref["high"])
        )
        fields = (
            ("open", "high", "low", "close", "adjusted_close") if valid else ("close",)
        )
        matched = (
            row is not None
            and all(same_price(row[k], ref[k], Decimal("0.005")) for k in fields)
            and row["volume"] == ref["volume"]
        )
        if row and not valid:
            matched = (
                matched
                and row["source"] == "egx"
                and all(
                    row[k] is None for k in ("open", "high", "low", "adjusted_close")
                )
            )
        report["browser_yahoo"].append(
            {
                "date": ref["date"],
                "valid_upstream_ohlc": valid,
                "match": matched,
                "stored_source": row["source"] if row else None,
            }
        )

    report["repeat_fingerprint"] = query("""
        SELECT count(*) AS rows,
            md5(string_agg(concat_ws('|', isin, trade_date, open, high, low, close,
                adjusted_close, volume, p.currency, source, source_symbol), E'\n'
                ORDER BY isin, trade_date)) AS price_hash
        FROM daily_prices p JOIN instruments USING (isin)
        WHERE symbol IN ('COMI.CA', 'ABUK.CA', 'EGX30ETF.CA')
            AND trade_date BETWEEN '2026-09-01' AND '2026-09-27'
    """)[0]

print(json.dumps(report, default=str, indent=2))
