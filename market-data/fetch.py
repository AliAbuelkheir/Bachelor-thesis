"""Invoke the stage-one Data Agent: python fetch.py [--start DATE --end DATE]."""

import argparse
from datetime import date, datetime, timedelta
import json
import os
import sys
import time

from sources import CAIRO, JsonClient, SourceError, discover, fetch_prices
from store import Store


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, default=date(2000, 1, 1))
    parser.add_argument(
        "--end",
        type=date.fromisoformat,
        default=datetime.now(CAIRO).date() - timedelta(days=1),
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        help="Official Reuters symbols, e.g. COMI.CA EGX30ETF.CA",
    )
    args = parser.parse_args(argv)
    if args.start > args.end or args.start < date(1970, 1, 2):
        parser.error("Require 1970-01-02 <= start <= end")
    if args.end >= datetime.now(CAIRO).date():
        parser.error("The end date must be before today in Africa/Cairo")
    return args


def run(client, store, args) -> dict:
    summary = {
        "status": "failed",
        "requested": 0,
        "ohlc_rows": 0,
        "close_only_rows": 0,
        "written": 0,
        "instruments": [],
    }
    run_id = store.start_run(args.start, args.end)
    summary["run_id"] = run_id
    try:
        universe = discover(client)
        if args.symbols:
            missing = set(args.symbols) - {item.symbol for item in universe}
            if missing:
                raise ValueError(
                    f"Symbols are not in the current EGX universe: {', '.join(sorted(missing))}"
                )
        store.save_instruments(universe)
        selected = [
            item for item in universe if not args.symbols or item.symbol in args.symbols
        ]
        summary["requested"] = len(selected)
        deadline = time.monotonic() + 3000
        for item in selected:
            outcome = {
                "isin": item.isin,
                "symbol": item.symbol,
                "status": "failed",
                "ohlc_rows": 0,
                "close_only_rows": 0,
                "written": 0,
            }
            if time.monotonic() >= deadline:
                outcome["warnings"] = ["Run time budget exhausted; rerun this symbol"]
            else:
                history = fetch_prices(client, item, args.start, args.end)
                outcome["warnings"] = history.warnings
                if history.bars:
                    # A database failure aborts the run rather than looking like a provider error.
                    outcome["written"] = store.save_prices(item, history.bars)
                    outcome["ohlc_rows"] = sum(bar.complete for bar in history.bars)
                    outcome["close_only_rows"] = (
                        len(history.bars) - outcome["ohlc_rows"]
                    )
                    outcome["first_date"] = str(history.bars[0].trade_date)
                    outcome["last_date"] = str(history.bars[-1].trade_date)
                    outcome["status"] = (
                        "partial"
                        if outcome["close_only_rows"] or history.warnings
                        else "complete"
                    )
            summary["instruments"].append(outcome)
            for field in ("ohlc_rows", "close_only_rows", "written"):
                summary[field] += outcome[field]
            print(json.dumps(outcome), file=sys.stderr, flush=True)
        summary["status"] = (
            "complete"
            if selected
            and all(item["status"] == "complete" for item in summary["instruments"])
            else "partial"
            if summary["ohlc_rows"] + summary["close_only_rows"]
            else "failed"
        )
    except Exception as exc:
        # URLs/DSNs may contain credentials. Avoid dumping arbitrary exception text.
        summary["error"] = (
            f"{type(exc).__name__}: run aborted; see configuration/source contracts"
        )
        if isinstance(exc, (ValueError, SourceError)):
            summary["error"] = str(exc)
    finally:
        store.finish_run(run_id, summary)
    return summary


def main(argv=None) -> int:
    args = arguments(argv)
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        print(
            "DATABASE_URL is required; use python run.py for the local Docker stack",
            file=sys.stderr,
        )
        return 1
    client, store = JsonClient(), None
    try:
        store = Store(database_url)
        summary = run(client, store, args)
        print(json.dumps(summary), flush=True)
        return {"complete": 0, "partial": 2, "failed": 1}[summary["status"]]
    except Exception as exc:
        print(
            f"Data Agent failed ({type(exc).__name__}); check database connectivity/schema and concurrent runs",
            file=sys.stderr,
        )
        return 1
    finally:
        client.close()
        if store:
            store.close()


if __name__ == "__main__":
    raise SystemExit(main())
