# EGX Data Agent

> **Status: follow-up work, not production-ready.** This is a longer-term replacement for the hand-collected CSVs in [`../risk/rawData`](../risk/rawData). It's a containerized agent that discovers every listed EGX stock and ETF and keeps their price history in a database.

**How it works:**

- `sources.py` discovers the instrument catalog and price providers.
- `fetch.py` downloads daily prices.
- `store.py` upserts them into a local Supabase (Postgres) instance defined in `supabase/`.
- `run.py` starts Supabase, applies the migrations, builds the Docker image and runs the agent once.
- `validation/` and `tests/` check the data quality.

Stage one: discover EGX-listed stocks and ETFs, fetch daily prices, and upsert
them into this directory's own local Supabase database. The Data Agent runs once
in Docker and exits. [PLAN.md](PLAN.md) records the decisions made before implementation.

**Validation status:** the full Docker test ran, but review found incorrect
source selection, blocked corrections, and non-local port bindings on Windows.
The dataset is not ready for use. See [QA-REVIEW.md](QA-REVIEW.md) for the measured
results and required fixes. The test stack is stopped with its data retained.

## Run

Prerequisites: a working Docker engine, Node.js 20+, and Python 3.10+ on the host.
Python's host runner uses only the standard library; dependencies are installed
inside the agent image. No cloud Supabase project, account, API key, or `.env`
file is required.

From `market-data/`, install the pinned Supabase CLI once:

```powershell
npm ci --ignore-scripts --no-audit --no-fund --fetch-timeout=30000 --fetch-retries=1
```

Invoke the whole path:

```powershell
python run.py
```

This starts only this local Supabase project, applies its migrations, builds the
agent image, and fetches all currently listed stocks and ETFs. The default date
range is **2000-01-01 through yesterday in Africa/Cairo**. Providers may supply a
shorter or incomplete history. The first run downloads Docker images and can
take several minutes. Supabase keeps running and retains the data after the
agent exits.

For a small first run or a repeat of a specific date window:

```powershell
python run.py --start 2026-09-01 --end 2026-09-27 --symbols COMI.CA EGX30ETF.CA
```

Dates are inclusive. Today's unfinished session is always excluded. Symbols
must match the official Reuters listing, including any source punctuation
(for example, the official feed currently spells National Drilling `NDRL.CA.`).
Omit `--symbols` to fetch the entire universe. Every invocation refreshes and
saves the full instrument catalog, even when fetching a subset.

For an already running Supabase instance and built agent image:

```powershell
docker compose run --rm data-agent --start 2026-09-01 --end 2026-09-27
```

Stop this Supabase instance, preserving its data:

```powershell
npx --no-install supabase stop
```

The project ID/network is `egx-market-data`. Its configured ports are 55431 (API),
55432 (Postgres), and 55433 (Studio). The runner requests localhost binding via
a network option, but the Windows Docker test showed wildcard host listeners;
that defect needs fixing before this can be treated as local-only. When running,
open [Supabase Studio](http://127.0.0.1:55433)
to inspect the database. These are local development services with Supabase's
standard local credentials, not a production deployment.

## Data and source boundaries

| File | Responsibility |
| --- | --- |
| `sources.py` | Official EGX universe, validated price records, Yahoo OHLC and EGX close/volume adapters |
| `store.py` | PostgreSQL transactions and upserts |
| `fetch.py` | One-shot Data Agent and per-instrument run summary |
| `run.py` | Bounded local Supabase and Docker startup |
| `supabase/migrations/` | Database schema |

The agent includes equities and ETFs from the official EGX lists. Ordinary
mutual funds and subscription rights are excluded. Current listings are not
historical index membership; delisted securities are not discovered. Previously
saved instruments are retained with `first_seen_at` and `last_seen_at`.

Yahoo is queried using the official Reuters ticker, then an ISIN-based `.CA`
alias when necessary. Raw OHLC and adjusted close stay separate. Unknown volume
and adjusted close remain NULL. Each row keeps its explicit native currency;
USD listings are not converted to EGP. If Yahoo omits currency, the official
EGX listing supplies it; a conflicting Yahoo currency is rejected.

**Full OHLC is not available for every instrument/date.** The official EGX
history fallback supplies only close and volume. Those rows have NULL open,
high, low, and adjusted close, and `has_ohlc = false`. In particular, the live
EGX30 ETF check found historical close/volume but no usable Yahoo historical
OHLC. Missing values are never filled with closing prices, zeros, index values,
or forward-filled prices. Full bars take precedence over fallback rows both
within a fetch and across repeated runs.

Provider access has no availability guarantee. HTTP calls have timeouts, bounded
retries for rate limits/transient failures, and sequential pacing. One failed
security does not remove it or stop others. Incomplete listing responses fail
the run rather than shrinking the universe silently. Alpha Vantage can be added
as another provider function if EGX coverage and credentials are established.

## Tables and results

- `instruments`: ISIN, official symbol, name, stock/ETF kind, currency, listing
  date, and observation timestamps.
- `daily_prices`: ISIN/date primary key; open, high, low, close, adjusted close,
  volume, currency, provider, provider symbol, `has_ohlc`, and fetch timestamp.
- `fetch_runs`: requested dates, status, timestamps, and JSON summary with counts,
  first/last returned dates, and warnings for every requested instrument.

The primary key makes reruns idempotent. Each security's prices commit in one
transaction. An advisory lock prevents concurrent agents; the next invocation
marks an abandoned `running` run failed. Database errors abort the run. Supabase
RLS is enabled, anonymous/authenticated API access is revoked, and ingestion
uses a server-only Postgres connection.

The final JSON summary goes to stdout; per-instrument progress goes to stderr.
Exit codes: **0** = complete returned OHLC with no provider warnings, **2** =
partial data or failed instruments with some usable data, **1** = failure.
"Complete" describes returned bars, not proof that every historical session was
available. Counts describe this fetch, and `written` counts inserts/updates;
stored complete rows protected from a downgrade are not counted as writes.

The runner bounds startup/build commands and the agent invocation. The agent
stops starting new securities after 50 minutes; requests already in progress
remain bounded. Run a smaller window/subset if that limit is reached.

Example queries in Studio's SQL editor:

```sql
SELECT i.symbol, p.*
FROM public.daily_prices p JOIN public.instruments i USING (isin)
WHERE p.has_ohlc
ORDER BY i.symbol, p.trade_date;

SELECT source, has_ohlc, count(*) FROM public.daily_prices GROUP BY 1, 2;
SELECT * FROM public.fetch_runs ORDER BY id DESC LIMIT 10;
```

## Verification

Offline provider/orchestration tests:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --timeout 30 --retries 1 -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
docker compose config --quiet
```

After this local Supabase instance is running and migrated, enable the database
tests. They roll back their writes; use this local project, not a shared database:

```powershell
$env:TEST_DATABASE_URL = "postgresql://postgres:postgres@127.0.0.1:55432/postgres"
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_store.py -v
Remove-Item Env:TEST_DATABASE_URL
```

The full Docker test on 2026-09-28 discovered 258 stocks and 1 ETF and stored
986,900 rows for 222 securities: 765,341 with OHLC fields and 221,559 close-only.
The other 37 securities had no usable history. The run correctly exited 2 for
partial results. All 39 tests passed, including all four database tests; lint,
dependency consistency, and Compose configuration checks also passed.

The official latest-quote comparison found 208 matches, 37 missing histories,
12 date discrepancies, and two incorrect closing prices. A historical CIB
comparison also exposed mixed adjustment bases. A real repeat fetch preserved
57 sampled rows and their price values. Full evidence and the three blocking
review findings are in [QA-REVIEW.md](QA-REVIEW.md).

Sources: [EGX stocks](https://beta.egx.com.eg/en/listed/stocks),
[EGX ETFs](https://beta.egx.com.eg/en/listed/etfs),
[Yahoo Finance](https://finance.yahoo.com/quote/COMI.CA/history/), and
[Supabase local development](https://supabase.com/docs/guides/local-development).
