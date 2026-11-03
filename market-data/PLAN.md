# EGX Data Agent: stage one

## Scope and decisions (before implementation)

Create an independent `market-data/` path. A single invocation starts its local
Supabase services, applies local migrations, and runs a one-shot Python Data Agent
in Docker. No imports from `risk/` or `returns/`, model code, API server, LLM,
scheduler, queue, or cloud Supabase project are needed.

1. **Universe:** refresh the official EGX stock and ETF listings on every run.
   Include all listed equities (including foreign equities listed on EGX) and
   ETFs; exclude subscription rights and ordinary mutual funds. Identify each
   security by ISIN, preserve its Reuters ticker, type, currency, listing date,
   and the date the listing was observed. This is current membership, not a
   historical constituent database.
2. **History:** default to daily bars from 2000-01-01 through yesterday in
   Africa/Cairo. Accept an inclusive date range and an optional ticker subset.
   Try Yahoo's Reuters ticker, then its ISIN-based `.CA` alias when necessary.
   Require matching exchange, currency, symbol, valid dates and coherent prices.
3. **Fallback:** the official EGX `price-volume-points` feed supplies daily close
   and volume, not full OHLC. Use it to fill dates without Yahoo OHLC. Preserve
   unavailable open/high/low/adjusted-close as NULL. Never synthesize them from
   close or substitute an index for the ETF. Report these rows as partial.
   Alpha Vantage is deferred: no EGX coverage or API key has been verified.
4. **Storage:** Supabase Postgres owns `instruments`, `daily_prices`, and
   `fetch_runs`. Prices use numeric values, native explicitly reported currency,
   provider and fetch timestamp. The key is `(isin, trade_date)`; repeat runs
   update existing rows. Partial fallback rows must never overwrite complete
   OHLC rows. No currency conversion or automatic price adjustment.
5. **Isolation:** a pinned Supabase CLI manages a separate local project, Docker
   network, volumes, and ports. Docker Compose runs the agent on that network.
   Keep Postgres, REST, metadata, and Studio; disable unrelated services. Bind
   exposed local services to localhost. No hosted Supabase account is required.
6. **Failure handling:** bounded HTTP retries/timeouts, sequential requests,
   per-instrument transactions, a persisted run summary, and nonzero exit codes
   for partial/failed runs. Discovery failure must not become an empty successful
   run. Store discovered instruments even when their prices fail. Use a database
   advisory lock to prevent overlapping writes by two invocations.

## Boundaries

- `sources.py`: `Instrument` and `Bar` records, official universe discovery,
  Yahoo OHLC adapter, and official EGX close/volume adapter. No database access.
- `store.py`: PostgreSQL connection and transactional upserts. No HTTP requests.
- `fetch.py`: Data Agent entry point; orchestrates discovery, fetching, saving,
  and summaries. Providers use ordinary functions, without a plugin framework.
- `run.py`: bounded local Supabase/Docker startup and agent invocation.

## Verification

- Fixture tests for universe classification, pagination/completeness checks,
  Yahoo aliases, timezone/date boundaries, raw versus adjusted prices, malformed
  bars, explicit currencies, fallback precedence, and partial-failure summaries.
- An opt-in database test for migration constraints and idempotent upserts.
- Live public-provider smoke checks for one stock and the ETF.
- Compose/config validation and a container/database smoke test when Docker is
  available. Docker currently crashes before the engine starts; do not claim a
  successful container/database run until it has actually completed.

## Evidence checked on 2026-09-28

- [EGX stocks](https://beta.egx.com.eg/en/listed/stocks): public BFF `stock-info`
  returned 262 entries, including funds and rights that need filtering.
- [EGX ETFs](https://beta.egx.com.eg/en/listed/etfs): `listed-etfs` returned
  EGX30ETF.CA, ISIN EGS69491M015. Its Yahoo Reuters ticker returned 404; the ISIN
  alias returned only the current session. EGX `price-volume-points` returned a
  completed daily close and volume, without open/high/low.
- [Supabase local development](https://supabase.com/docs/guides/local-development)
  and [CLI configuration](https://supabase.com/docs/guides/local-development/cli/config)
  document separate project identifiers, ports, and local Docker networks.
- [Alpha Vantage documentation](https://www.alphavantage.co/documentation/)
  was inspected; an unverified second commercial provider is not a useful default.

Full OHLC availability is a property of the upstream data, not a guarantee of
this agent. Run summaries distinguish complete bars, close-only bars, and failed
instruments; consumers needing OHLC must filter out close-only rows.
