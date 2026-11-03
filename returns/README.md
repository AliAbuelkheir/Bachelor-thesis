# EGX Returns Pipeline

> **Status: follow-up work.** The thesis model in [`../risk`](../risk) ranks assets by risk only. This component is the groundwork for a *returns-aware* model. It collects daily equity prices for a wider EGX universe so that suitability can eventually weigh return as well as risk. The simulator doesn't use it yet.

**How it works:**

- `universe.py` keeps a dated snapshot of the EGX70/EGX100 constituents taken from the official EGX feed.
- `yahoo.py` fetches daily OHLC data through `yfinance`.
- `store.py` upserts rows into `data/raw/ohlc.csv`, keyed by `(date, symbol)`.
- `main.py` exposes all of this as a FastAPI service.

This project is the unauthenticated FastAPI foundation for an EGX equity returns pipeline. It currently provides:

- a dated local EGX70/EGX100 constituent snapshot;
- working daily OHLC ingestion from Yahoo Finance;
- idempotent local CSV persistence;
- explicit mock operations for panel construction and model execution.

Panel features, PPO training, 1-to-5 score semantics, scheduling, and continual learning are intentionally deferred.

Yahoo access is provided through the unofficial `yfinance` package. It is intended for research and personal use, has no service-level guarantee, and may not cover every EGX symbol. Yahoo identifiers are validated separately from the official Reuters codes because some securities use an ISIN-based `.CA` alias on Yahoo. Fetch summaries report every failed symbol instead of silently dropping it.

## Setup

```powershell
cd returns
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Refresh the local constituent snapshot from the official EGX feed:

```powershell
.\.venv\Scripts\python.exe scripts\snapshot_egx_universe.py
```

Run the backend:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8010
```

The interactive OpenAPI page is available at `http://127.0.0.1:8010/docs`.

## Fetch OHLC

Dates in the public request are inclusive.

```powershell
$body = @{
  universe = "egx70"
  start_date = "2026-08-01"
  end_date = "2026-08-31"
} | ConvertTo-Json

Invoke-RestMethod `
  -Method Post `
  -Uri http://127.0.0.1:8010/api/v1/data/fetch `
  -ContentType application/json `
  -Body $body
```

Successful rows are upserted into `data/raw/ohlc.csv`, keyed by `(date, yahoo_symbol)`. Generated market data is ignored by Git.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The live Yahoo test is disabled by default:

```powershell
$env:RUN_LIVE_OHLC_TESTS = "1"
.\.venv\Scripts\python.exe -m pytest -q -m live
```
