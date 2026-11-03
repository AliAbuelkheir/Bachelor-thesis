# Robin: Portfolio Simulator

Robin is the web front end for the whole pipeline. You pick a start month, a window and a risk profile, or answer the investor questionnaire. Robin then replays what the pipeline would have built and compares it with standard benchmarks.

![Portfolio diagnostics](../docs/screenshots/simulator-report.png)

> **This is where the full pipeline lives.** The thesis built stage 2, asset-universe selection, in [`../risk`](../risk). This simulator joins it with stage 1 (the risk-tolerance questionnaire classifier) and stage 3 (the PPO weight optimizer). Those two stages aren't part of the thesis and are bundled as external artifacts under `model-artifacts/`.

## What it does

- **Two entry paths:**
  - *Quick simulation*: choose Low, Medium or High risk directly.
  - *Questionnaire*: answer a short investor profile covering age, horizon, expected return, objectives and so on. A CatBoost classifier maps the answers to a risk tier.
- **Full pipeline per run:** active EGX universe → PPO risk-bucket filter → PPO weight optimizer on the filtered universe.
- **Seven series compared** over the chosen window:
  - profile optimizer portfolio
  - profile equal weights
  - full-universe optimizer
  - full-universe equal weights
  - profile MVO
  - full-universe MVO
  - EGX30
- **Two review styles:**
  - *Monthly review* refreshes the allocation each month.
  - *Opening allocation* holds the first month's weights.
- **Report views:**
  - metric cards: return, volatility, Sharpe, Sortino and max drawdown
  - a risk/return scatter
  - a cumulative-return chart
  - a month-by-month allocation timeline with top holdings and benchmark deltas
  - a monthly returns heat table

## How it works

```
client/            React 19 + TypeScript + Vite + Recharts
ml-service/app/    FastAPI service
  main.py            routes: /api/health, /api/months, /api/risk-levels,
                     /api/simulations/fast, /api/simulations/questionnaire
  questionnaire.py   questionnaire -> CatBoost risk tier (contract-checked)
  simulation.py      builds the report from precomputed decisions
  metrics.py         return / volatility / Sharpe / Sortino / drawdown
  mvo.py             classical mean-variance benchmark
  precompute/        offline generator for the simulation store
model-artifacts/
  ranked-risk-model/            promoted PPO risk model outputs + panel data
  deployment/                   per-tier PPO weight-optimizer package
  questionnaire-risk-tolerance/ CatBoost model + hashed contract
  precomputed-simulations/      simulation_store.sqlite
```

The PPO weight optimizer doesn't run inside API requests. It runs **offline**: `app.precompute.regenerate_simulation_store` stores one decision per month and risk level in SQLite. The API reads those decisions and computes the realized diagnostics for the window you ask for, so responses are fast and deterministic.

In production, FastAPI also serves the built React app, so one container serves both the UI and the API.

## Run locally

This needs the Python environment from [`../risk`](../risk). See the root README.

```powershell
# from portfolio-simulator/
..\risk\.venv\Scripts\python.exe -m pip install -r ml-service\requirements-dev.txt
npm install
npm run dev
```

- Front end: http://localhost:5173
- API and OpenAPI docs: http://127.0.0.1:8000/docs

The `dev` scripts point at `..\risk\.venv\Scripts\python.exe`, which is a Windows path. On macOS or Linux, start the API yourself:

```bash
../risk/.venv/bin/python -m uvicorn app.main:app --app-dir ml-service --port 8000 --reload
npm --prefix client run dev
```

## Tests

```powershell
npm test            # type check + client tests (Vitest) + ML service tests (pytest)
```

## Regenerate the simulation store

Rerun this after changing the model or the data:

```powershell
cd ml-service
..\..\risk\.venv\Scripts\python.exe -m pip install -r requirements-regenerate.txt
..\..\risk\.venv\Scripts\python.exe -m app.precompute.regenerate_simulation_store
```

## Deploy

The `Dockerfile` builds the client with Node 22, then runs FastAPI on Python 3.12. `render.yaml` and [`docs/deployment.md`](docs/deployment.md) describe the Render setup. The health check is `/api/health`.

```powershell
docker build -t robin-simulator .
docker run -p 8000:8000 robin-simulator
```

All results are historical simulation diagnostics, not guarantees of future performance.
