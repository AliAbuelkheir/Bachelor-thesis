# Portfolio Optimization

**Building investor-suitable asset universes for the Egyptian market with reinforcement learning.**

Most portfolio optimizers take the list of assets as given and only decide the weights. This project adds a step before that. A **PPO (Proximal Policy Optimization) agent** learns to rank every asset in the Egyptian market by its expected realized risk. Those rankings become low-, medium- and high-risk universes matched to an investor's risk tolerance, and a weight optimizer then allocates capital inside the chosen universe.

> **Scope of this thesis.** A full portfolio-optimization pipeline has three stages:
>
> 1. **Risk-tolerance profiling:** decide what kind of investor someone is.
> 2. **Asset-universe selection:** decide which assets suit that investor.
> 3. **Weight optimization:** decide how much to put in each asset.
>
> **This thesis builds stage 2**: the PPO ranked-risk model and its data pipeline in [`risk/`](risk/). Stages 1 and 3, the questionnaire classifier and the weight optimizer, are not part of this work. They were integrated only so the complete flow can be demonstrated, and the full end-to-end pipeline is in [`portfolio-simulator/`](portfolio-simulator/).

The repository includes the data engineering, the PPO ranked-risk model, and **Robin**, a React web simulator that replays the full three-stage pipeline on historical data.

This is my bachelor thesis at the German University in Cairo. The full thesis is in [`thesis/Ali_Abuelkheir_thesis.pdf`](thesis/Ali_Abuelkheir_thesis.pdf).

![Robin simulator: portfolio diagnostics](docs/screenshots/simulator-report.png)

---

## How it works

```mermaid
flowchart LR
    subgraph Data["Data engineering (risk/)"]
        RAW["Raw EGX market files<br/>stocks, bonds, money market,<br/>gold, FX, macro"] --> CLEAN["Clean + derive returns"]
        CLEAN --> PANEL["Monthly asset panel<br/>one row per (month, asset)<br/>trailing 3-month features"]
    end

    subgraph Model["Ranked-risk model (risk/)"]
        PANEL --> PPO["Masked shared-scorer<br/>PPO policy"]
        PPO --> SCORES["Risk score per asset"]
        SCORES --> BUCKETS["Low / Medium / High<br/>risk universes"]
    end

    subgraph App["Robin simulator (portfolio-simulator/)"]
        Q["Investor questionnaire"] --> CAT["CatBoost risk-tolerance<br/>classifier"]
        CAT --> PICK["Pick matching universe"]
        BUCKETS --> PICK
        PICK --> OPT["PPO weight optimizer<br/>(per risk tier)"]
        OPT --> REPORT["Historical diagnostics vs.<br/>equal weight, MVO, EGX30"]
    end
```

1. **Data engineering.** Raw files for Egyptian equities, bonds, money-market yields, gold, FX and macro series are cleaned and turned into one canonical monthly panel. Each month's features use only the trailing three full months, which avoids look-ahead leakage. The features include EGARCH volatility, downside deviation, max drawdown, ATR, beta to EGX30, RSI, distance from the 3-month high, USD volatility and CPI trajectory. Tests check feature correctness and leakage.
2. **Ranked-risk PPO model.** Each month is one RL episode. A single shared policy scores every active asset, and a padding mask handles the universe changing size over time. After the whole universe is scored, the reward is `0.7 × Spearman(predicted, realized) + 0.3 × (1 − MSE)`. Months are split chronologically into train, validation and test sets, and hyperparameters are tuned with Optuna over three seeds.
3. **Universe selection.** The scores are cut into overlapping risk buckets (`tail_30_overlap`). Conservative investors get the lowest-risk assets and aggressive investors the highest.
4. **Investor profiling and allocation (integrated, not part of this thesis).** In the simulator, a questionnaire feeds a CatBoost classifier that predicts the investor's risk tier. A PPO weight optimizer for that tier then allocates long-only weights that sum to one inside the selected universe.
5. **Simulation.** Robin replays any month from 2023-01 onward over a 1-month to 32-month window. It compares the pipeline portfolio against equal-weight, mean-variance (MVO) and EGX30 benchmarks, with monthly rebalancing review.

## Results

The test window is the held-out months **2025-03 to 2026-01**. These are historical diagnostics, not a promise of future returns.

**The model separates risk cleanly.** The promoted model reaches a test Spearman rank correlation of **0.665** between predicted and realized risk, and its high-risk top-25% overlap is **0.495**. The buckets are ordered correctly in **11 of 11** test months.

| Universe | Mean realized risk | Cumulative return | Max drawdown |
| --- | ---: | ---: | ---: |
| Full universe (reference) | 0.500 | 49.6% | 0.0% |
| **Low-risk** (conservative) | **0.239** | 29.9% | −1.9% |
| **Medium-risk** (balanced) | **0.536** | 50.2% | 0.0% |
| **High-risk** (aggressive) | **0.688** | 86.2% | −4.0% |

The conservative universe carries less than half the realized risk of the full market. The aggressive universe takes more risk and, in this window, earned more.

| Bucket method | Monotonic months | High−low risk spread |
| --- | ---: | ---: |
| **`tail_30_overlap`** (selected) | **11/11** | **0.449** |
| `tercile_no_overlap` | 10/11 | 0.426 |
| `overlap_40_50` | 11/11 | 0.356 |
| `wide_overlap_50_60` | 11/11 | 0.317 |

![Predicted vs realized risk rank on the test split](risk/outputs/best_model/test_visualizations/test_rank_alignment.png)

### Caveats

- The model is trained to rank **risk**, not to predict returns. Return, Sharpe, Sortino and drawdown are reported as economic diagnostics, not as optimized targets.
- The test window is short (11 months) and comes from one market, so a strong high-risk return there doesn't make that a general rule.
- In the simulator, the full pipeline doesn't beat every benchmark in every window. Some periods favour equal weights or full-universe MVO. Robin is built to show those comparisons honestly rather than to pick favourable windows.
- The questionnaire classifier (stage 1) and the weight-optimizer models (stage 3) aren't part of this thesis. They are bundled as external artifacts so the simulator can show the full pipeline, and the simulator checks them at runtime with a hashed contract. The results above come from stage 2 alone.

## Screenshots

| Run setup and questionnaire | Monthly allocation review |
| --- | --- |
| ![Setup](docs/screenshots/simulator-setup.png) | ![Monthly review](docs/screenshots/simulator-monthly-review.png) |

## Repository layout

| Folder | What it is |
| --- | --- |
| [`risk/`](risk/) | **The thesis contribution (stage 2).** It holds the data pipeline, the PPO ranked-risk model, training, tuning, evaluation and the promoted best model. |
| [`portfolio-simulator/`](portfolio-simulator/) | **Robin**, the web simulator and **the full three-stage pipeline end to end**. A React 19 + TypeScript (Vite) front end talks to a FastAPI ML service, and the pipeline's output is precomputed into SQLite. It ships as a Docker image for Render. |
| [`returns/`](returns/) | Follow-up work: a FastAPI backend that ingests daily OHLC data for the EGX70/EGX100 universes, as groundwork for a returns-aware model. |
| [`market-data/`](market-data/) | Follow-up work: a Dockerized data agent that discovers EGX stocks and ETFs and stores daily prices in a local Supabase database. |
| [`defense/`](defense/) | Thesis defense material: diagrams, the slide guide, the speaker script and the build scripts for the figures. |
| [`thesis/`](thesis/) | The final thesis PDF and its assets. |
| [`docs/`](docs/) | Screenshots used in this README. |

Each folder has its own README covering what it does, how it works and how to run it.

## Quick start

You need **Python 3.12** and **Node.js 20+**. The commands below are for Windows PowerShell. On macOS or Linux, use `.venv/bin/python` instead of `.\.venv\Scripts\python.exe`.

**1. Set up the model environment.** The simulator's ML service reuses it.

```powershell
cd risk
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r ..\portfolio-simulator\ml-service\requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest tests
```

**2. Run the simulator.**

```powershell
cd ..\portfolio-simulator
npm install
npm run dev
```

Open http://localhost:5173. The FastAPI service runs on port 8000, and its docs are at http://127.0.0.1:8000/docs.

**Or run it with Docker:**

```powershell
cd portfolio-simulator
docker build -t robin-simulator .
docker run -p 8000:8000 robin-simulator
```

The container serves the built React app and the API together at http://localhost:8000.

## Tech stack

- **ML:** PyTorch, Stable-Baselines3 (PPO), Gymnasium, Optuna, `arch` (EGARCH), CatBoost, pandas, NumPy, SciPy
- **Backend:** FastAPI, Pydantic, SQLite (precomputed simulation store)
- **Front end:** React 19, TypeScript, Vite, Recharts, Vitest + Testing Library
- **Infrastructure:** Docker, Render, Supabase (local) for the market-data agent

## Author

**Ali Abuelkheir**, B.Sc. Computer Science and Engineering, German University in Cairo.
