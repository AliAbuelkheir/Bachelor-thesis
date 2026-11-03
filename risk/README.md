# Ranked-Risk PPO Model

This is the research core of the project and the part the thesis builds: **stage 2 of 3, asset-universe selection**. The full pipeline, which adds risk-tolerance profiling and weight optimization, is in [`../portfolio-simulator`](../portfolio-simulator).

It is a **month-level reinforcement-learning model** that scores every asset in the Egyptian market by risk. Those scores are used to build investor-suitable low-, medium- and high-risk universes before any weights are allocated.

![Predicted vs realized risk rank](outputs/best_model/test_visualizations/test_rank_alignment.png)

## What it does

- **Asset universe:**
  - 91-day T-bills (money market)
  - 5-year government bonds
  - the EGX30 index
  - a real-estate (REIT) index
  - 24K gold in EGP
  - every EGX30 constituent stock, from the month its real history begins
- **Macro context:** USD/EGP and CPI.
- **Output:** one risk score per active asset per month, ranked from lowest to highest predicted risk.
- **Target:** `realized_risk`, a within-month rank blend of realized volatility, downside deviation and max drawdown.

## How it works

**1. Data engineering** (`src/data_processing/`)

- Investing.com-style CSVs in `rawData/` are parsed, cleaned and aligned to the EGX Sunday–Thursday calendar.
- Bond and money-market *yields* are converted to price proxies, so returns and ranges can be computed the same way as for prices.
- Two canonical files come out of this step:
  - `data/ready/daily_market_series.csv`: the cleaned daily reference
  - `data/ready/monthly_asset_panel.csv`: one row per `(month, asset)`, the only input the model sees
- Features use only the **trailing 3 full months**:
  - EGARCH volatility (walk-forward)
  - downside deviation
  - max drawdown
  - volume
  - ATR%
  - beta to EGX30
  - price/SMA20
  - RSI-14
  - distance to the 3-month high
  - USD volatility
  - CPI trajectory
  - the downside tail ratio
- Asset features are normalized cross-sectionally within each month. Asset identity never enters the model.

**2. RL environment** (`src/environment/asset_risk_env.py`)

- One episode is one decision month. The observation is a `(max_assets, features)` tensor plus a mask for assets that don't exist that month.
- The reward is computed once, after the whole universe is scored:
  `0.7 × Spearman(predicted, realized) + 0.3 × (1 − MSE)`.
- Padded rows never contribute to the log-probability, entropy, loss or reward.

**3. Policy and training** (`src/training/`)

- `policy.py` is a masked **shared-scorer** PPO policy (Stable-Baselines3): the same network scores every asset, with pooled month context. The winning framework is `pit_3m_flat_context`, which concatenates months *t−3 … t−1*.
- Several frameworks, including daily-strip CNNs and flat daily features, were compared on identical decision months before this one was locked in. See `docs/framework_phase.md`.
- The work ran through feature ablations (`feature_phase.py`), Optuna PPO tuning (`tune_ppo.py`) and three-seed reruns of the top candidates (`top_candidate_reruns.py`).
- The best model is chosen on **validation only** and promoted to `outputs/best_model/`.

**4. Evaluation** (`src/training/evaluate.py`, `portfolio_evaluation.py`)

- Splits are chronological:

  | Split | Months |
  | --- | --- |
  | Train | 2011-01 to 2022-12 |
  | Validation | 2023-01 to 2025-02 |
  | Test | 2025-03 to 2026-01 |

- Risk buckets are compared against the full universe, random rankings and an oracle upper bound.

### Results (test split)

| Metric | Value |
| --- | ---: |
| Spearman rank correlation | 0.665 |
| High-risk top-25% overlap | 0.495 |
| Monotonic bucket months | 11 / 11 |
| Mean realized risk, low / full / high | 0.239 / 0.500 / 0.688 |

The full methodology and every decision are in [`docs/project_guide.md`](docs/project_guide.md).

## Run it

You need Python 3.12.

```powershell
cd risk
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**Build and validate the datasets:**

```powershell
.\.venv\Scripts\python.exe src\data_processing\build_model_dataset.py
.\.venv\Scripts\python.exe src\data_processing\validate_model_dataset.py
```

**Run the tests.** They check feature correctness, leakage, masking and split integrity.

```powershell
.\.venv\Scripts\python.exe -m pytest tests
```

**Train and evaluate:**

```powershell
.\.venv\Scripts\python.exe src\training\train.py --setup-id PPO-CANONICAL --framework-id pit_3m_flat_context --study-phase feature_comparison --total-timesteps 4096
.\.venv\Scripts\python.exe src\training\evaluate.py --checkpoint-path outputs\generated\runs\experiments\PPO-CANONICAL\best_model.zip --framework-id pit_3m_flat_context --output-dir outputs\generated\runs\experiments\PPO-CANONICAL\reevaluation --split-name all
```

**Rerun the top candidates and the bucket evaluation:**

```powershell
.\.venv\Scripts\python.exe -m src.training.top_candidate_reruns --tuned-candidate refined50 --seeds 42 7 13 --total-timesteps 32768
.\.venv\Scripts\python.exe -m src.training.portfolio_evaluation
```

Generated runs go to `outputs/generated/`, which git ignores. Only `outputs/best_model/` is committed.

## Layout

```
rawData/               source market + macro CSVs
data/ready/            canonical daily series + monthly panel
src/data_processing/   cleaning, features, targets, validation
src/environment/       month-level Gymnasium environment
src/training/          policy, training, tuning, evaluation, promotion
outputs/best_model/    promoted model + metrics + test visualizations
tests/                 data-engineering and training-pipeline tests
docs/                  methodology, phase logs, literature tracker
```
