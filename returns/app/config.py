from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _project_path(variable_name: str, default: str) -> Path:
    configured = Path(os.getenv(variable_name, default))
    return configured if configured.is_absolute() else PROJECT_ROOT / configured


STOCKS_PATH = _project_path("RETURNS_STOCKS_PATH", "config/stocks.csv")
OHLC_PATH = _project_path("RETURNS_OHLC_PATH", "data/raw/ohlc.csv")
YAHOO_TIMEOUT_SECONDS = float(os.getenv("YAHOO_TIMEOUT_SECONDS", "15"))
YAHOO_MAX_WORKERS = max(1, int(os.getenv("YAHOO_MAX_WORKERS", "8")))
