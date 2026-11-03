from __future__ import annotations

from pathlib import Path

import pandas as pd

from .yahoo import OHLC_COLUMNS


def upsert_ohlc(path: Path, rows: pd.DataFrame) -> int:
    missing = [column for column in OHLC_COLUMNS if column not in rows.columns]
    if missing:
        raise ValueError(f"New OHLC rows are missing columns: {missing}")

    path.parent.mkdir(parents=True, exist_ok=True)
    existing = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=OHLC_COLUMNS)
    existing_missing = [column for column in OHLC_COLUMNS if column not in existing.columns]
    if existing_missing:
        raise ValueError(f"Stored OHLC data is missing columns: {existing_missing}")

    combined = (
        rows[OHLC_COLUMNS].copy()
        if existing.empty
        else pd.concat([existing[OHLC_COLUMNS], rows[OHLC_COLUMNS]], ignore_index=True)
    )
    combined["date"] = pd.to_datetime(combined["date"], errors="raise").dt.strftime("%Y-%m-%d")
    combined = combined.drop_duplicates(subset=["date", "yahoo_symbol"], keep="last")
    combined = combined.sort_values(["yahoo_symbol", "date"]).reset_index(drop=True)

    temporary = path.with_suffix(path.suffix + ".tmp")
    combined.to_csv(temporary, index=False)
    temporary.replace(path)
    return len(rows)
