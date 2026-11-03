from pathlib import Path

import pandas as pd

from app.store import upsert_ohlc
from app.universe import Stock
from conftest import canonical_rows


STOCK = Stock("EG0001", "AAA.CA", "AAA.CA", "Alpha", True, True, "2026-08-31", True)


def test_upsert_is_idempotent_and_replaces_matching_keys(tmp_path: Path) -> None:
    path = tmp_path / "ohlc.csv"
    initial = canonical_rows(STOCK, ["2026-08-02", "2026-08-03"])
    replacement = canonical_rows(STOCK, ["2026-08-03"], fetched_at="2026-09-01T00:00:00+00:00")
    replacement.loc[:, "close"] = 222.0

    assert upsert_ohlc(path, initial) == 2
    assert upsert_ohlc(path, replacement) == 1

    stored = pd.read_csv(path)
    assert len(stored) == 2
    assert stored.loc[stored["date"].eq("2026-08-03"), "close"].item() == 222.0
    assert stored["date"].tolist() == ["2026-08-02", "2026-08-03"]
