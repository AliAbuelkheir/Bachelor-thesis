from datetime import date
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from app.main import create_app
from app.universe import Stock
from conftest import canonical_rows


def test_health_and_universe_contracts(stocks_path: Path, tmp_path: Path) -> None:
    client = TestClient(create_app(stocks_path=stocks_path, ohlc_path=tmp_path / "ohlc.csv"))

    health = client.get("/api/v1/health")
    universes = client.get("/api/v1/universes")

    assert health.status_code == 200
    assert health.json() == {
        "status": "ok",
        "provider": "yahoo",
        "universe_file_available": True,
        "ohlc_store_available": False,
    }
    assert universes.status_code == 200
    assert universes.json() == [
        {"universe": "egx70", "enabled_stock_count": 2, "as_of": "2026-08-31"},
        {"universe": "egx100", "enabled_stock_count": 2, "as_of": "2026-08-31"},
    ]


def test_fetch_persists_rows_and_reports_complete(stocks_path: Path, tmp_path: Path) -> None:
    output = tmp_path / "ohlc.csv"

    def fetcher(stock: Stock, start_date: date, end_date: date) -> pd.DataFrame:
        assert start_date == date(2026, 8, 2)
        assert end_date == date(2026, 8, 3)
        return canonical_rows(stock, ["2026-08-02", "2026-08-03"])

    client = TestClient(create_app(stocks_path=stocks_path, ohlc_path=output, fetcher=fetcher, max_workers=2))
    response = client.post(
        "/api/v1/data/fetch",
        json={"universe": "egx70", "start_date": "2026-08-02", "end_date": "2026-08-03"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "complete"
    assert payload["requested_symbol_count"] == 2
    assert payload["succeeded_symbol_count"] == 2
    assert payload["failed_symbol_count"] == 0
    assert payload["rows_written"] == 4
    assert payload["date_min"] == "2026-08-02"
    assert payload["date_max"] == "2026-08-03"
    assert output.exists()


def test_fetch_reports_partial_symbol_failures(stocks_path: Path, tmp_path: Path) -> None:
    def fetcher(stock: Stock, _start_date: date, _end_date: date) -> pd.DataFrame:
        if stock.yahoo_symbol == "BBB.CA":
            raise RuntimeError("No Yahoo history")
        return canonical_rows(stock, ["2026-08-03"])

    client = TestClient(
        create_app(stocks_path=stocks_path, ohlc_path=tmp_path / "ohlc.csv", fetcher=fetcher, max_workers=2)
    )
    response = client.post(
        "/api/v1/data/fetch",
        json={"universe": "egx100", "start_date": "2026-08-03", "end_date": "2026-08-03"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "partial"
    assert payload["succeeded_symbol_count"] == 1
    assert payload["failed_symbols"] == [{"yahoo_symbol": "BBB.CA", "reason": "No Yahoo history"}]


def test_fetch_returns_502_when_every_symbol_fails(stocks_path: Path, tmp_path: Path) -> None:
    def fetcher(_stock: Stock, _start_date: date, _end_date: date) -> pd.DataFrame:
        raise RuntimeError("provider unavailable")

    client = TestClient(
        create_app(stocks_path=stocks_path, ohlc_path=tmp_path / "ohlc.csv", fetcher=fetcher, max_workers=2)
    )
    response = client.post(
        "/api/v1/data/fetch",
        json={"universe": "egx70", "start_date": "2026-08-03", "end_date": "2026-08-03"},
    )

    assert response.status_code == 502
    assert response.json()["detail"]["status"] == "failed"
    assert not (tmp_path / "ohlc.csv").exists()


def test_date_and_universe_validation(stocks_path: Path, tmp_path: Path) -> None:
    client = TestClient(create_app(stocks_path=stocks_path, ohlc_path=tmp_path / "ohlc.csv"))

    reversed_dates = client.post(
        "/api/v1/data/fetch",
        json={"universe": "egx70", "start_date": "2026-08-04", "end_date": "2026-08-03"},
    )
    future_only = client.post(
        "/api/v1/data/fetch",
        json={"universe": "egx70", "start_date": "2099-01-01", "end_date": "2099-01-02"},
    )
    unknown = client.post(
        "/api/v1/panel/build",
        json={"universe": "egx30", "start_date": "2026-08-03", "end_date": "2026-08-03"},
    )

    assert reversed_dates.status_code == 422
    assert future_only.status_code == 422
    assert unknown.status_code == 400


def test_mock_operations_return_200_and_create_no_artifacts(stocks_path: Path, tmp_path: Path) -> None:
    output = tmp_path / "ohlc.csv"
    client = TestClient(create_app(stocks_path=stocks_path, ohlc_path=output))

    panel = client.post(
        "/api/v1/panel/build",
        json={"universe": "egx70", "start_date": "2026-08-01", "end_date": "2026-08-31"},
    )
    model = client.post(
        "/api/v1/model/run",
        json={"universe": "egx100", "decision_date": "2026-08-31"},
    )

    assert panel.status_code == 200
    assert panel.json()["status"] == "mock"
    assert panel.json()["operation"] == "panel_build"
    assert model.status_code == 200
    assert model.json()["status"] == "mock"
    assert model.json()["operation"] == "model_run"
    assert not output.exists()
