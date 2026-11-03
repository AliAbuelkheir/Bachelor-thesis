from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException

from .config import OHLC_PATH, STOCKS_PATH, YAHOO_MAX_WORKERS
from .pipeline import StockFetcher, fetch_and_store
from .schemas import (
    DateRangeRequest,
    FetchSummary,
    HealthResponse,
    MockOperationResponse,
    ModelRunRequest,
    UniverseSummary,
)
from .universe import UniverseError, stocks_for_universe, universe_summaries
from .yahoo import fetch_yahoo_stock


def create_app(
    *,
    stocks_path: Path = STOCKS_PATH,
    ohlc_path: Path = OHLC_PATH,
    fetcher: StockFetcher = fetch_yahoo_stock,
    max_workers: int = YAHOO_MAX_WORKERS,
) -> FastAPI:
    application = FastAPI(title="EGX Returns Pipeline", version="0.1.0")

    def require_universe(universe: str) -> None:
        try:
            stocks_for_universe(stocks_path, universe)
        except UniverseError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.get("/api/v1/health", response_model=HealthResponse)
    def get_health() -> HealthResponse:
        universe_available = stocks_path.exists()
        return HealthResponse(
            status="ok" if universe_available else "degraded",
            universe_file_available=universe_available,
            ohlc_store_available=ohlc_path.exists(),
        )

    @application.get("/api/v1/universes", response_model=list[UniverseSummary])
    def get_universes() -> list[dict[str, object]]:
        try:
            return universe_summaries(stocks_path)
        except UniverseError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.post("/api/v1/data/fetch", response_model=FetchSummary)
    def post_fetch(request: DateRangeRequest) -> FetchSummary:
        try:
            summary = fetch_and_store(
                universe=request.universe.lower(),
                start_date=request.start_date,
                end_date=request.end_date,
                stocks_path=stocks_path,
                ohlc_path=ohlc_path,
                fetcher=fetcher,
                max_workers=max_workers,
            )
        except UniverseError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if summary.status == "failed":
            raise HTTPException(status_code=502, detail=summary.model_dump(mode="json"))
        return summary

    @application.post("/api/v1/panel/build", response_model=MockOperationResponse)
    def post_panel_build(request: DateRangeRequest) -> MockOperationResponse:
        require_universe(request.universe)
        return MockOperationResponse(
            operation="panel_build",
            message="Panel construction is a placeholder and created no artifact.",
        )

    @application.post("/api/v1/model/run", response_model=MockOperationResponse)
    def post_model_run(request: ModelRunRequest) -> MockOperationResponse:
        require_universe(request.universe)
        return MockOperationResponse(
            operation="model_run",
            message="Returns-model execution is a placeholder and produced no scores.",
        )

    return application


app = create_app()
