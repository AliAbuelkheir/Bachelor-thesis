from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class DateRangeRequest(BaseModel):
    universe: str = Field(min_length=1)
    start_date: date
    end_date: date

    @model_validator(mode="after")
    def validate_dates(self) -> "DateRangeRequest":
        if self.end_date < self.start_date:
            raise ValueError("end_date must be on or after start_date")
        if self.start_date > date.today():
            raise ValueError("start_date cannot be in the future")
        return self


class ModelRunRequest(BaseModel):
    universe: str = Field(min_length=1)
    decision_date: date


class FailedSymbol(BaseModel):
    yahoo_symbol: str
    reason: str


class FetchSummary(BaseModel):
    status: Literal["complete", "partial", "failed"]
    provider: Literal["yahoo"] = "yahoo"
    universe: str
    requested_symbol_count: int
    succeeded_symbol_count: int
    failed_symbol_count: int
    failed_symbols: list[FailedSymbol]
    rows_written: int
    date_min: date | None
    date_max: date | None
    output_path: str
    fetched_at: datetime


class UniverseSummary(BaseModel):
    universe: Literal["egx70", "egx100"]
    enabled_stock_count: int
    as_of: date


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    provider: Literal["yahoo"] = "yahoo"
    universe_file_available: bool
    ohlc_store_available: bool


class MockOperationResponse(BaseModel):
    status: Literal["mock"] = "mock"
    operation: Literal["panel_build", "model_run"]
    message: str
