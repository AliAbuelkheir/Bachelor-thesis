"""Public EGX discovery and price sources. This module never writes to a database."""

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation
import time
from urllib.parse import quote
from zoneinfo import ZoneInfo

import requests

CAIRO = ZoneInfo("Africa/Cairo")
EGX = "https://beta.egx.com.eg/api/bff/egx"
YAHOO = "https://query1.finance.yahoo.com/v8/finance/chart"


class SourceError(RuntimeError):
    """An upstream request or data contract failed."""


@dataclass(frozen=True)
class Instrument:
    isin: str
    symbol: str
    name: str
    kind: str
    currency: str
    listing_date: date | None = None


@dataclass(frozen=True)
class Bar:
    trade_date: date
    close: Decimal
    source: str
    source_symbol: str
    open: Decimal | None = None
    high: Decimal | None = None
    low: Decimal | None = None
    adjusted_close: Decimal | None = None
    volume: int | None = None

    def __post_init__(self):
        if self.close is None:
            raise ValueError("Close is required")
        prices = (self.open, self.high, self.low, self.close, self.adjusted_close)
        if any(p is not None and (not p.is_finite() or p <= 0) for p in prices):
            raise ValueError("Prices must be finite and positive")
        present = sum(p is not None for p in (self.open, self.high, self.low))
        if present not in (0, 3):
            raise ValueError("Open, high and low must be supplied together")
        if self.complete and not (
            self.low
            <= min(self.open, self.close)
            <= max(self.open, self.close)
            <= self.high
        ):
            raise ValueError("OHLC prices are inconsistent")
        if self.volume is not None and (
            self.volume < 0 or int(self.volume) != self.volume
        ):
            raise ValueError("Volume must be a nonnegative integer")

    @property
    def complete(self) -> bool:
        return self.open is not None


@dataclass
class History:
    bars: list[Bar] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class JsonClient:
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": "Mozilla/5.0 EGX-Data-Agent/1.0",
                "Accept": "application/json",
            }
        )

    def get(self, url: str, params: dict | None = None) -> dict:
        headers = {"x-egx-bff-request": "1"} if url.startswith(EGX + "/") else {}
        for attempt in range(3):
            time.sleep(0.25 if attempt == 0 else 2 ** (attempt - 1))
            try:
                response = self.session.get(
                    url, params=params, headers=headers, timeout=(5, 15)
                )
                if response.status_code == 429 or response.status_code >= 500:
                    if attempt < 2:
                        continue
                if not response.ok:
                    raise SourceError(f"HTTP {response.status_code}")
                payload = response.json(parse_float=Decimal)
                if not isinstance(payload, dict):
                    raise SourceError("Expected a JSON object")
                return payload
            except (requests.Timeout, requests.ConnectionError) as exc:
                if attempt == 2:
                    raise SourceError("Request timed out or connection failed") from exc
            except requests.exceptions.JSONDecodeError as exc:
                raise SourceError("Source returned non-JSON data") from exc
        raise SourceError("Request failed")

    def close(self):
        self.session.close()


def egx_rows(payload: dict) -> list[dict]:
    rows = payload.get("data")
    if payload.get("success") is not True or not isinstance(rows, list):
        raise SourceError("EGX returned an invalid response")
    count = payload.get("totalCount")
    if (count is not None and count != len(rows)) or (
        payload.get("totalPages") or 1
    ) > 1:
        raise SourceError(
            "EGX response is incomplete/paginated; refusing a truncated dataset"
        )
    if not all(isinstance(row, dict) for row in rows):
        raise SourceError("EGX returned invalid records")
    return rows


def discover(client: JsonClient) -> list[Instrument]:
    kinds = {
        "Egyptian securities-Stocks": "stock",
        "Foreign securities-Stocks": "stock",
        "ETF": "etf",
    }
    excluded = {"Egyptian securities-Funds", "Trading Rights issue"}
    currencies = {"L.E": "EGP", "US$": "USD"}
    instruments = {}
    for endpoint in ("stock-info", "listed-etfs"):
        rows = egx_rows(client.get(f"{EGX}/{endpoint}"))
        if not rows:
            raise SourceError(f"EGX {endpoint} listing is empty")
        for raw in rows:
            row = {key.lower().replace("_", ""): value for key, value in raw.items()}
            schedule = row.get("schedule")
            if schedule in excluded:
                continue
            if schedule not in kinds or row.get("curr") not in currencies:
                raise SourceError("Unrecognized EGX security type or currency")
            if endpoint == "listed-etfs" and schedule != "ETF":
                raise SourceError("Non-ETF found in the ETF listing")
            if any(
                not isinstance(row.get(key), str) or not row[key].strip()
                for key in ("isin", "reuters", "name")
            ):
                raise SourceError("EGX listing is missing a security identity")
            try:
                instrument = Instrument(
                    row["isin"].strip(),
                    row["reuters"].strip(),
                    row["name"].strip(),
                    kinds[schedule],
                    currencies[row["curr"]],
                    date.fromisoformat(row["listingdate"][:10])
                    if row.get("listingdate")
                    else None,
                )
            except (TypeError, ValueError) as exc:
                raise SourceError("Invalid EGX listing date") from exc
            # The official feed currently spells National Drilling as NDRL.CA.
            # Retain its official symbol; trim trailing punctuation only for Yahoo.
            if (
                not instrument.symbol.rstrip(".").endswith(".CA")
                or len(instrument.isin) != 12
            ):
                raise SourceError(
                    f"Unexpected EGX identifier: {instrument.isin}/{instrument.symbol}"
                )
            previous = instruments.get(instrument.isin)
            if previous is not None and previous != instrument:
                raise SourceError(f"Conflicting EGX records for {instrument.isin}")
            instruments[instrument.isin] = instrument
    return sorted(instruments.values(), key=lambda item: item.symbol)


def number(value) -> Decimal | None:
    return None if value is None else Decimal(str(value))


def volume(value) -> int | None:
    parsed = number(value)
    if parsed is None:
        return None
    if not parsed.is_finite() or parsed < 0 or parsed != parsed.to_integral_value():
        raise ValueError("Invalid traded volume")
    return int(parsed)


def parse_yahoo(
    payload: dict, instrument: Instrument, symbol: str, start: date, end: date
) -> History:
    try:
        chart = payload["chart"]
        if chart.get("error") or not chart.get("result"):
            raise SourceError("Yahoo has no history")
        result = chart["result"][0]
        meta = result["meta"]
        if meta.get("symbol") != symbol or meta.get("exchangeName") not in {
            "CAI",
            "EGX",
        }:
            raise SourceError("Yahoo security/exchange does not match EGX")
        if meta.get("currency") not in {None, instrument.currency}:
            raise SourceError("Yahoo currency conflicts with the official EGX listing")
        if meta.get("exchangeTimezoneName") not in {None, "Africa/Cairo"}:
            raise SourceError("Unexpected Yahoo exchange timezone")
        timestamps = result.get("timestamp") or []
        if not timestamps:
            raise SourceError("Yahoo has no history in the requested range")
        quote = result["indicators"]["quote"][0]
        arrays = {key: quote[key] for key in ("open", "high", "low", "close")}
        arrays["volume"] = quote.get("volume", [None] * len(timestamps))
        arrays["adjusted_close"] = (
            result["indicators"]
            .get("adjclose", [{}])[0]
            .get("adjclose", [None] * len(timestamps))
        )
        if any(len(values) != len(timestamps) for values in arrays.values()):
            raise SourceError("Yahoo returned misaligned price arrays")
        bars, rejected = {}, 0
        for index, timestamp in enumerate(timestamps):
            day = datetime.fromtimestamp(timestamp, CAIRO).date()
            if not start <= day <= end:
                continue
            try:
                prices = {
                    key: number(values[index])
                    for key, values in arrays.items()
                    if key != "volume"
                }
                if any(prices[key] is None for key in ("open", "high", "low", "close")):
                    raise ValueError("Incomplete OHLC")
                bar = Bar(
                    day,
                    source="yahoo",
                    source_symbol=symbol,
                    volume=volume(arrays["volume"][index]),
                    **prices,
                )
            except (ValueError, InvalidOperation, TypeError):
                rejected += 1
                continue
            if day in bars:
                raise SourceError("Duplicate Yahoo trading dates")
            bars[day] = bar
        if not bars:
            raise SourceError(
                "Yahoo has no valid completed OHLC bars in the requested range"
            )
        return History(
            sorted(bars.values(), key=lambda b: b.trade_date),
            [f"Rejected {rejected} invalid Yahoo rows"] if rejected else [],
        )
    except (
        AttributeError,
        KeyError,
        IndexError,
        TypeError,
        ValueError,
        OverflowError,
    ) as exc:
        raise SourceError("Malformed Yahoo history") from exc


def fetch_yahoo(
    client: JsonClient, instrument: Instrument, start: date, end: date
) -> History:
    params = {
        "period1": int(datetime.combine(start, datetime.min.time(), CAIRO).timestamp()),
        "period2": int(
            datetime.combine(
                end + timedelta(days=1), datetime.min.time(), CAIRO
            ).timestamp()
        ),
        "interval": "1d",
        "events": "history",
        "includeAdjustedClose": "true",
    }
    errors = []
    for symbol in dict.fromkeys(
        (instrument.symbol.rstrip("."), f"{instrument.isin}.CA")
    ):
        try:
            return parse_yahoo(
                client.get(f"{YAHOO}/{quote(symbol, safe='')}", params),
                instrument,
                symbol,
                start,
                end,
            )
        except SourceError as exc:
            errors.append(f"{symbol}: {exc}")
    raise SourceError("; ".join(errors))


def fetch_egx(
    client: JsonClient, instrument: Instrument, start: date, end: date
) -> History:
    days = max(1, (datetime.now(CAIRO).date() - start).days + 1)
    rows = egx_rows(
        client.get(
            f"{EGX}/price-volume-points", {"isin": instrument.isin, "date": days}
        )
    )
    bars, rejected = {}, 0
    for row in rows:
        try:
            if row["isinCode"] != instrument.isin:
                raise SourceError("EGX history returned a different ISIN")
            day = date.fromisoformat(row["tradeDate"][:10])
            if not start <= day <= end:
                continue
            close = number(row["closePrice"])
            if close is None:
                raise ValueError("Missing close")
            bar = Bar(
                day,
                close,
                "egx",
                instrument.isin,
                volume=volume(row.get("tradeVolume")),
            )
        except (KeyError, ValueError, TypeError, InvalidOperation):
            rejected += 1
            continue
        if day in bars:
            raise SourceError("Duplicate EGX trading dates")
        bars[day] = bar
    if not bars:
        raise SourceError(
            "EGX has no valid close/volume history in the requested range"
        )
    return History(
        sorted(bars.values(), key=lambda b: b.trade_date),
        [f"Rejected {rejected} invalid EGX rows"] if rejected else [],
    )


def fetch_prices(
    client: JsonClient, instrument: Instrument, start: date, end: date
) -> History:
    result = History()
    by_date = {}
    # EGX fills only dates that lack valid Yahoo OHLC; it never downgrades a bar.
    for name, provider in (("yahoo", fetch_yahoo), ("egx", fetch_egx)):
        try:
            history = provider(client, instrument, start, end)
            result.warnings.extend(history.warnings)
            for bar in history.bars:
                by_date.setdefault(bar.trade_date, bar)
        except SourceError as exc:
            result.warnings.append(f"{name}: {exc}")
    result.bars = sorted(by_date.values(), key=lambda bar: bar.trade_date)
    return result
