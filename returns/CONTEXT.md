# Returns

This context manages Egyptian equity price history and the lifecycle of a future model that will classify return-oriented investment quality.

## Language

**Stock Universe**:
The enabled EGX securities selected from a dated local constituent snapshot.
_Avoid_: Portfolio, holdings

**OHLC Bar**:
One security's observed open, high, low, and close prices for one trading date.
_Avoid_: Monthly state

**Fetch Run**:
A bounded attempt to retrieve and persist OHLC bars for one stock universe and date range.
_Avoid_: Training run

**Panel Build**:
The future operation that derives one model-ready monthly panel from persisted market data.
_Avoid_: Fetch run

**Model Run**:
The future operation that applies the returns-oriented model lifecycle to a prepared panel.
_Avoid_: Risk scoring

**Return-Quality Score**:
The future 1-to-5 classification of investment quality whose target definition is not yet established.
_Avoid_: Risk score, guaranteed return
