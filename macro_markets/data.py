from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from io import StringIO

import numpy as np
import pandas as pd
import requests


FRED_SERIES = {
    "CPIAUCSL": "Consumer Price Index for All Urban Consumers",
    "FEDFUNDS": "Federal Funds Effective Rate",
    "INDPRO": "Industrial Production Index",
}
YAHOO_SYMBOLS = {"SPY": "SPY", "TLT": "TLT", "UUP": "UUP"}
REQUEST_HEADERS = {"User-Agent": "MacroToMarketsDashboard/1.0"}
REQUEST_TIMEOUT = (5, 20)


def _fred_series(series_id: str) -> pd.Series:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    response = requests.get(url, headers=REQUEST_HEADERS, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    frame = pd.read_csv(StringIO(response.text))
    if frame.empty or len(frame.columns) < 2:
        raise ValueError(f"FRED returned no observations for {series_id}.")
    date_column, value_column = frame.columns[:2]
    frame[date_column] = pd.to_datetime(frame[date_column], errors="coerce")
    frame[value_column] = pd.to_numeric(frame[value_column], errors="coerce")
    series = frame.dropna(subset=[date_column, value_column]).set_index(date_column)[value_column]
    if series.empty:
        raise ValueError(f"FRED returned no usable observations for {series_id}.")
    return series.rename(series_id).sort_index()


def _yahoo_adjusted_close(symbol: str) -> pd.Series:
    """Fetch split- and dividend-adjusted daily closes from Yahoo's chart endpoint."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    start = int(pd.Timestamp("2000-01-01", tz="UTC").timestamp())
    end = int((pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=1)).timestamp())
    response = requests.get(
        url,
        params={
            "period1": start,
            "period2": end,
            "interval": "1d",
            "events": "history",
            "includeAdjustedClose": "true",
        },
        headers=REQUEST_HEADERS,
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict) or not isinstance(payload.get("chart"), dict):
        raise ValueError(f"Yahoo Finance returned an invalid response for {symbol}.")
    chart = payload["chart"]
    error = chart.get("error")
    if error:
        description = error.get("description", str(error)) if isinstance(error, dict) else str(error)
        raise ValueError(f"Yahoo Finance returned an error for {symbol}: {description}")

    results = chart.get("result") or []
    if not results:
        raise ValueError(f"Yahoo Finance returned no price history for {symbol}.")
    result = results[0]
    if not isinstance(result, dict):
        raise ValueError(f"Yahoo Finance returned an invalid price history for {symbol}.")
    timestamps = result.get("timestamp") or []
    indicators = result.get("indicators", {})
    if not isinstance(indicators, dict):
        raise ValueError(f"Yahoo Finance returned invalid price indicators for {symbol}.")
    adjusted = indicators.get("adjclose") or []
    if adjusted and not isinstance(adjusted[0], dict):
        raise ValueError(f"Yahoo Finance returned invalid adjusted closes for {symbol}.")
    adjusted_values = adjusted[0].get("adjclose") if adjusted else None
    if not timestamps or adjusted_values is None:
        raise ValueError(f"Yahoo Finance returned no adjusted closes for {symbol}.")
    if len(timestamps) != len(adjusted_values):
        raise ValueError(f"Yahoo Finance returned mismatched dates and prices for {symbol}.")

    dates = pd.to_datetime(timestamps, unit="s", utc=True).tz_convert(None).normalize()
    prices = pd.Series(adjusted_values, index=dates, name=symbol, dtype="float64").dropna()
    if prices.empty or (prices <= 0).any():
        raise ValueError(f"Yahoo Finance returned no valid adjusted closes for {symbol}.")
    return prices.sort_index().rename(symbol)


def load_public_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download no-key FRED macro series and Yahoo Finance adjusted ETF prices."""
    with ThreadPoolExecutor(max_workers=len(FRED_SERIES) + len(YAHOO_SYMBOLS)) as pool:
        macro_requests = {
            series_id: pool.submit(_fred_series, series_id) for series_id in FRED_SERIES
        }
        market_requests = {
            ticker: pool.submit(_yahoo_adjusted_close, ticker)
            for ticker in YAHOO_SYMBOLS.values()
        }
        macro = pd.concat([future.result() for future in macro_requests.values()], axis=1)
        markets = pd.concat([future.result() for future in market_requests.values()], axis=1)
    return macro, markets


def load_demo_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return deterministic simulated monthly data for offline exploration."""
    from .analysis import build_macro_features

    rng = np.random.default_rng(42)
    dates = pd.date_range("2000-01-01", periods=324, freq="MS")
    t = np.arange(len(dates))
    inflation_yoy = (
        2.4
        + 0.85 * np.sin(t / 23)
        + 0.4 * np.sin(t / 7)
        + rng.normal(0, 0.22, len(t))
    )
    policy_rate = 2.6 + 0.8 * (inflation_yoy - 2.4) + 0.45 * np.sin(t / 31)
    policy_rate = pd.Series(policy_rate).ewm(alpha=0.13).mean().clip(0, 7).to_numpy()
    production_yoy = 2.1 + 1.2 * np.sin(t / 35) + rng.normal(0, 0.45, len(t))

    macro = pd.DataFrame(
        {
            "CPIAUCSL": 100 * np.cumprod(1 + inflation_yoy / 1200),
            "FEDFUNDS": policy_rate,
            "INDPRO": 100 * np.cumprod(1 + production_yoy / 1200),
        },
        index=dates,
    )
    features = build_macro_features(macro)
    factor_values = features.shift(2).fillna(0).to_numpy()
    sensitivities = np.array(
        [
            [-0.08, -0.16, 0.12],
            [-0.22, -0.3, 0.08],
            [0.14, 0.04, 0.1],
        ]
    )
    monthly_returns = factor_values @ sensitivities.T + rng.normal(
        0, [3.2, 2.8, 1.7], (len(features), len(YAHOO_SYMBOLS))
    )
    prices = pd.DataFrame(
        100 * np.cumprod(1 + monthly_returns / 100, axis=0),
        index=features.index,
        columns=list(YAHOO_SYMBOLS),
    )
    return macro, prices
