from __future__ import annotations

from io import StringIO

import numpy as np
import pandas as pd
import requests


FRED_SERIES = {
    "CPIAUCSL": "Consumer Price Index for All Urban Consumers",
    "FEDFUNDS": "Federal Funds Effective Rate",
    "INDPRO": "Industrial Production Index",
}
STOOQ_SYMBOLS = {"SPY": "spy.us", "TLT": "tlt.us", "UUP": "uup.us"}
REQUEST_HEADERS = {"User-Agent": "MacroToMarketsDashboard/1.0"}


def _fred_series(series_id: str) -> pd.Series:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    response = requests.get(url, headers=REQUEST_HEADERS, timeout=30)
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


def _stooq_close(symbol: str) -> pd.Series:
    url = f"https://stooq.com/q/d/l/?s={symbol}&i=d"
    response = requests.get(url, headers=REQUEST_HEADERS, timeout=30)
    response.raise_for_status()
    frame = pd.read_csv(StringIO(response.text))
    if frame.empty or not {"Date", "Close"}.issubset(frame.columns):
        raise ValueError(f"Stooq returned no usable daily prices for {symbol}.")
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    frame["Close"] = pd.to_numeric(frame["Close"], errors="coerce")
    prices = frame.dropna(subset=["Date", "Close"]).set_index("Date")["Close"]
    if prices.empty:
        raise ValueError(f"Stooq returned no usable daily prices for {symbol}.")
    return prices.rename(next(key for key, value in STOOQ_SYMBOLS.items() if value == symbol))


def load_public_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download no-key FRED macro series and Stooq ETF daily close prices."""
    macro = pd.concat([_fred_series(series_id) for series_id in FRED_SERIES], axis=1)
    markets = pd.concat([_stooq_close(symbol) for symbol in STOOQ_SYMBOLS.values()], axis=1)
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
    features = build_macro_features(macro).reindex(dates, method="nearest").fillna(0)
    factor_values = features.to_numpy()
    sensitivities = np.array(
        [
            [-0.08, -0.16, 0.12],
            [-0.22, -0.3, 0.08],
            [0.14, 0.04, 0.1],
        ]
    )
    monthly_returns = factor_values @ sensitivities.T + rng.normal(
        0, [3.2, 2.8, 1.7], (len(dates), len(STOOQ_SYMBOLS))
    )
    prices = pd.DataFrame(
        100 * np.cumprod(1 + monthly_returns / 100, axis=0),
        index=dates,
        columns=list(STOOQ_SYMBOLS),
    )
    return macro, prices
