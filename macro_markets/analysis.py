from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd


FEATURE_LABELS = {
    "inflation_surprise": "Inflation surprise proxy",
    "rate_surprise": "Rate surprise proxy",
    "growth_surprise": "Growth surprise proxy",
}
FEATURE_COLUMNS = list(FEATURE_LABELS)
ASSET_LABELS = {
    "SPY": "U.S. equities (SPY)",
    "TLT": "Long Treasuries (TLT)",
    "UUP": "U.S. dollar (UUP)",
}


def _monthly_last(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    dated = frame.copy()
    dated.index = pd.to_datetime(dated.index)
    monthly = dated.groupby(dated.index.to_period("M")).last()
    monthly.index = monthly.index.to_timestamp("M")
    return monthly.sort_index()


def build_macro_features(macro: pd.DataFrame) -> pd.DataFrame:
    """Create monthly changes relative to the prior year's average change."""
    required = {"CPIAUCSL", "FEDFUNDS", "INDPRO"}
    missing = required.difference(macro.columns)
    if missing:
        raise ValueError(f"Macro data is missing required series: {', '.join(sorted(missing))}")

    monthly = _monthly_last(macro[list(required)])
    cpi_yoy = monthly["CPIAUCSL"].pct_change(12) * 100
    production_yoy = monthly["INDPRO"].pct_change(12) * 100
    indicator_changes = pd.DataFrame(
        {
            "inflation_surprise": cpi_yoy.diff(),
            "rate_surprise": monthly["FEDFUNDS"].diff(),
            "growth_surprise": production_yoy.diff(),
        },
        index=monthly.index,
    )
    trailing_average = indicator_changes.rolling(12, min_periods=8).mean().shift(1)
    return indicator_changes.subtract(trailing_average).dropna()


def build_monthly_panel(macro: pd.DataFrame, market_prices: pd.DataFrame) -> pd.DataFrame:
    """Align macro proxies with monthly ETF close-to-close returns."""
    missing_assets = set(ASSET_LABELS).difference(market_prices.columns)
    if missing_assets:
        raise ValueError(
            f"Market data is missing required assets: {', '.join(sorted(missing_assets))}"
        )

    features = build_macro_features(macro)
    prices = _monthly_last(market_prices[list(ASSET_LABELS)])
    returns = prices.pct_change(fill_method=None) * 100
    returns.columns = list(ASSET_LABELS)
    return (
        features.shift(2)
        .join(returns, how="inner")
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )


def _fit_linear_model(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    design = np.column_stack((np.ones(len(x)), x))
    coefficients, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    return coefficients


def _r_squared(actual: np.ndarray, predicted: np.ndarray, baseline: float) -> float:
    total = np.sum((actual - baseline) ** 2)
    if total == 0:
        return float("nan")
    return float(1 - np.sum((actual - predicted) ** 2) / total)


def evaluate_holdout(panel: pd.DataFrame, test_fraction: float = 0.2) -> pd.DataFrame:
    """Fit on the earlier observations and score predictions on the latest period."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1.")
    missing = set(FEATURE_COLUMNS + list(ASSET_LABELS)).difference(panel.columns)
    if missing:
        raise ValueError(f"Panel is missing required columns: {', '.join(sorted(missing))}")
    if len(panel) < 10:
        raise ValueError("At least 10 monthly observations are required for a holdout check.")

    split = int(len(panel) * (1 - test_fraction))
    if split < 2 or split >= len(panel):
        raise ValueError("The selected split does not leave enough train and holdout observations.")
    x = panel[FEATURE_COLUMNS].to_numpy(dtype=float)
    results = []
    for asset in ASSET_LABELS:
        y = panel[asset].to_numpy(dtype=float)
        coefficients = _fit_linear_model(x[:split], y[:split])
        train_prediction = np.column_stack((np.ones(split), x[:split])) @ coefficients
        holdout_prediction = (
            np.column_stack((np.ones(len(y) - split), x[split:])) @ coefficients
        )
        training_mean = float(np.mean(y[:split]))
        results.append(
            {
                "asset": asset,
                "train_r2": _r_squared(y[:split], train_prediction, training_mean),
                "holdout_r2": _r_squared(y[split:], holdout_prediction, training_mean),
                "train_months": split,
                "holdout_months": len(y) - split,
            }
        )
    return pd.DataFrame(results)


def estimate_scenario(
    panel: pd.DataFrame, shocks: Mapping[str, float]
) -> pd.DataFrame:
    """Estimate model-implied returns for a macro-shock vector using full-sample OLS."""
    missing_features = set(FEATURE_COLUMNS).difference(shocks)
    extra_features = set(shocks).difference(FEATURE_COLUMNS)
    if missing_features or extra_features:
        details = []
        if missing_features:
            details.append(f"missing: {', '.join(sorted(missing_features))}")
        if extra_features:
            details.append(f"unknown: {', '.join(sorted(extra_features))}")
        raise ValueError(f"Invalid scenario features ({'; '.join(details)}).")
    if len(panel) < len(FEATURE_COLUMNS) + 2:
        raise ValueError("Not enough monthly observations to estimate a scenario.")
    missing_columns = set(FEATURE_COLUMNS + list(ASSET_LABELS)).difference(panel.columns)
    if missing_columns:
        raise ValueError(
            f"Panel is missing required columns: {', '.join(sorted(missing_columns))}"
        )

    shock_vector = np.array([shocks[name] for name in FEATURE_COLUMNS], dtype=float)
    if not np.isfinite(shock_vector).all():
        raise ValueError("Scenario shocks must be finite numbers.")

    x = panel[FEATURE_COLUMNS].to_numpy(dtype=float)
    results = []
    for asset in ASSET_LABELS:
        y = panel[asset].to_numpy(dtype=float)
        coefficients = _fit_linear_model(x, y)
        baseline = float(coefficients[0])
        scenario_return = float(coefficients[0] + np.dot(coefficients[1:], shock_vector))
        results.append(
            {
                "asset": asset,
                "scenario_return_pct": scenario_return,
                "baseline_return_pct": baseline,
                "incremental_impact_pp": scenario_return - baseline,
            }
        )
    return pd.DataFrame(results)
