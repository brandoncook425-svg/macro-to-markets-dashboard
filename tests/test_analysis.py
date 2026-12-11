import numpy as np
import pandas as pd
import pytest

from macro_markets.analysis import (
    ASSET_LABELS,
    FEATURE_COLUMNS,
    build_macro_features,
    build_monthly_panel,
    estimate_scenario,
    evaluate_holdout,
)
from macro_markets.data import _fred_series, _yahoo_adjusted_close, load_demo_data


def test_demo_data_builds_a_usable_monthly_panel():
    macro, markets = load_demo_data()
    panel = build_monthly_panel(macro, markets)
    lagged_features = build_macro_features(macro).shift(2)

    assert len(panel) > 250
    assert panel.index.is_monotonic_increasing
    assert set(FEATURE_COLUMNS + list(ASSET_LABELS)).issubset(panel.columns)
    assert np.isfinite(panel.to_numpy()).all()
    np.testing.assert_allclose(
        panel[FEATURE_COLUMNS].iloc[0],
        lagged_features.loc[panel.index[0], FEATURE_COLUMNS],
    )


def test_holdout_uses_latest_observations_and_reports_all_assets():
    macro, markets = load_demo_data()
    panel = build_monthly_panel(macro, markets)
    scores = evaluate_holdout(panel, test_fraction=0.25)

    assert set(scores["asset"]) == set(ASSET_LABELS)
    expected_holdout = len(panel) - int(len(panel) * (1 - 0.25))
    assert (scores["holdout_months"] == expected_holdout).all()
    assert (scores["train_months"] + scores["holdout_months"] == len(panel)).all()


def test_scenario_with_zero_shocks_matches_model_baseline():
    macro, markets = load_demo_data()
    panel = build_monthly_panel(macro, markets)
    result = estimate_scenario(panel, dict.fromkeys(FEATURE_COLUMNS, 0.0))

    np.testing.assert_allclose(
        result["scenario_return_pct"], result["baseline_return_pct"]
    )
    np.testing.assert_allclose(result["incremental_impact_pp"], 0.0, atol=1e-12)


def test_scenario_rejects_missing_or_non_finite_shocks():
    macro, markets = load_demo_data()
    panel = build_monthly_panel(macro, markets)
    incomplete = {name: 0.0 for name in FEATURE_COLUMNS[:-1]}

    with pytest.raises(ValueError, match="missing"):
        estimate_scenario(panel, incomplete)

    invalid = dict.fromkeys(FEATURE_COLUMNS, 0.0)
    invalid[FEATURE_COLUMNS[0]] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        estimate_scenario(panel, invalid)


def test_build_panel_rejects_missing_market_asset():
    macro, markets = load_demo_data()

    with pytest.raises(ValueError, match="missing required assets"):
        build_monthly_panel(macro, markets.drop(columns="UUP"))


def test_fred_csv_parser_drops_missing_observations(monkeypatch):
    class Response:
        text = "observation_date,CPIAUCSL\n2020-01-01,258.7\n2020-02-01,.\n"

        @staticmethod
        def raise_for_status():
            return None

    monkeypatch.setattr("macro_markets.data.requests.get", lambda *args, **kwargs: Response())

    series = _fred_series("CPIAUCSL")

    assert len(series) == 1
    assert series.iloc[0] == pytest.approx(258.7)


def test_yahoo_parser_returns_adjusted_close_series(monkeypatch):
    class Response:
        @staticmethod
        def raise_for_status():
            return None

        @staticmethod
        def json():
            return {
                "chart": {
                    "result": [
                        {
                            "timestamp": [int(pd.Timestamp("2020-01-02", tz="UTC").timestamp())],
                            "indicators": {
                                "adjclose": [{"adjclose": [100.25]}],
                            },
                        }
                    ]
                }
            }

    monkeypatch.setattr("macro_markets.data.requests.get", lambda *args, **kwargs: Response())

    series = _yahoo_adjusted_close("SPY")

    assert series.name == "SPY"
    assert series.iloc[0] == pytest.approx(100.25)


def test_yahoo_parser_surfaces_provider_errors(monkeypatch):
    class Response:
        @staticmethod
        def raise_for_status():
            return None

        @staticmethod
        def json():
            return {"chart": {"error": {"description": "rate limited"}}}

    monkeypatch.setattr("macro_markets.data.requests.get", lambda *args, **kwargs: Response())

    with pytest.raises(ValueError, match="rate limited"):
        _yahoo_adjusted_close("SPY")


def test_yahoo_parser_rejects_malformed_response(monkeypatch):
    class Response:
        @staticmethod
        def raise_for_status():
            return None

        @staticmethod
        def json():
            return {"unexpected": []}

    monkeypatch.setattr("macro_markets.data.requests.get", lambda *args, **kwargs: Response())

    with pytest.raises(ValueError, match="invalid response"):
        _yahoo_adjusted_close("SPY")
