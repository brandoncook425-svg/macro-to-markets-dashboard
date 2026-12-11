from __future__ import annotations

import requests
import pandas as pd
import plotly.express as px
import streamlit as st

from macro_markets.analysis import (
    ASSET_LABELS,
    FEATURE_COLUMNS,
    FEATURE_LABELS,
    build_monthly_panel,
    estimate_scenario,
    evaluate_holdout,
)
from macro_markets.data import load_demo_data, load_public_data


st.set_page_config(
    page_title="Macro to Markets",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_public_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    return load_public_data()


st.title("Macro → Markets")
st.caption(
    "Explore how macroeconomic surprise proxies relate to subsequent market returns — "
    "and test simple, historical scenarios."
)

with st.sidebar:
    st.header("Dashboard settings")
    data_mode = st.radio("Data source", ["Public data", "Offline demo"], key="data_source")
    start_date = st.date_input("Start date", value=pd.Timestamp("2007-01-01"))
    st.divider()
    st.caption(
        "Public data is downloaded from FRED and Yahoo Finance. The offline demo "
        "is simulated and is clearly labeled throughout."
    )

if data_mode == "Offline demo":
    macro_data, market_prices = load_demo_data()
    st.info("Offline demo data is simulated; it does not represent actual markets.")
else:
    try:
        with st.spinner("Loading public FRED and Yahoo Finance data…"):
            macro_data, market_prices = cached_public_data()
    except (requests.RequestException, ValueError, KeyError, pd.errors.ParserError) as exc:
        st.error(f"Could not load public data: {exc}")
        st.info("Check your connection or switch the data source to Offline demo.")
        st.stop()

panel = build_monthly_panel(macro_data, market_prices)
panel = panel.loc[panel.index >= pd.Timestamp(start_date).to_period("M").to_timestamp("M")]

if len(panel) < 30:
    st.warning(
        f"Only {len(panel)} usable monthly observations are available. "
        "Choose an earlier start date to see the analysis."
    )
    st.stop()

asset_columns = list(ASSET_LABELS)
display_panel = panel.rename(columns={**FEATURE_LABELS, **ASSET_LABELS})

dashboard_tab, relationships_tab, scenario_tab, validation_tab, notes_tab = st.tabs(
    ["Dashboard", "Relationships", "Scenario lab", "Holdout check", "Sources & caveats"]
)

with dashboard_tab:
    latest = panel.iloc[-1]
    metric_columns = st.columns(4)
    metric_columns[0].metric("Monthly observations", f"{len(panel):,}")
    metric_columns[1].metric(
        "Inflation signal (2 months before)", f"{latest[FEATURE_COLUMNS[0]]:+.2f} pp"
    )
    metric_columns[2].metric(
        "Rate signal (2 months before)", f"{latest[FEATURE_COLUMNS[1]]:+.2f} pp"
    )
    metric_columns[3].metric(
        "Growth signal (2 months before)", f"{latest[FEATURE_COLUMNS[2]]:+.2f} pp"
    )

    st.subheader("Market performance")
    st.caption(
        "Monthly adjusted-close returns, rebased to 100. Prices are split- and "
        "dividend-adjusted; fees and taxes are not modeled."
    )
    growth = (1 + panel[asset_columns] / 100).cumprod() * 100
    growth = growth.rename(columns=ASSET_LABELS).reset_index(names="Month")
    fig = px.line(
        growth,
        x="Month",
        y=list(ASSET_LABELS.values()),
        labels={"value": "Growth of $100 (price return)", "variable": "Market proxy"},
    )
    fig.update_layout(legend_title_text="", hovermode="x unified")
    st.plotly_chart(fig, width="stretch")

    with st.expander("View latest observations"):
        st.dataframe(
            display_panel.tail(12).sort_index(ascending=False).round(3),
            width="stretch",
        )

with relationships_tab:
    st.subheader("Lagged macro proxies and subsequent market returns")
    st.caption(
        "Macro observations are lagged two months to approximate release delays. "
        "Correlations are descriptive, not causal."
    )
    correlation_data = panel[FEATURE_COLUMNS + asset_columns].rename(
        columns={**FEATURE_LABELS, **ASSET_LABELS}
    )
    correlation = correlation_data.corr().round(2)
    heatmap = px.imshow(
        correlation,
        text_auto=True,
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
        labels={"color": "Correlation"},
    )
    heatmap.update_layout(coloraxis_colorbar_title="Correlation")
    st.plotly_chart(heatmap, width="stretch")
    st.markdown("**Full-sample correlation matrix**")
    st.dataframe(correlation, width="stretch")

with scenario_tab:
    st.subheader("Historical sensitivity sandbox")
    st.write(
        "Choose a one-month macro surprise scenario. The model translates the "
        "selected lagged signals through full-sample linear relationships "
        "to estimate following-month returns; this is an illustrative sensitivity, "
        "not a forecast."
    )
    with st.form("scenario_form"):
        left, middle, right = st.columns(3)
        shock_values = [
            left.slider("Inflation proxy shock (pp)", -3.0, 3.0, 0.0, 0.25),
            middle.slider("Rate proxy shock (pp)", -3.0, 3.0, 0.0, 0.25),
            right.slider("Growth proxy shock (pp)", -3.0, 3.0, 0.0, 0.25),
        ]
        submitted = st.form_submit_button("Apply scenario", type="primary")

    shocks = dict(zip(FEATURE_COLUMNS, shock_values))
    scenario = estimate_scenario(panel, shocks).rename(columns={"asset": "Market proxy"})
    scenario["Market proxy"] = scenario["Market proxy"].map(ASSET_LABELS)
    scenario = scenario.rename(
        columns={
            "scenario_return_pct": "Model-implied return (%)",
            "baseline_return_pct": "Zero-shock baseline (%)",
            "incremental_impact_pp": "Change vs. baseline (pp)",
        }
    )
    scenario_chart = px.bar(
        scenario,
        x="Market proxy",
        y="Change vs. baseline (pp)",
        color="Change vs. baseline (pp)",
        color_continuous_scale="RdBu_r",
        color_continuous_midpoint=0,
    )
    scenario_chart.update_layout(coloraxis_showscale=False)
    st.plotly_chart(scenario_chart, width="stretch")
    st.dataframe(scenario.round(2), hide_index=True, width="stretch")
    if submitted:
        st.caption("Scenario recalculated from the selected macro shocks.")

with validation_tab:
    st.subheader("Chronological holdout check")
    st.write(
        "The earliest 80% of observations train each simple linear model; the "
        "latest 20% are held out. Holdout R² compares predictions with a "
        "training-period-mean baseline and can be negative."
    )
    scores = evaluate_holdout(panel)
    scores["asset"] = scores["asset"].map(ASSET_LABELS)
    scores = scores.rename(
        columns={
            "asset": "Market proxy",
            "train_r2": "Train R²",
            "holdout_r2": "Holdout R²",
            "train_months": "Training months",
            "holdout_months": "Holdout months",
        }
    )
    st.dataframe(scores.round(3), hide_index=True, width="stretch")
    st.caption(
        "A small or negative holdout R² means these macro proxies did not explain "
        "out-of-sample variation well in this period. It says nothing about future performance."
    )

with notes_tab:
    st.subheader("Data sources")
    st.markdown(
        """
- **Inflation:** U.S. CPI for All Urban Consumers (CPIAUCSL), [FRED](https://fred.stlouisfed.org/series/CPIAUCSL).
- **Policy rate:** Effective federal funds rate (FEDFUNDS), [FRED](https://fred.stlouisfed.org/series/FEDFUNDS).
- **Growth:** Industrial production index (INDPRO), [FRED](https://fred.stlouisfed.org/series/INDPRO).
- **Markets:** Split- and dividend-adjusted daily closes for SPY (U.S. equities),
  TLT (long-term Treasury bonds), and UUP (U.S. dollar) from Yahoo Finance's
  public chart endpoint ([SPY](https://finance.yahoo.com/quote/SPY/history/),
  [TLT](https://finance.yahoo.com/quote/TLT/history/),
  [UUP](https://finance.yahoo.com/quote/UUP/history/)).

FRED series are monthly; daily ETF prices are reduced to each month's last available
adjusted close. Adjusted-close returns account for distributions and splits, but
exclude transaction costs and taxes. Yahoo Finance's chart endpoint is an
unofficial, no-key data interface and may be rate-limited or change.
"""
    )
    st.subheader("Method")
    st.markdown(
        """
Macro “surprises” are **proxies**, not surprises measured against professional
consensus forecasts: each factor is a monthly change in the indicator's year-over-year
rate (CPI and industrial production) or level (federal funds rate), minus its prior
12-month average change. Market returns are regressed on proxy values lagged by two
months to approximate publication delays. This is not a true real-time backtest:
historical FRED series can be revised, and the dashboard does not use point-in-time
data vintages. The scenario panel applies full-sample coefficients to user-selected
lagged shocks.

The holdout check uses a chronological split and a training-mean benchmark. It is
a compact historical diagnostic, not a complete investment strategy evaluation.
"""
    )
    st.warning(
        "Historical relationships and hypothetical scenarios are not forecasts, "
        "investment advice, or a recommendation to buy or sell any security. "
        "Markets are affected by many factors, and relationships can change."
    )
