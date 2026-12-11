# Macro → Markets Dashboard

A free, open-source Streamlit dashboard for exploring how inflation, interest-rate,
and growth surprise **proxies** have related to U.S. equities, Treasury bonds, and
the U.S. dollar. It includes a historical relationship view, an illustrative
scenario sandbox, and a chronological held-out evaluation.

> Historical relationships and hypothetical scenarios are not forecasts or
> investment advice. The dashboard is an educational research tool, not a trading
> strategy.

## Run locally

Python 3.10 or later is recommended. No API keys or paid data subscriptions are
needed.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Choose **Public data** for current downloadable data, or **Offline demo** to try
the dashboard without a network connection. Demo data is simulated, not historical
market data.

## Data and method

- **FRED:** CPIAUCSL (CPI), FEDFUNDS (effective federal funds rate), and INDPRO
  (industrial production) are downloaded from the public FRED graph CSV endpoint.
- **Yahoo Finance:** Split- and dividend-adjusted daily closes for SPY (equities),
  TLT (long Treasuries), and UUP (U.S. dollar) are downloaded from its public
  chart endpoint. This is an unofficial, no-key interface and may be rate-limited
  or change.
- Daily market prices are reduced to each month's last available adjusted close.
  Returns account for splits and distributions, but exclude transaction costs and
  taxes.
- “Surprises” are proxies—not consensus-forecast surprises. Each feature is the
  month-over-month change in CPI or industrial production year-over-year growth,
  or the change in the policy rate, minus its prior 12-month average change.
- Macro proxies are lagged two months before pairing with market returns to
  approximate publication delays. This is not a point-in-time backtest: historical
  macro series may be revised, and vintage data is not used. The scenario model is
  an ordinary least-squares fit to the full selected sample.
  The holdout view instead trains on the earliest 80% and evaluates on the latest
  20%, compared with a training-period-mean benchmark.

These are deliberately simple historical descriptions. They do not establish
causation, account for all market drivers, or imply future results. ETF proxies
are not complete representations of their asset classes.

## Run tests

```bash
pytest
```
