# Macro → Markets Dashboard

An educational Streamlit app for exploring how inflation, interest-rate, and
growth indicators have related to subsequent returns in U.S. equities, Treasury
bonds, and the U.S. dollar. It combines public data, historical analysis, simple
scenario sensitivities, and a chronological holdout check.

> **Important:** Historical relationships and hypothetical scenarios are not
> forecasts or investment advice. This dashboard is not a trading strategy or a
> recommendation to buy or sell any security.

## Run it locally

You need Python 3.10 or later, Git, and an internet connection for installation.
The app requires no API key or paid data subscription. The **Offline demo** mode
works without downloading market or macro data.

### macOS or Linux

Open Terminal and run these commands one at a time:

```bash
git clone https://github.com/brandoncook425-svg/macro-to-markets-dashboard.git
cd macro-to-markets-dashboard
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

### Windows PowerShell

```powershell
git clone https://github.com/brandoncook425-svg/macro-to-markets-dashboard.git
cd macro-to-markets-dashboard
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

When Streamlit starts, open the **Local URL** it prints—usually
<http://localhost:8501>—in your browser. The terminal must remain open while the
app is running. Stop it with **Ctrl+C** in that terminal.

Choose **Offline demo** in the sidebar to explore simulated data immediately.
Choose **Public data** to download the latest available public observations.

### Start it again later

In Terminal or PowerShell, go to the cloned project folder, activate the
environment, and start Streamlit:

```bash
cd macro-to-markets-dashboard
source .venv/bin/activate
streamlit run app.py
```

On Windows PowerShell, activate with
`.\.venv\Scripts\Activate.ps1` instead. If you have not created the environment
yet, follow the full setup above. Each new terminal needs its environment
activated again.

## What’s in the dashboard

- **Dashboard:** Monthly market-proxy performance, rebased to 100, and the latest
  macro signals used by the model.
- **Relationships:** Correlations between lagged macro-surprise proxies and
  subsequent market returns. Correlation is descriptive and does not establish
  causation.
- **Scenario lab:** Applies user-selected macro shocks to full-sample linear
  relationships to show illustrative model-implied returns and changes from a
  zero-shock baseline.
- **Holdout check:** Trains on the earliest 80% of observations and evaluates on
  the latest 20%, comparing predictions with a training-period-mean benchmark.
- **Sources & caveats:** Describes the data, proxy construction, and limitations.

The start-date control changes the analysis window. Public data is cached for up
to one hour during the app session.

## Data sources

- **FRED:** CPIAUCSL (Consumer Price Index), FEDFUNDS (effective federal funds
  rate), and INDPRO (industrial production). These are downloaded from FRED's
  public CSV endpoint.
- **Yahoo Finance:** Daily adjusted closes for SPY (U.S. equities), TLT
  (long-term Treasury bonds), and UUP (U.S. dollar), downloaded from its public
  chart endpoint.

The Yahoo Finance endpoint is unofficial and may change or rate-limit requests.
If public data fails to load, check your connection and try again later, or use
**Offline demo**. The demo is generated simulated data and is not actual market
history.

Daily market prices are reduced to each month's last available adjusted close.
Adjusted-close returns account for distributions and splits, but not transaction
costs or taxes. These ETFs are proxies, not complete representations of their
asset classes.

## How the analysis works

The dashboard derives monthly indicators from the FRED series:

- Inflation and growth signals use the monthly change in their year-over-year
  growth rates.
- The rate signal uses the monthly change in the federal funds rate.
- Each change is compared with its average over the preceding 12 months. These
  values are **surprise proxies**, not consensus forecast surprises.

Signals are lagged by two months before pairing them with subsequent monthly
market returns, approximately accounting for publication delays. Ordinary
least-squares linear regression powers the scenario view. The holdout view keeps
time order: it fits on the first 80% of observations and scores the last 20%.

This is not a point-in-time backtest. Historical macro data may be revised, and
the app does not use data vintages that show exactly what was known at each
historical date. The scenario model uses the full selected sample; its output is
an illustrative sensitivity, not a prediction. Simple linear relationships
cannot account for all the factors that move markets.

## Run the tests

From the project directory, with the virtual environment activated:

```bash
python -m pytest -q
```

## Troubleshooting

- **`cd: no such file or directory`:** The clone may not have completed, or the
  current directory is not where you expect. Run `pwd` and `ls`; if the folder
  is missing, retry `git clone` and wait for it to finish before running `cd`.
- **`requirements.txt` or `app.py` not found:** Make sure you are inside the
  `macro-to-markets-dashboard` folder. `ls` should show both files.
- **`xcode-select` asks to install developer tools on macOS:** Git may need the
  Apple Command Line Tools. Accept the installation prompt, wait for it to
  finish, then retry `git clone`.
- **PowerShell blocks environment activation:** Use the Python executable from
  the environment directly instead:
  `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`, then
  `.\.venv\Scripts\python.exe -m streamlit run app.py`.
- **A Conda warning appears:** It may be unrelated to this app. The commands
  above use a project-local `.venv`; if you already use Conda, you can run
  `conda deactivate` before creating and activating the virtual environment.
- **Public data does not load:** Try **Offline demo** first. Public endpoints
  can be temporarily unavailable or rate-limited; no credentials are required.
