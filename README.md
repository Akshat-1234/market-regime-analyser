# Market Regime Analyser

A Streamlit dashboard for identifying volatility regimes, inspecting historical trading signals, and comparing strategies after transaction costs. Search Yahoo Finance by company name or ticker symbol to explore an index, stock, ETF, currency pair, or cryptocurrency.

The research asks whether a hidden Markov model (HMM) adds value beyond a simple rolling-volatility rule. In the recorded backtests, HMM-based Adaptive earned more than its rolling-volatility counterpart on all three markets tested. Buy-and-hold earned the most on all three, and an HMM filter reduced the return of a fixed trend-following rule.

![Market Regime Live dashboard](docs/dashboard.png)

## Run locally

Use Python 3.11 or later. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.

## Explore the dashboard

<a href="https://streamlit.app">
  <img src="https://shields.io" alt="Streamlit App">
</a>

| Page | What you can do |
|---|---|
| **Overview** | Check the latest completed session, volatility regime, trend, and strategy signals. |
| **History** | Explore up to 15 years of regime assignments and inspect a specific signal, its execution date, and its eventual return. |
| **Strategies** | Compare equity curves, annualized returns, drawdowns, trade counts, and time invested. Test the trend filters at 10 or 25 basis points per entry or exit. |
| **Model health** | Inspect the training dates, fit warnings, state occupancy, and transition probability matrix. |
| **Research** | Review and download the saved Nifty 50 and SPY state-count and feature/PCA comparisons. |

## Model and backtest

```mermaid
flowchart LR
    A[Yahoo Finance] --> B[Completed daily closes]
    B --> C[Log returns and rolling volatility]
    C --> D[Walk-forward HMM and volatility baseline]
    B --> E[63-session trend]
    D --> F[Strategy backtest]
    D --> G[Streamlit dashboard]
    E --> G
    F --> G
    D --> H[Evaluation CLI]
    F --> H
```

- **Regime model.** A two-state diagonal Gaussian HMM uses daily log returns and trailing 20-session volatility. Every 252 sessions, it refits on up to 756 prior feature observations, standardizes using the training window, and chooses among three seeds by training likelihood. The filter uses data available by each evaluation close. State names are relative to the fitted volatility means. The first estimate requires 273 daily prices.
- **Trend.** The trailing 63-session simple return gives the dashboard its uptrend, sideways, or downtrend label, using a ±2% sideways band. Adaptive groups observations by HMM risk state.
- **Execution.** The backtest compares buy-and-hold, 50-day trend following, a five-session pullback, and Adaptive. A signal at close `t` targets a position at close `t+1` and earns the return through close `t+2`. Adaptive learns from completed outcomes in the current risk state and starts with buy-and-hold until it has 30 such outcomes. Cash earns zero, and fees apply when positions change.
- **Data freshness.** The dashboard displays the price date and exchange time zone. A same-day bar is included only when Yahoo's session metadata confirms the regular session has ended. Price and session metadata can be delayed.

## Reproduce the evaluation

```bash
python evaluation.py SPY --start 2011-12-12 --end 2026-12-11 --output reports/spy
python feature_study.py SPY --start 2011-12-12 --end 2026-12-11 --output reports/spy-features
python -m unittest -v
```

The evaluation exports a price snapshot, run metadata, the 2–5 state comparison, forecast and risk metrics, strategy benchmarks, and equity curves in CSV and HTML. The feature study compares the live inputs, the original four-feature set, a 16-feature OHLC set, and the same 16 features compressed to three principal components. It fits scaling and PCA on the training slice of each window. The comparison uses common evaluation dates and realized outcomes. Raw likelihoods across unlike feature spaces are excluded.

Use `--input reports/spy/prices.csv` to replay the main evaluation offline, or point the feature study at its own OHLC snapshot. The HTML chart loads Vega from a CDN. The test suite mocks Yahoo Finance and covers look-ahead leakage, trade timing, cost calculation, and dashboard behavior. GitHub Actions is configured to run the suite.

## Recorded results

Annualized net returns after 10 basis points per entry or exit, with signals dated December 2011 through December 2026.

| Market | Buy-and-hold | Adaptive HMM | Adaptive rolling volatility |
|---|---:|---:|---:|
| Nifty 50 | 11.90% | 10.41% | 9.15% |
| SPY | 14.32% | 14.07% | 13.89% |
| EFA | 7.96% | 7.19% | 5.90% |

- **Fixed trend rule.** The unfiltered 50-day trend strategy had higher annualized returns and lower maximum drawdowns than both filtered versions on all three markets at both cost levels. The report includes time invested because the filters change both exposure and its timing.
- **Feature study.** The 16-feature versions had fewer full refit windows with unused states on Nifty 50 and SPY. PCA improved the filtered strategy relative to the uncompressed version on SPY, from 1.07% to 2.13% annualized, and lowered it on Nifty 50, from 0.86% to 0.74%.
- **Forecast.** Within refit windows, HMM next-label Brier scores were 0.029, 0.026, and 0.023 for Nifty 50, SPY, and EFA, versus 0.037, 0.034, and 0.026 for persistence. This measures prediction of the model’s next label. The realized-volatility comparison is available in `risk.csv`.

These are retrospective results. Nifty 50 and SPY informed the design, and EFA was an additional historical check. Small differences lack statistical uncertainty estimates, and some alternate-state fits emitted convergence warnings.

