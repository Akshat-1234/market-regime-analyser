# Market Regime Live

A Streamlit dashboard for checking a ticker's current regime and comparing long/cash rules. It answers two separate questions: does a Gaussian hidden Markov model (HMM) improve the volatility signal, and does using that signal to select a strategy improve simulated performance after costs?

![Market Regime Live dashboard](docs/dashboard.png)

## Run the app

Use Python 3.11 or later.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. Choose a preset, enter an exact Yahoo Finance ticker, or use **Find a company or market** to search Yahoo Finance by name. Search results show the exchange and appear in the ticker dropdown. The dashboard shows the date and exchange time zone of the latest completed bar. For a same-day bar, Yahoo's session metadata must confirm that the regular session has ended. Bars and metadata can be delayed.

## Explore the dashboard

Use the top navigation to switch between Overview, History, Strategies, Model health, and Research. The live pages share the selected ticker and its latest analysis for the session.

- **Inspect a historical decision** to see what the model knew at the signal close, the next-close position, and the realized net return once the holding period ended.
- **Model health and state transitions** shows the latest training window, stopping check, state usage and fitted transition probabilities. Suspect fits are flagged. If a regime cannot be produced, the price chart and fixed rule positions remain available.
- **Compare costs and time invested** reruns the trend-rule comparison at 10 or 25 basis points per entry or exit.
- **Research benchmarks** shows downloadable, saved Nifty 50 and SPY state-count and feature/PCA reports. The reports cover December 2011 through December 2026 and are separate from the currently selected ticker.

## Pipeline

```mermaid
flowchart LR
    A[Yahoo Finance] --> B[Completed daily closes]
    B --> C[Returns and trailing volatility]
    C --> D[Walk-forward HMM and volatility baseline]
    B --> E[63-session trend]
    D --> F[Strategy backtest]
    D --> G[Streamlit dashboard]
    E --> G
    F --> G
    D --> H[Evaluation CLI]
    F --> H
```

- **Risk** uses a two-state diagonal Gaussian HMM on daily log returns and trailing 20-session volatility. Train on 252–756 prior observations, refit every 252 sessions, and choose among three seeds by training likelihood. Filter forward one session at a time. State names are relative to each fit's volatility means. The first state needs 273 daily prices.
- **Trend** is the sign of the 63-session simple return outside a ±2% sideways band. It appears alongside HMM risk in the snapshot. The comparison table and Adaptive use HMM risk alone.
- **Strategy** simulates buy-and-hold, a 50-day trend rule, a five-session pullback rule, and Adaptive. Signals at close t execute at close t+1 and earn the close t+1 to t+2 return. Adaptive learns from completed outcomes in the current risk state and uses buy-and-hold until it has 30 such outcomes. Costs apply to actual position changes. Cash earns zero.
- **Confidence** is the state probability under the fitted model. The dashboard shows both probabilities and assignments in the current refit window. The estimate describes the model's next label.

## Reproduce the evaluation

```bash
python evaluation.py SPY --start 2011-12-12 --end 2026-12-11 --output reports/spy
python -m unittest -v
```

The CLI writes a price snapshot, seed and dependency metadata, 2–5 state comparison, forecast benchmark, realized-volatility profiles, strategy metrics, and equity CSV and HTML. Use `--input reports/spy/prices.csv` to rerun offline and `--seeds 42 7 19` to set initializations explicitly. The HTML chart uses Vega scripts loaded from a CDN. Tests mock Yahoo data and run in GitHub Actions.

## Compare the original features and PCA

```bash
python feature_study.py SPY --start 2011-12-12 --end 2026-12-11 --output reports/spy-features
```

This research command compares the live model's two inputs, the four inputs from the original notebook, the legacy 16-feature OHLC set, and that same 16-feature set compressed to three principal components. Every variant uses two hidden states and the same feature-valid dates, training windows and seeds. The scaler and PCA are fitted independently inside the training window. PCA state labels are ordered by their reconstructed mean volatility.

The output includes model summaries, state counts per refit, fixed trend results at 10 basis points per position change, and the OHLC snapshot. To rerun it offline, pass `--input reports/spy-features/prices.csv`. Compare the variants using subsequent realized volatility, state usage, and trading results. Likelihoods in different feature spaces are excluded from the comparison. The shared warmup changes refit dates relative to the standalone evaluation.

In the retrospective Nifty 50 and SPY runs from December 2011 through December 2026, the 16-feature versions had fewer full refit windows with an unused state. PCA retained about 63% of training variance on Nifty and 67% on SPY. The PCA-filtered trend rule returned 0.74% annualized on Nifty and 2.13% on SPY, versus 6.47% and 4.70% for the unfiltered trend rule. PCA helped the filtered variant relative to the uncompressed feature set on SPY, while the Nifty result moved the other way. These are exploratory comparisons on already-inspected markets.

## Does the HMM improve a fixed strategy?

The same evaluation command writes `trend_filters.csv`. It compares the 50-day trend rule on its own, gated by the rolling-volatility threshold, and gated by the two-state HMM. Both filters allow an otherwise valid trend trade only in their lower-volatility state. All three use the same signal dates, next-close execution and two cost assumptions. Alongside net return and drawdown, the report shows the share of scored holding periods spent invested and the number of entries and exits. Exposure can differ across the filters, so the comparison measures the combined effect of exposure and its timing.

At 10 basis points per entry or exit, the unfiltered trend rule had the highest annualized return and smallest maximum drawdown of these three variants on every ticker.

| Ticker | Trend only | Trend + volatility threshold | Trend + HMM filter |
|---|---:|---:|---:|
| Nifty 50 | 6.47% | 2.98% | 3.05% |
| SPY | 4.70% | 1.35% | 2.81% |
| EFA | 3.24% | −0.18% | 1.42% |

At 25 basis points the unfiltered rule also led on both metrics. The filters reduced time invested. For example, on SPY the unfiltered rule held the asset 73.7% of the time, the threshold filter 49.2%, and the HMM filter 60.1%.

## Recorded results

Annualized net returns at 10 basis points per entry or exit, signals dated December 2011 through December 2026. Nifty and SPY informed earlier design work. EFA is an additional retrospective ticker check using the same settings.

| Ticker | Buy and hold | Adaptive HMM | Adaptive rolling-volatility baseline |
|---|---:|---:|---:|
| Nifty 50 | 11.90% | 10.41% | 9.15% |
| SPY | 14.32% | 14.07% | 13.89% |
| EFA | 7.96% | 7.19% | 5.90% |

The baseline splits trailing volatility at the median of the same prior training window. HMM Adaptive led that baseline on these runs, and buy-and-hold led the strategy comparison. Two-state fits agreed most often across seeds. In the within-refit next-label test, HMM Brier scores were 0.029, 0.026, and 0.023 versus 0.037, 0.034, and 0.026 for persistence, respectively. Those scores describe HMM labels. Realized risk is evaluated separately in `risk.csv`. Results are retrospective, and small differences lack statistical uncertainty estimates. Some alternate-state fits emitted convergence warnings.

## Share a demo

To deploy on [Streamlit Community Cloud](https://share.streamlit.io/), extract the ZIP and put the contents of the `market-regime-live` folder at the root of a GitHub repository. In Community Cloud, choose that repository and branch, set the main file path to `app.py`, and deploy. Use Python 3.12 in Advanced settings for the version used in CI. Dependencies install from `requirements.txt`; no Yahoo Finance API key is required. This is an AI-assisted project. A contributor can document the benchmark, validation, or engineering work they personally completed.
