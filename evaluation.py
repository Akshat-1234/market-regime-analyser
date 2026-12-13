"""Reproduce the walk-forward comparison and export results from the command line."""

import argparse
from importlib.metadata import version
from itertools import combinations
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd

from market_data import load_closes
from regimes import DEFAULT_SEEDS, REFIT_SESSIONS, STATES, classify_history
from strategies import ADAPTIVE, STRATEGIES, net_returns, next_close_returns, performance, score_strategies, strategy_positions


def compare_trend_filters(history, decision_dates, cost):
    """Apply both volatility filters to the same fixed trend signal."""
    trend = strategy_positions(history).loc[decision_dates, "Trend following"]
    states = history.loc[decision_dates]
    positions = pd.DataFrame({
        "Trend only": trend,
        "Trend + volatility threshold": trend * states["Volatility baseline"].eq(STATES[0]),
        "Trend + HMM filter": trend * states["State"].eq(STATES[0]),
    })
    close = history["Close"]
    holding_returns = next_close_returns(close).loc[decision_dates]
    returns, trades = net_returns(positions, holding_returns, cost)
    return performance(returns, trades).assign(
        **{"Share invested": positions.mean(), "Sessions": len(positions), "Cost": cost}
    )


def evaluate(close, start, end, seeds):
    trend = {}
    next_vol = np.log(close).diff().rolling(20).std().shift(-20)
    for count in (2, 3, 4, 5):
        labels = STATES if count == 2 else tuple(f"Risk {rank}" for rank in range(1, count + 1))
        history, _ = classify_history(close, labels, seeds, track_seeds=True)
        dates = history.index.tz_localize(None)
        sample = history.loc[(dates >= start) & (dates <= end)]
        if sample.empty:
            raise ValueError("No eligible HMM observations in the evaluation period.")
        folds = sample.groupby("Fit start")["State"]
        complete = [block for _, block in folds if len(block) == REFIT_SESSIONS]
        agreement = [
            sample[f"State seed {a}"].eq(sample[f"State seed {b}"]).mean()
            for a, b in combinations(seeds, 2)
        ]
        trend[count] = {
            "Mean held-out log score": sample["Log score"].mean(),
            "Full windows": len(complete),
            "Full windows with unused state": sum(block.nunique() < count for block in complete),
            "Seed agreement": np.mean(agreement) if agreement else np.nan,
        }
        if count == 2:
            two_state, risk_sample = history, sample

    compared = [*STRATEGIES, ADAPTIVE]
    summaries = []
    filters = []
    for cost in (0.001, 0.0025):
        hmm = score_strategies(two_state, start, cost=cost, latest_complete=True)
        simple = score_strategies(
            two_state.assign(State=two_state["Volatility baseline"]), start, cost=cost, latest_complete=True
        )
        dates = hmm.index.tz_localize(None)
        dates_to_score = hmm.index[dates <= end]
        if dates_to_score.empty:
            raise ValueError("No completed trades in the evaluation period.")
        returns = hmm.loc[dates_to_score, compared].rename(columns={ADAPTIVE: "Adaptive HMM"})
        returns["Adaptive volatility baseline"] = simple.loc[dates_to_score, ADAPTIVE]
        trades = hmm.loc[dates_to_score, [f"Trades {rule}" for rule in compared]].copy()
        trades.columns = returns.columns[:-1]
        trades[returns.columns[-1]] = simple.loc[dates_to_score, f"Trades {ADAPTIVE}"]
        summaries.append(performance(returns, trades).assign(Cost=cost))
        filters.append(compare_trend_filters(two_state, dates_to_score, cost))
        if cost == 0.001:
            equity = (1 + returns).cumprod()

    next_state = pd.get_dummies(risk_sample["State"].shift(-1)).reindex(columns=STATES, fill_value=False)
    current = pd.get_dummies(risk_sample["State"]).reindex(columns=STATES, fill_value=False)
    forecast = risk_sample[[f"Next {state}" for state in STATES]].set_axis(STATES, axis=1)
    within_fit = risk_sample["Fit start"].eq(risk_sample["Fit start"].shift(-1))
    benchmarks = pd.Series({
        "HMM next-label Brier": ((forecast.astype(float) - next_state.astype(float)) ** 2).sum(axis=1)[within_fit].mean(),
        "Persistent-label Brier": ((current.astype(float) - next_state.astype(float)) ** 2).sum(axis=1)[within_fit].mean(),
        "Forecast observations": int(within_fit.sum()),
    })
    future = next_vol.reindex(risk_sample.index).loc[
        risk_sample.index.to_series().shift(-20).notna()
    ]
    risk = pd.concat([
        future.groupby(risk_sample["State"]).agg(["mean", "count"]).assign(Method="HMM"),
        future.groupby(risk_sample["Volatility baseline"]).agg(["mean", "count"]).assign(Method="Volatility threshold"),
    ]).rename_axis("State")
    models = pd.DataFrame.from_dict(trend, orient="index").rename_axis("States")
    return models, pd.concat(summaries), equity, benchmarks, risk, pd.concat(filters)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ticker")
    parser.add_argument("--start", required=True, type=pd.Timestamp)
    parser.add_argument("--end", required=True, type=pd.Timestamp, help="Last allowed price date, inclusive")
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--input", type=Path, help="Optional saved prices.csv")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.end < args.start:
        parser.error("--end must be on or after --start")
    if args.input:
        close = pd.read_csv(args.input, parse_dates=["Date"], float_precision="round_trip").set_index("Date")["Close"]
    else:
        warmup = args.start - pd.DateOffset(years=2)
        close = load_closes(args.ticker, warmup.date().isoformat(),
                            end=(args.end + pd.Timedelta(days=1)).date().isoformat())
    close.index = close.index.tz_localize(None)
    close = close.loc[close.index <= args.end].dropna().sort_index()
    close = close[~close.index.duplicated(keep="last")]
    models, strategies, equity, forecast, risk, filters = evaluate(close, args.start, args.end, tuple(args.seeds))
    args.output.mkdir(parents=True, exist_ok=True)
    close.to_csv(args.output / "prices.csv", index_label="Date")
    for name, data in (("models", models), ("strategies", strategies), ("equity", equity),
                       ("forecast", forecast), ("risk", risk), ("trend_filters", filters)):
        data.to_csv(args.output / f"{name}.csv")
    config = {"ticker": args.ticker, "start": str(args.start.date()), "end": str(args.end.date()),
              "seeds": args.seeds, "prices": len(close),
              "versions": {package: version(package) for package in ("numpy", "pandas", "hmmlearn", "yfinance")}}
    (args.output / "run.json").write_text(json.dumps(config, indent=2) + "\n")
    chart = alt.Chart(equity.rename_axis("Signal date").reset_index()).transform_fold(
        equity.columns.tolist(), as_=["Strategy", "Equity"]
    ).mark_line().encode(
        x="Signal date:T", y=alt.Y("Equity:Q", title="Growth of 1"), color="Strategy:N"
    ).properties(width=800, height=400).interactive(bind_y=False)
    with alt.data_transformers.enable("default", max_rows=None):
        chart.save(args.output / "equity.html")
    print(models.round(4).to_string())
    print(strategies.round(4).to_string())
    print(f"Report saved in {args.output}")


if __name__ == "__main__":
    main()
