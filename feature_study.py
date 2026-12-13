"""Compare the current, original and PCA feature sets with identical walk-forward dates."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation import compare_trend_filters
from market_data import load_bars
from regimes import REFIT_SESSIONS, STATES, classify_history
from strategies import TRADE_COST, score_strategies


def build_feature_sets(bars):
    close, open_, high, low = (bars[column] for column in ("Close", "Open", "High", "Low"))
    daily = close.pct_change(fill_method=None)
    log_returns = np.log(close).diff()
    sign = np.sign(daily)
    previous_sign = sign.shift()
    valid_pair = sign.notna() & previous_sign.notna() & sign.ne(0) & previous_sign.ne(0)
    persistence = (sign.eq(previous_sign) & valid_pair).rolling(20).sum() / valid_pair.rolling(20).sum()
    ma20, ma50 = close.rolling(20).mean(), close.rolling(50).mean()
    vol20 = daily.rolling(20).std()
    baseline = pd.DataFrame({"Return": log_returns, "Volatility": log_returns.rolling(20).std()})
    original = pd.DataFrame({
        "Return": daily, "Volatility": vol20, "Sign persistence": persistence, "MA gap": (ma20 - ma50) / ma50,
    })
    broad = pd.DataFrame({
        "Return": daily, "Volatility": vol20 * np.sqrt(252),
        "Sign persistence": sign.rolling(5).mean(), "Distance from MA20": close / ma20 - 1,
        "5-day return": close.pct_change(5), "20-day return": close.pct_change(20),
        "60-day return": close.pct_change(60), "5-day vol": daily.rolling(5).std() * np.sqrt(252),
        "60-day vol": daily.rolling(60).std() * np.sqrt(252),
        "Volatility change": (vol20 - vol20.shift(5)) * np.sqrt(252),
        "Distance from MA50": close / ma50 - 1,
        "Distance from MA200": close / close.rolling(200).mean() - 1,
        "High-low range": (high - low) / close, "Intraday return": close / open_ - 1,
        "Overnight gap": open_ / close.shift() - 1, "Return skewness": daily.rolling(20).skew(),
    })
    return baseline, original, broad


def study(bars, start):
    if (not bars.index.is_monotonic_increasing or not bars.index.is_unique
            or not np.isfinite(bars.to_numpy()).all() or bars.le(0).any().any()):
        raise ValueError("OHLC rows must have unique, ordered dates and finite, positive prices.")
    close = bars["Close"]
    baseline, original, broad = build_feature_sets(bars)
    complete = pd.concat([baseline, original, broad], axis=1).replace([np.inf, -np.inf], np.nan).notna().all(axis=1)
    dates = complete[complete].index
    if len(dates) <= REFIT_SESSIONS:
        raise ValueError("Insufficient complete OHLC history for a shared feature study.")
    if not complete.loc[dates[0]:].all():
        raise ValueError("OHLC input has internal feature gaps after warmup.")
    forward_vol = np.log(close).diff().rolling(20).std().shift(-20)
    summaries, filters, folds = {}, [], []
    for name, features, components in (
        ("Current 2 features", baseline, None), ("Original 4 features", original, None),
        ("Broad 16 features", broad, None), ("Broad 16 + PCA (3 PCs)", broad, 3),
    ):
        history, _ = classify_history(close, features=features.loc[dates], pca_components=components)
        sample = history.loc[history.index >= start]
        if sample.empty:
            raise ValueError("No evaluation rows after the requested start date.")
        by_fold = pd.crosstab(sample["Fit start"], sample["State"]).reindex(columns=STATES, fill_value=0)
        folds.append(by_fold.assign(Model=name))
        observed = forward_vol.reindex(sample.index).groupby(sample["State"]).mean()
        summaries[name] = {
            "Sessions": len(sample),
            "Unused state in complete windows": int(((by_fold.sum(axis=1) == REFIT_SESSIONS) & by_fold.min(axis=1).eq(0)).sum()),
            "Complete windows": int(by_fold.sum(axis=1).eq(REFIT_SESSIONS).sum()),
            "Lower state next-20-day daily vol": observed.get(STATES[0], np.nan),
            "Higher state next-20-day daily vol": observed.get(STATES[1], np.nan),
            "Mean PCA variance retained": sample.get("PCA explained variance", pd.Series(dtype=float)).mean(),
        }
        scored_dates = score_strategies(history, start, latest_complete=True).index
        if scored_dates.empty:
            raise ValueError("No completed trades after the requested start date.")
        filters.append(compare_trend_filters(history, scored_dates, TRADE_COST)
                       .loc[["Trend only", "Trend + HMM filter"]].assign(Model=name))
    return pd.DataFrame.from_dict(summaries, orient="index").rename_axis("Model"), pd.concat(filters), pd.concat(folds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ticker")
    parser.add_argument("--start", required=True, type=pd.Timestamp)
    parser.add_argument("--end", required=True, type=pd.Timestamp)
    parser.add_argument("--input", type=Path, help="Replay a saved OHLC CSV")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.start > args.end:
        parser.error("--start must be on or before --end")
    if args.input:
        bars = pd.read_csv(args.input, parse_dates=["Date"], float_precision="round_trip").set_index("Date")
    else:
        bars = load_bars(args.ticker, (args.start - pd.DateOffset(years=3)).date().isoformat(),
                         end=(args.end + pd.Timedelta(days=1)).date().isoformat())
    bars.index = bars.index.tz_localize(None)
    required = ["Open", "High", "Low", "Close"]
    if not set(required).issubset(bars.columns):
        parser.error("The feature study requires Open, High, Low and Close columns.")
    bars = bars.loc[bars.index <= args.end, required].sort_index()
    models, strategies, folds = study(bars, args.start)
    args.output.mkdir(parents=True, exist_ok=True)
    bars.to_csv(args.output / "prices.csv", index_label="Date")
    for name, report in (("models", models), ("strategies", strategies), ("folds", folds)):
        report.to_csv(args.output / f"{name}.csv")
    print(models.round(5).to_string())
    print(strategies.round(5).to_string())


if __name__ == "__main__":
    main()
