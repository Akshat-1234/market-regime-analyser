"""Optional dashboard views for auditing decisions and reviewing model evidence."""

from math import floor, log10
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from evaluation import compare_trend_filters
from regimes import STATES
from strategies import ADAPTIVE, STRATEGIES, current_rule, strategy_positions


def format_probability(chance):
    if chance > .999:
        return ">99.9%"
    if 0 < chance < .001:
        return "<0.1%"
    return f"{chance:.1%}"


def price_chart(history):
    """Show full price labels with a scale fitted to the visible window."""
    recent = history[["Close", "50-day average"]].tail(120).rename_axis("Date")
    prices = recent.reset_index().melt("Date", var_name="Series", value_name="Price").dropna()
    low, high = prices["Price"].min(), prices["Price"].max()
    padding = (high - low) * .08 if high > low else max(abs(low) * .005, 1e-12)
    span = high - low + 2 * padding
    decimals = max(0, -floor(log10(span / 5)))
    tick_format = f",.{decimals}f" if decimals <= 8 else ".3e"
    value_format = f",.{max(2, decimals)}~f" if decimals <= 8 else ".6e"
    series = ["Close", "50-day average"]

    return alt.Chart(prices).mark_line(strokeWidth=2).encode(
        x=alt.X("Date:T", title=None),
        y=alt.Y(
            "Price:Q", title="Adjusted price",
            scale=alt.Scale(domain=[low - padding, high + padding], nice=False, zero=False),
            axis=alt.Axis(format=tick_format, tickCount=6, labelPadding=8, labelLimit=160),
        ),
        color=alt.Color("Series:N", scale=alt.Scale(domain=series, range=["#2488d8", "#e49b38"]),
                        legend=alt.Legend(title=None, orient="bottom")),
        strokeDash=alt.StrokeDash("Series:N", scale=alt.Scale(domain=series, range=[[1, 0], [6, 3]]), legend=None),
        tooltip=[alt.Tooltip("Date:T", format="%d %b %Y"), "Series:N", alt.Tooltip("Price:Q", format=value_format)],
    ).properties(height=290, padding={"left": 10, "right": 10, "top": 6, "bottom": 8})


def inspect_decision(history, results, index):
    """Reconstruct a signal as of its close, then look up its realized backtest return."""
    day = history.index[index]
    execution = history.index[index + 1] if index + 1 < len(history) else None
    outcome = history.index[index + 2] if index + 2 < len(history) else None
    row = history.iloc[index]
    signals = strategy_positions(history.iloc[:index + 1]).iloc[-1].copy()
    rule = None
    if day in results.index:
        rule = results.at[day, "Rule"]
    elif index >= 2 and len(results) and day >= results.index[0]:
        mature = results.loc[:history.index[index - 2]]
        rule, _ = current_rule(mature, row["State"])
    signals[ADAPTIVE] = signals[rule] if rule is not None else float("nan")
    net = results.loc[day, [*STRATEGIES, ADAPTIVE]].astype(float) * 100 if day in results.index else None
    return row, execution, outcome, rule, signals, net


@st.fragment
def historical_inspector(history, results):
    index = st.select_slider(
        "Signal date", options=range(len(history)), value=len(history) - 1,
        format_func=lambda i: history.index[i].strftime("%d %b %Y"),
        help="Choose one of the dates with an HMM estimate.",
    )
    row, execution, outcome, rule, signals, net = inspect_decision(history, results, index)
    st.write(f"**{row['State']} · {row['Trend']}** · adjusted close {row['Close']:,.4g}")
    st.caption("At that close · " + " · ".join(f"{state}: {format_probability(row[state])}" for state in STATES))
    st.caption(
        f"Signal {row.name:%d %b %Y} → "
        f"{execution.strftime('%d %b %Y') if execution is not None else 'next session'} execution → "
        f"{outcome.strftime('%d %b %Y') if outcome is not None else 'pending'} outcome."
    )
    table = pd.DataFrame({"Next-close position": signals.map({0: "Cash", 1: "Hold asset"}).fillna("Unavailable")})
    if net is not None:
        table["Realized net return"] = net
    else:
        st.caption("No scored return for this date. The holding period must be complete and in the backtest.")
    st.dataframe(table, column_config={"Realized net return": st.column_config.NumberColumn(format="%+.3f%%")})
    if rule is not None:
        st.caption(f"Adaptive used {rule} based on outcomes available by the signal date.")


def model_health(history):
    fit = history.attrs.get("fit")
    if not fit:
        st.info("Fit diagnostics are unavailable for this result.")
        return
    latest_fit = history["Fit start"].iloc[-1]
    recent = history.loc[history["Fit start"].eq(latest_fit), "State"]
    start = pd.Timestamp(fit["training_start"])
    end = pd.Timestamp(fit["training_end"])
    st.write(f"**Latest refit** · {latest_fit:%d %b %Y}")
    st.caption(f"Training used {fit['training_sessions']} completed sessions, {start:%d %b %Y} to {end:%d %b %Y}.")
    change = fit["last_change"]
    rare = min(fit["training_counts"]) < fit["training_sessions"] * .05
    if change is None or not 0 <= change < fit["tolerance"]:
        st.warning("The fit did not meet the displayed stopping check. Treat the regime probabilities with caution.")
    elif rare:
        st.warning("A state was assigned fewer than 5% of training sessions. It may be poorly supported.")
    else:
        st.caption(f"The fit reached its likelihood tolerance in {fit['iterations']} iterations.")
    st.dataframe(pd.DataFrame({
        "Training assignments": fit["training_counts"],
        "Assignments since refit": recent.value_counts().reindex(STATES, fill_value=0),
    }, index=STATES))
    st.subheader("Transition probability matrix")
    destinations = [f"To {state.lower()}" for state in STATES]
    matrix = pd.DataFrame(fit["transitions"], index=STATES, columns=destinations)
    table = matrix.rename_axis("From state").style.format(format_probability)
    for state, destination in zip(STATES, destinations, strict=True):
        table.set_properties(
            subset=pd.IndexSlice[[state], [destination]],
            **{"font-weight": "bold", "background-color": "#155e95", "color": "#ffffff"},
        )
    st.table(table)
    st.caption("Read across each row from today’s state to the next session’s state. "
               "Highlighted cells show the probability of staying in the same state. "
               "Each row totals 100% before rounding.")


@st.fragment
def costs_and_exposure(history, results):
    if results.empty:
        st.info("The comparison needs completed backtest returns.")
        return
    bps = st.radio("Cost per entry or exit", [10, 25], horizontal=True, format_func=lambda value: f"{value} bps")
    table = compare_trend_filters(history, results.index, cost=bps / 10_000).drop(columns="Cost")
    percentages = ["Annualized return", "Max drawdown", "Share invested"]
    table[percentages] *= 100
    st.dataframe(table, column_config={name: st.column_config.NumberColumn(format="%.2f%%") for name in percentages})
    st.caption("All three versions use the same 50-day trend rule and dates. The filters only allow positions in their lower-volatility state.")
    st.caption("Share invested is the percentage of holding periods in the asset. Lower exposure can affect both returns and drawdown.")


@st.fragment
def saved_research():
    ticker = st.radio("Saved benchmark market", ["Nifty 50", "SPY"], horizontal=True)
    prefix = {"Nifty 50": "nifty", "SPY": "spy"}[ticker]
    folder = Path(__file__).parent / "docs" / "benchmarks"
    st.caption("Saved retrospective results · December 2011 to December 2026. These reports are independent of the ticker above.")
    for suffix, title, description in (
        ("states", "How many states?", "Held-out log score measures fit on unseen sessions. Seed agreement measures how often fits agreed on the daily label."),
        ("features", "Do more features or PCA help?", "The next-20-session volatility columns show the realized risk after each label. PCA variance retained measures how much input variation the three components kept."),
    ):
        file = folder / f"{prefix}-{suffix}.csv"
        st.markdown(f"**{title}**")
        st.caption(description)
        table = pd.read_csv(file)
        percent = [column for column in table if "daily vol" in column or column in {
            "Seed agreement", "Mean PCA variance retained"
        }]
        table[percent] *= 100
        st.dataframe(table, hide_index=True, column_config={
            column: st.column_config.NumberColumn(format="%.2f%%") for column in percent
        })
        st.download_button(f"Download {suffix} CSV", file.read_bytes(), file_name=file.name, mime="text/csv",
                           on_click="ignore")
