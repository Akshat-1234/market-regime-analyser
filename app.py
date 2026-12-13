import altair as alt
import pandas as pd
import streamlit as st
from dashboard_panels import (
    costs_and_exposure, format_probability, historical_inspector, model_health, price_chart, saved_research,
)
from market_data import load_closes, search_tickers

from regimes import STATES, classify_history
from strategies import (
    ADAPTIVE, MIN_STATE_SESSIONS, STRATEGIES, average_worst_sessions, current_rule, performance,
    score_strategies, strategy_positions,
)


COMPARED_STRATEGIES = [*STRATEGIES, ADAPTIVE]
TICKERS = {
    "^NSEI": "Nifty 50",
    "^NSEBANK": "Nifty Bank",
    "^BSESN": "Sensex",
    "SPY": "S&P 500 ETF",
    "QQQ": "Nasdaq-100 ETF",
    "EFA": "Developed markets ETF",
    "BTC-USD": "Bitcoin",
    "ETH-USD": "Ethereum",
    "EURUSD=X": "Euro / US dollar",
}
RULE_DESCRIPTIONS = {
    "Buy and hold": "Holds the ticker on every session.",
    "Trend following": "Holds the ticker when its close is above its 50-day average.",
    "Pullback": "Holds the ticker when its close is below its close five sessions earlier.",
    ADAPTIVE: "Uses the fixed rule with the highest completed average net return in the current regime. "
    f"It starts with buy and hold until the regime has {MIN_STATE_SESSIONS} completed observations.",
}


@st.fragment
def strategy_picker(history, results, regime):
    st.subheader(f"Compare strategies for {regime.lower()}")
    rule, completed = current_rule(results, regime)
    matching = results.loc[results["State"].eq(regime), COMPARED_STRATEGIES]
    average_return = matching.mean() * 100
    downside = average_worst_sessions(matching) * 100
    signals = strategy_positions(history).iloc[-1].copy()
    signals[ADAPTIVE] = signals[rule]
    signals = signals.map({0: "Cash", 1: "Hold asset"}).fillna("Needs more price history")

    st.dataframe(
        pd.DataFrame({
            "Rule signal": signals,
            "Avg. net return": average_return,
            "Avg. of worst 5%": downside,
        }).rename_axis("Strategy").reset_index(),
        hide_index=True,
        column_config={
            "Avg. net return": st.column_config.NumberColumn(format="%+.3f%%"),
            "Avg. of worst 5%": st.column_config.NumberColumn(format="%+.3f%%"),
        },
    )
    if completed:
        st.caption(f"All rows use the same {completed:,} completed sessions in this regime, after modeled costs.")
        if completed >= 20:
            st.caption("Avg. of worst 5% measures how each strategy fared on its lowest-return sessions.")
        else:
            st.caption("The downside average requires at least 20 completed sessions.")
    else:
        st.caption("There are no completed backtest sessions in this regime yet.")

    selected = st.radio("Inspect a strategy", COMPARED_STRATEGIES, index=None, horizontal=True)
    if selected is not None:
        st.write(f"**{selected} · {signals[selected]}**")
        if completed:
            stats = f"Average net return {average_return[selected]:+.3f}% per session."
            if completed >= 20:
                stats += f" Average of its worst 5% {downside[selected]:+.3f}%."
            st.write(stats)
        if selected == ADAPTIVE:
            if completed < MIN_STATE_SESSIONS:
                st.write(f"Uses {rule} while gathering completed observations ({completed}/{MIN_STATE_SESSIONS}).")
            else:
                st.write(
                    f"Follows {rule}, which averaged {average_return[rule]:+.3f}% per session in "
                    f"{regime.lower()} and ranked first among the fixed rules after costs, including ties."
                )
            st.caption(RULE_DESCRIPTIONS[rule])
        else:
            st.write(RULE_DESCRIPTIONS[selected])
    st.caption("Signals use the displayed completed bar and target the following close. Comparisons and Adaptive group sessions by HMM risk state.")


def overview_page():
    st.subheader(f"{symbol} · {latest_date:%d %b %Y}")
    st.write(f"**{latest['State']} · {latest['Trend']}**")
    st.caption(f"Latest completed session · {latest_date.tz or 'UTC'}. Trend uses the 63-session return with a ±2% sideways band.")
    state, probability, price, volatility = st.columns(4)
    state.metric("Current market regime", latest["State"])
    probability.metric("HMM state probability", format_probability(latest["Regime probability"]))
    price.metric("Latest adjusted price", f'{latest["Close"]:,.6g}')
    volatility.metric("20-day daily volatility", f'{latest["20-day volatility"]:.2%}')
    st.caption("The HMM uses daily returns and trailing volatility. States are ranked by fitted volatility at each refit.")
    latest_window = history.loc[history["Fit start"].eq(latest["Fit start"])]
    st.caption(f"State probabilities and assignments since {latest['Fit start']:%d %b %Y} · " + " · ".join(
        f"{label}: {format_probability(latest[label])} probability, "
        f"{latest_window['State'].eq(label).sum()}/{len(latest_window)} sessions"
        for label in STATES
    ))
    if latest_window["State"].value_counts().reindex(STATES, fill_value=0).min() < .05 * len(latest_window):
        st.caption("At least one state accounts for fewer than 5% of assignments in this refit window.")
    st.caption("Daily prices come from Yahoo Finance. Unconfirmed current-session bars are excluded.")
    strategy_picker(history, results, latest["State"])


def history_page():
    st.header(f"Historical decisions · {symbol}")
    historical_inspector(history, results)

    st.subheader("Market states · last 15 years")
    session_dates = history.index.tz_localize(None)
    timeline = history.loc[session_dates >= timeline_start, ["State", "Regime probability"]].copy()
    if timeline.empty:
        st.info("Yahoo Finance has no classifiable daily prices for this ticker in the last 15 years.")
    else:
        timeline["Date"] = timeline.index.strftime("%Y-%m-%d")
        st.caption(
            f"{timeline.index[0]:%d %b %Y} to {timeline.index[-1]:%d %b %Y} · "
            f"{len(timeline):,} daily observations. Hover for a date, scroll to zoom, or drag to pan."
        )
        state_timeline = (
            alt.Chart(timeline)
            .mark_tick(orient="vertical", thickness=2, size=24)
            .encode(
                x=alt.X("Date:T", title=None, scale=alt.Scale(type="utc")),
                y=alt.Y("State:N", title=None, sort=list(STATES), scale=alt.Scale(domain=list(STATES))),
                color=alt.Color(
                    "State:N", legend=None,
                    scale=alt.Scale(domain=list(STATES), range=["#16a36c", "#dc5854"]),
                ),
                tooltip=["Date:N", "State:N", alt.Tooltip("Regime probability:Q", format=".1%")],
            )
            .properties(height=160)
            .interactive(bind_y=False)
        )
        st.altair_chart(state_timeline)

    st.subheader("Price and 50-day average")
    st.caption("Last 120 sessions. The price axis is scaled to the values shown.")
    st.altair_chart(price_chart(history))


def strategies_page():
    st.header(f"Strategies · {symbol}")
    st.subheader("Strategy performance by state")
    if results.empty:
        st.info("There are too few completed daily returns to compare strategies for this ticker.")
    else:
        by_state = results.groupby("State")
        # Show ties at the same precision as the displayed returns.
        means = by_state[COMPARED_STRATEGIES].mean().reindex(STATES).round(5)
        summary = means * 100
        summary.insert(0, "Sessions", by_state.size().reindex(STATES, fill_value=0))
        summary["Highest average"] = means.apply(
            lambda row: " / ".join(row.index[row.eq(row.max())]), axis=1
        )
        st.caption(
            f"Average net return per session · {results.index[0]:%d %b %Y} to {results.index[-1]:%d %b %Y} "
            "by signal date. Each row compares the strategies on the same dates."
        )
        st.dataframe(
            summary.rename_axis("Market state").reset_index(),
            hide_index=True,
            column_config={name: st.column_config.NumberColumn(format="%.3f%%") for name in COMPARED_STRATEGIES},
        )
        st.subheader("Strategy equity")
        net_returns = results[COMPARED_STRATEGIES]
        trades = results[[f"Trades {rule}" for rule in COMPARED_STRATEGIES]].set_axis(COMPARED_STRATEGIES, axis=1)
        st.line_chart((1 + net_returns).cumprod(), y_label="Growth of 1")
        stats = performance(net_returns, trades)
        stats[["Annualized return", "Max drawdown"]] *= 100
        st.dataframe(stats, column_config={
            "Annualized return": st.column_config.NumberColumn(format="%.2f%%"),
            "Max drawdown": st.column_config.NumberColumn(format="%.2f%%"),
        })
        st.caption("Equity and performance use the same completed holding periods for every strategy. Dates are signal dates.")
        learned_sessions = int(results["Learned"].sum())
        st.caption(
            f"Adaptive used a learned rule on {learned_sessions:,} of {len(results):,} scored sessions. "
            "Future performance is untested."
        )
        with st.expander("Strategy rules and trade timing"):
            st.markdown("\n".join(f"- **{name}** {description}" for name, description in RULE_DESCRIPTIONS.items()))
            st.write(
                "Each strategy starts in cash, which earns zero here. A signal uses today's close and "
                "market state, trades at the next close, then earns the following close-to-close return. "
                "The calculation subtracts 0.10% per entry or exit and excludes incomplete holding periods."
            )
            st.write(
                "Adaptive updates its choice only after each comparison return is fully observed. "
                "It pays the same transaction cost on its own position changes."
            )

    st.subheader("Costs and time invested")
    costs_and_exposure(history, results)


def model_page():
    st.header(f"Model health · {symbol}")
    model_health(history)
    with st.expander("Experimental next-session estimate"):
        leaders = probabilities[probabilities == probabilities.max()].index
        estimate = leaders[0] if len(leaders) == 1 else "Tie between " + " and ".join(leaders)
        st.write(f"**{estimate}**")
        for label, chance in probabilities.items():
            st.progress(min(1.0, float(chance)), text=f"{label} · {format_probability(chance)}")
        st.caption("The HMM applies its learned transition probabilities to the current state distribution. Predictive accuracy is untested.")


def research_page():
    st.header("Research benchmarks")
    saved_research()


st.set_page_config(page_title="Market Regime Live", page_icon="📈", layout="wide")
page = st.navigation([
    st.Page(overview_page, title="Overview", default=True),
    st.Page(history_page, title="History", url_path="history"),
    st.Page(strategies_page, title="Strategies", url_path="strategies"),
    st.Page(model_page, title="Model health", url_path="model-health"),
    st.Page(research_page, title="Research", url_path="research"),
], position="top")
st.title("Market Regime Live")
if page.url_path == "research":
    page.run()
    st.stop()

st.write("Estimate the current market regime with a Hidden Markov Model and compare strategies for a Yahoo Finance ticker.")

cached_search = st.cache_data(ttl=900, max_entries=128, show_spinner=False)(search_tickers)
with st.expander("Find a company or market"):
    with st.form("ticker_search"):
        query = st.text_input("Company, market, or ticker", placeholder="e.g. Reliance Industries", max_chars=80)
        find = st.form_submit_button("Search Yahoo Finance")
    if find:
        st.session_state["ticker_matches"] = {}
        if not query.strip():
            st.info("Enter a company name, market, or ticker to search.")
        else:
            try:
                with st.spinner("Searching Yahoo Finance…"):
                    matches = cached_search(query.strip())
            except Exception:
                st.warning("Yahoo Finance search is temporarily unavailable. You can still enter a ticker below.")
            else:
                st.session_state["ticker_matches"] = matches
                if matches:
                    st.success(f"Found {len(matches)} matches. Choose one from the ticker dropdown below.")
                else:
                    st.info("No matches. Try another name or enter the exact ticker below.")

symbol = st.session_state.get("selected_ticker", "^NSEI")
ticker_labels = dict(st.session_state.get("ticker_matches", {}))
for ticker, name in TICKERS.items():
    ticker_labels.setdefault(ticker, name)
if symbol:
    ticker_labels.setdefault(symbol, symbol)
options = list(ticker_labels)
with st.form("ticker"):
    ticker_input = st.selectbox(
        "Yahoo Finance ticker", options,
        index=options.index(symbol) if symbol else None,
        format_func=lambda ticker: f"{ticker_labels[ticker]} ({ticker})" if ticker_labels.get(ticker, ticker) != ticker else ticker,
        accept_new_options=True,
        placeholder="Choose a market or type a ticker",
        key="market_ticker",
    )
    st.caption("Choose a preset or search result. You can also type an exact symbol and press Enter.")
    refresh = st.form_submit_button("Analyze / refresh", type="primary")
if refresh:
    symbol = (ticker_input or "").strip().upper()
    if len(symbol) > 40:
        st.error("Enter a Yahoo Finance ticker with no more than 40 characters.")
        st.stop()
    st.session_state["selected_ticker"] = symbol

if not symbol:
    st.info("Choose or enter a Yahoo Finance ticker to get started.")
    st.stop()

timeline_start = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize() - pd.DateOffset(years=15)
# Fetch earlier prices for the first walk-forward training window and feature warmup.
download_start = (timeline_start - pd.DateOffset(years=2)).date().isoformat()
cached_classify = st.cache_data(max_entries=16, show_spinner=False)(classify_history)
try:
    price_key = (symbol, download_start)
    if refresh or st.session_state.get("price_key") != price_key:
        with st.spinner(f"Loading completed sessions for {symbol}…"):
            st.session_state["close"] = load_closes(symbol, download_start)
        st.session_state["price_key"] = price_key
    close = st.session_state["close"]
except ValueError as error:
    st.error(str(error))
    st.stop()
except Exception:
    st.error(f"Could not retrieve or process prices for {symbol}. Try again shortly.")
    st.stop()

try:
    with st.spinner("Analyzing market regimes…"):
        history, probabilities = cached_classify(close)
except (ValueError, FloatingPointError) as error:
    st.warning(f"Regime unavailable. {error}")
    prices = close.rename("Close").to_frame()
    prices["50-day average"] = close.rolling(50).mean()
    st.line_chart(prices.tail(120))
    signals = strategy_positions(prices).iloc[-1].map({0: "Cash", 1: "Hold asset"}).astype(object)
    if pd.isna(prices["50-day average"].iloc[-1]):
        signals["Trend following"] = "Needs 50 price observations"
    st.dataframe(signals.fillna("Needs more price history").rename("Fixed rule position"))
    st.stop()

latest = history.iloc[-1]
latest_date = history.index[-1]
results = score_strategies(history, timeline_start, latest_complete=True)
page.run()
