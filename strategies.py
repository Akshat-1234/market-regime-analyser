"""Compare fixed and adaptive long/cash rules by the state on each decision date."""

from math import ceil

import pandas as pd


STRATEGIES = ("Buy and hold", "Trend following", "Pullback")
ADAPTIVE = "Adaptive"
MIN_STATE_SESSIONS = 30
TRADE_COST = 0.001  # 10 basis points per entry or exit


def strategy_positions(history: pd.DataFrame) -> pd.DataFrame:
    """Return each fixed rule's target position using prices available on that date."""
    close = history["Close"]
    earlier_close = close.shift(5)
    return pd.DataFrame({
        "Buy and hold": 1,
        "Trend following": (close > history["50-day average"]).astype(int),
        "Pullback": (close < earlier_close).astype(int).where(earlier_close.notna()),
    }, index=history.index)


def next_close_returns(close):
    """Return from the next close to the close after it, indexed by signal date."""
    return close.shift(-2) / close.shift(-1) - 1


def net_returns(positions, holding_returns, cost):
    """Charge turnover from an initial cash position on a common signal index."""
    trades = positions.diff().fillna(positions).abs()
    return positions.mul(holding_returns, axis="index") - trades * cost, trades


def score_strategies(history: pd.DataFrame, start: pd.Timestamp, *, cost=TRADE_COST, latest_complete=False) -> pd.DataFrame:
    """Return net results indexed by signal date, with a one-session execution delay."""
    # Leave out the latest bar because it may still be in progress.
    closed = history if latest_complete else history.iloc[:-1]
    close = closed["Close"]
    positions = strategy_positions(closed)

    # Decide at close t, trade at close t+1, and earn the t+1 to t+2 return.
    holding_return = next_close_returns(close)
    eligible = (
        (closed.index.tz_localize(None) >= start)
        & positions["Pullback"].notna()
        & holding_return.notna()
    )
    positions = positions.loc[eligible]

    # Each strategy starts the scored window in cash and changes position only when its signal changes.
    net, trades = net_returns(positions, holding_return.loc[eligible], cost)
    states = closed.loc[eligible, "State"]
    completed_at = closed.index.to_series().shift(-2).loc[eligible]
    rules = pd.Series(STRATEGIES[0], index=positions.index)
    learned = pd.Series(False, index=positions.index)

    for _, state_returns in net.groupby(states):
        # Move each return to the session when it became known before calculating averages.
        known_returns = state_returns.set_axis(completed_at.loc[state_returns.index])
        averages = known_returns.expanding(min_periods=MIN_STATE_SESSIONS).mean()
        ready = averages.reindex(state_returns.index, method="ffill").dropna()
        rules.loc[ready.index] = ready.round(12).idxmax(axis=1)
        learned.loc[ready.index] = True

    # A change of rule incurs a cost only if it changes the portfolio's actual position.
    adaptive_position = sum(positions[rule] * rules.eq(rule) for rule in STRATEGIES)
    net[ADAPTIVE], trades[ADAPTIVE] = net_returns(adaptive_position, holding_return.loc[eligible], cost)
    return net.join(trades.add_prefix("Trades ")).assign(State=states, Rule=rules, Learned=learned)


def current_rule(results: pd.DataFrame, state: str) -> tuple[str, int]:
    """Choose a rule for the latest state from its already completed observations."""
    completed = results.loc[results["State"].eq(state), list(STRATEGIES)]
    if len(completed) < MIN_STATE_SESSIONS:
        return STRATEGIES[0], len(completed)
    return completed.mean().round(12).idxmax(), len(completed)


def performance(returns, trades):
    equity = (1 + returns).cumprod()
    elapsed = (returns.index[-1] - returns.index[0]).days
    annualized = equity.iloc[-1] ** (365.25 / elapsed) - 1 if elapsed else float("nan")
    return pd.DataFrame({
        "Annualized return": annualized,
        "Max drawdown": (1 - equity / equity.cummax().clip(lower=1)).max(),
        "Trades": trades.sum().astype(int),
    })


def average_worst_sessions(returns: pd.DataFrame) -> pd.Series:
    """Average each strategy's lowest 5% of net returns, rounding the count up."""
    if len(returns) < 20:
        return pd.Series(float("nan"), index=returns.columns)
    tail_count = ceil(len(returns) * 0.05)
    return returns.apply(lambda strategy: strategy.nsmallest(tail_count).mean())
