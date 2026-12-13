"""Fetch ordinary Yahoo Finance daily bars and exclude an unconfirmed current bar."""

from datetime import datetime

import pandas as pd
import yfinance as yf


def load_bars(symbol, start, *, end=None, now=None):
    ticker = yf.Ticker(symbol)
    data = ticker.history(start=start, end=end, interval="1d", auto_adjust=True, timeout=10)
    if data.empty or "Close" not in data:
        raise ValueError(f"No daily prices were returned for {symbol}. Check the ticker and try again.")
    close = data["Close"].sort_index()
    close = close[~close.index.duplicated(keep="last")]
    now = pd.Timestamp(now if now is not None else datetime.now().astimezone())
    local_now = now.tz_convert(close.index.tz or "UTC")
    if close.index[-1].date() == local_now.date():
        try:
            latest_end = ticker.history_metadata["currentTradingPeriod"]["regular"]["end"]
            session_end = pd.Timestamp(float(latest_end), unit="s", tz="UTC").tz_convert(local_now.tz)
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
            session_end = None
        if session_end is None or session_end.date() != local_now.date() or local_now < session_end:
            close = close.iloc[:-1]
    if close.empty:
        raise ValueError(f"No completed daily sessions were returned for {symbol}.")
    return data.loc[~data.index.duplicated(keep="last")].loc[close.index]


def load_closes(symbol, start, *, end=None, now=None):
    return load_bars(symbol, start, end=end, now=now)["Close"]


def search_tickers(query):
    """Return ticker labels in Yahoo Finance's relevance order."""
    matches = {}
    for quote in yf.Search(query, max_results=10, news_count=0, timeout=8).quotes:
        symbol = quote.get("symbol")
        if not symbol:
            continue
        name = quote.get("shortname") or quote.get("longname") or symbol
        exchange = quote.get("exchDisp")
        label = f"{name} · {exchange}" if exchange else name
        matches.setdefault(symbol, label)
    return matches
