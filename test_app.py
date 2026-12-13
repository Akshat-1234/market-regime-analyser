"""Exercise the Streamlit flow without a live Yahoo dependency."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from market_data import load_closes


class AppTests(TestCase):
    @patch("market_data.yf.Ticker")
    def test_current_bar_excluded_until_verified_close(self, ticker):
        ticker.return_value.history.return_value = pd.DataFrame(
            {"Close": [100, 110]}, index=pd.date_range("2026-12-10", periods=2, tz="Asia/Kolkata")
        )
        session_end = pd.Timestamp("2026-12-11 15:30", tz="Asia/Kolkata")
        ticker.return_value.history_metadata = {"currentTradingPeriod": {"regular": {"end": session_end.timestamp()}}}
        self.assertEqual(len(load_closes("TEST", "2026-12-10", now=session_end - pd.Timedelta(hours=1))), 1)
        self.assertEqual(len(load_closes("TEST", "2026-12-10", now=session_end)), 2)

    @patch("market_data.load_closes")
    def test_strategy_picker_and_price_failure(self, fetch):
        rng = np.random.default_rng(12)
        fetch.return_value = pd.Series(
            100 * np.exp(np.cumsum(rng.normal(0, .01, 600))),
            index=pd.bdate_range("2023-01-02", periods=600),
        )
        app = AppTest.from_file("app.py", default_timeout=20).run()
        self.assertFalse(app.exception)
        self.assertIn("Avg. of worst 5%", app.dataframe[0].value.columns)
        self.assertFalse(any("Strategy equity" == heading.value for heading in app.subheader))
        app.radio[0].set_value("Adaptive").run()
        self.assertTrue(any("Adaptive ·" in element.value for element in app.markdown))

        app.selectbox[0].select("SPY")
        next(button for button in app.button if button.label == "Analyze / refresh").click().run()
        self.assertTrue(any(heading.value.startswith("SPY ·") for heading in app.subheader))
        fetch.assert_called_with("SPY", app.session_state["price_key"][1])

        fetch.return_value = fetch.return_value.iloc[:100]
        app = AppTest.from_file("app.py").run()
        self.assertIn("at least 273", app.warning[0].value)
        self.assertIn("Fixed rule position", app.dataframe[0].value.columns)
        fetch.side_effect = ConnectionError("provider unavailable")
        app = AppTest.from_file("app.py").run()
        self.assertIn("Could not retrieve", app.error[0].value)

    @patch("market_data.yf.Search")
    @patch("market_data.load_closes")
    def test_yahoo_name_search_adds_a_selectable_ticker(self, fetch, search):
        fetch.return_value = pd.Series(
            100 * np.exp(np.cumsum(np.random.default_rng(12).normal(0, .01, 600))),
            index=pd.bdate_range("2023-01-02", periods=600),
        )
        search.return_value.quotes = [
            {"symbol": "RELIANCE.NS", "shortname": "Reliance Industries", "exchDisp": "NSE"},
            {"shortname": "Skip results without symbols"},
        ]
        app = AppTest.from_file("app.py", default_timeout=20).run()
        app.text_input[0].set_value("Reliance")
        next(button for button in app.button if button.label == "Search Yahoo Finance").click().run()
        self.assertFalse(app.exception)
        self.assertIn("Reliance Industries · NSE (RELIANCE.NS)", app.selectbox[0].options)
        app.selectbox[0].select("RELIANCE.NS")
        next(button for button in app.button if button.label == "Analyze / refresh").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(fetch.call_args.args[0], "RELIANCE.NS")
