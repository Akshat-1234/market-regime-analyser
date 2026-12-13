import unittest
from unittest.mock import patch

import pandas as pd

from strategies import average_worst_sessions, current_rule, score_strategies


class StrategyTests(unittest.TestCase):
    def setUp(self):
        self.history = pd.DataFrame({
            "Close": [100, 100, 100, 100, 100, 95, 110, 121, 121, 900],
            "50-day average": 100,
            "State": ["Near average"] * 5 + ["Downtrend"] + ["Uptrend"] * 4,
        }, index=pd.date_range("2025-01-01", periods=10, tz="Asia/Kolkata"))

    def test_returns_start_after_execution_and_keep_the_signal_state(self):
        scored = score_strategies(self.history, pd.Timestamp("2025-01-01"))
        self.assertEqual(scored.index.tolist(), self.history.index[5:7].tolist())
        first, second = scored.iloc[0], scored.iloc[1]
        self.assertEqual(first["State"], "Downtrend")
        self.assertAlmostEqual(first["Buy and hold"], 0.099)
        self.assertAlmostEqual(first["Pullback"], 0.099)
        self.assertAlmostEqual(first["Trend following"], 0)
        self.assertAlmostEqual(second["Buy and hold"], 0)
        self.assertAlmostEqual(second["Pullback"], -0.001)
        self.assertAlmostEqual(second["Trend following"], -0.001)

    def test_each_strategy_starts_in_cash_at_the_scoring_cutoff(self):
        scored = score_strategies(self.history, pd.Timestamp("2025-01-07"))
        self.assertEqual(len(scored), 1)
        self.assertAlmostEqual(scored.iloc[0]["Buy and hold"], -0.001)
        self.assertAlmostEqual(scored.iloc[0]["Pullback"], 0)

    @patch("strategies.MIN_STATE_SESSIONS", 1)
    def test_adaptive_waits_for_realized_return_and_charges_own_exit(self):
        history = pd.DataFrame({
            "Close": [100] * 6 + [110, 99, 99, 99, 99, 99],
            "50-day average": 200,
            "State": "Downtrend",
        }, index=pd.date_range("2025-01-01", periods=12))
        results = score_strategies(history, pd.Timestamp("2025-01-01"))
        self.assertEqual(results["Rule"].iloc[:3].tolist(), ["Buy and hold", "Buy and hold", "Trend following"])
        self.assertEqual(results["Learned"].iloc[:3].tolist(), [False, False, True])
        self.assertAlmostEqual(results["Adaptive"].iloc[0], -0.101)
        self.assertAlmostEqual(results["Adaptive"].iloc[2], -0.001)
        self.assertEqual(current_rule(results, "Downtrend"), ("Trend following", 4))
        self.assertEqual(current_rule(results, "Uptrend"), ("Buy and hold", 0))

    def test_downside_averages_each_strategys_worst_returns(self):
        returns = pd.DataFrame({"First": range(21), "Second": range(0, -21, -1)})
        self.assertTrue(average_worst_sessions(returns.iloc[:19]).isna().all())
        self.assertEqual(average_worst_sessions(returns).to_dict(), {"First": 0.5, "Second": -19.5})
