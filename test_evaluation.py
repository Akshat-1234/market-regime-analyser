from unittest import TestCase

import pandas as pd

from evaluation import compare_trend_filters
from regimes import STATES


class TrendFilterTests(TestCase):
    def test_same_trend_signal_and_horizon_with_separate_filters(self):
        calm, volatile = STATES
        dates = pd.date_range("2025-01-01", periods=5)
        history = pd.DataFrame({
            "Close": [100, 110, 99, 108, 110],
            "50-day average": [90, 90, 100, 90, 90],
            "State": [calm, volatile, calm, calm, calm],
            "Volatility baseline": [volatile, calm, calm, calm, calm],
        }, index=dates)

        results = compare_trend_filters(history, dates[:3], cost=0.001)

        self.assertEqual(results["Sessions"].tolist(), [3, 3, 3])
        self.assertEqual(results["Share invested"].tolist(), [2 / 3, 1 / 3, 1 / 3])
        self.assertEqual(results["Trades"].tolist(), [2, 2, 2])
        self.assertAlmostEqual(results.loc["Trend + HMM filter", "Max drawdown"], 1 - .899 * .999)
