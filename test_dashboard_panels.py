from unittest import TestCase

import pandas as pd

from dashboard_panels import inspect_decision
from regimes import STATES
from strategies import ADAPTIVE, STRATEGIES


class HistoricalInspectorTests(TestCase):
    def test_inspection_shows_the_actual_adaptive_rule_at_the_signal_date(self):
        dates = pd.bdate_range("2025-01-01", periods=10)
        history = pd.DataFrame({
            "Close": [100] * 10, "50-day average": [110] * 10, "State": STATES[0],
        }, index=dates)
        results = pd.DataFrame({
            "State": STATES[0], "Rule": "Trend following",
            **{rule: -0.001 for rule in [*STRATEGIES, ADAPTIVE]},
        }, index=dates[5:8])

        _, execution, outcome, rule, signals, net = inspect_decision(history, results, 5)
        self.assertEqual((execution, outcome), (dates[6], dates[7]))
        self.assertEqual(rule, "Trend following")
        self.assertEqual(signals[ADAPTIVE], 0)
        self.assertAlmostEqual(net[ADAPTIVE], -.1)

        _, execution, outcome, _, _, net = inspect_decision(history, results, 9)
        self.assertIsNone(execution)
        self.assertIsNone(outcome)
        self.assertIsNone(net)
