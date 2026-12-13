import unittest

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

from regimes import REFIT_SESSIONS, STATES, classify_history, filter_probabilities


class MarketRegimeTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        returns = rng.normal(0, np.tile(np.repeat([0.005, 0.015, 0.035], 100), 2))
        self.prices = pd.Series(100 * np.exp(returns.cumsum()), index=pd.bdate_range("2022-01-03", periods=600))

    def test_filter_matches_terminal_posterior_on_each_prefix(self):
        model = GaussianHMM(n_components=2, covariance_type="diag")
        model.startprob_ = np.array([0.6, 0.4])
        model.transmat_ = np.array([[0.9, 0.1], [0.25, 0.75]])
        model.means_ = np.array([[-1.0], [1.0]])
        model.covars_ = np.array([[0.5], [0.7]])
        training = np.array([[-0.8], [-1.2]])
        observations = np.array([[0.9], [1.3], [-1.1]])
        previous = model.predict_proba(training)[-1]
        filtered = filter_probabilities(model, observations, previous)

        expected = [
            model.predict_proba(np.concatenate([training, observations[:end]]))[-1]
            for end in range(1, len(observations) + 1)
        ]
        np.testing.assert_allclose(filtered, expected)

    def test_future_price_changes_leave_earlier_filtered_states_unchanged(self):
        original, forecast = classify_history(self.prices)
        changed = self.prices.copy()
        changed.iloc[-8:] *= 1.7
        updated, _ = classify_history(changed)

        pd.testing.assert_frame_equal(original.iloc[:-8], updated.iloc[:-8])
        self.assertEqual(original.index[0], self.prices.index[REFIT_SESSIONS + 20])
        self.assertEqual(forecast.index.tolist(), list(STATES))
        self.assertAlmostEqual(forecast.sum(), 1)
        self.assertTrue(original["Regime probability"].between(1 / 3, 1).all())

    def test_history_must_be_long_enough_to_train_then_filter(self):
        with self.assertRaisesRegex(ValueError, "at least 273 daily prices"):
            classify_history(self.prices.iloc[:272])

    def test_constant_prices_report_a_training_problem(self):
        with self.assertRaisesRegex(ValueError, "needs variation"):
            classify_history(self.prices * 0 + 100)


if __name__ == "__main__":
    unittest.main()
