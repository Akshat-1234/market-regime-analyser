"""Check the richer feature pipeline and train-only PCA against future-price edits."""

from unittest import TestCase

import numpy as np
import pandas as pd

from feature_study import build_feature_sets
from regimes import classify_history


class FeatureStudyTests(TestCase):
    def test_future_prices_do_not_change_pca_regimes(self):
        rng = np.random.default_rng(17)
        close = pd.Series(100 * np.exp(rng.normal(0, .01, 600).cumsum()),
                          index=pd.bdate_range("2020-01-01", periods=600))
        bars = pd.DataFrame({
            "Close": close, "Open": close.shift().fillna(close.iloc[0]) * (1 + rng.normal(0, .002, len(close))),
            "High": close * (1 + rng.uniform(.001, .02, len(close))),
            "Low": close * (1 - rng.uniform(.001, .02, len(close))),
        })
        changed = bars.copy()
        changed.iloc[-20:] *= 1.25

        def fit(data):
            baseline, original, broad = build_feature_sets(data)
            self.assertEqual([baseline.shape[1], original.shape[1], broad.shape[1]], [2, 4, 16])
            return classify_history(data.Close, features=broad.dropna(), pca_components=3)[0]

        before, after = fit(bars), fit(changed)
        self.assertTrue(before["PCA explained variance"].between(0, 1).all())
        pd.testing.assert_frame_equal(before.iloc[:-20], after.iloc[:-20])
