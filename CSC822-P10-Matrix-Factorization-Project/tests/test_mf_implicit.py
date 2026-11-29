"""Member 2: online SVD++ correctness, leakage, reproducibility and integration."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.mf_implicit import ImplicitMF


def frame(records):
    return pd.DataFrame(records, columns=["user_id", "item_id", "rating", "timestamp"])


class TestImplicitMF(unittest.TestCase):
    def setUp(self):
        self.train = frame([
            (0, 0, 4, 100), (0, 1, 3, 110), (0, 2, 5, 120),
            (1, 0, 2, 130), (1, 1, 4, 140), (1, 3, 4, 150),
            (2, 2, 3, 160), (2, 3, 2, 170),
        ])
        self.val = frame([(0, 3, 5, 180), (2, 1, 3, 190)])

    def test_training_history_excludes_validation(self):
        m = ImplicitMF(factors=3, max_epochs=2, patience=2, seed=9).fit(self.train, self.val)
        np.testing.assert_array_equal(m.history[0], [0, 1, 2])
        np.testing.assert_array_equal(m.history[2], [2, 3])
        self.assertNotIn(3, m.history[0])  # held-out rating must not enter N(0)
        self.assertAlmostEqual(m.norm[0], 1 / np.sqrt(3))

    def test_per_rating_l2_penalty_is_applied_per_rating(self):
        # All data values are the global mean and q=p=0, so x only decays.
        train = frame([(0, 0, 3, 100), (0, 1, 3, 101)])
        m = ImplicitMF(factors=2, learning_rate=0.1, regularization=0.25,
                       max_epochs=1, patience=1)
        u, i, r, t = m._arrays(train)
        m._initialize(train, u, i, r, t, np.random.default_rng(3))
        m.p[:] = 0.0
        m.q[:] = 0.0
        m.x[:] = 2.0
        m._epoch(u, i, r, t, np.random.default_rng(3))
        expected = 2.0 * (1 - 0.1 * 0.25) ** 2
        np.testing.assert_allclose(m.x, expected, rtol=1e-12, atol=1e-12)

    def test_delayed_approx_penalty_only_once(self):
        train = frame([(0, 0, 3, 100), (0, 1, 3, 101)])
        m = ImplicitMF(factors=2, learning_rate=0.1, regularization=0.25,
                       max_epochs=1, patience=1, update_mode="delayed")
        u, i, r, t = m._arrays(train)
        m._initialize(train, u, i, r, t, np.random.default_rng(3))
        m.p[:] = 0.0
        m.q[:] = 0.0
        m.x[:] = 2.0
        m._epoch(u, i, r, t, np.random.default_rng(3))
        np.testing.assert_allclose(m.x, 2.0 * (1 - 0.1 * 0.25))

    def test_implicit_cache_recurrence_matches_resummed_vectors(self):
        # For each SGD step, norm*sum(x_new) = a*implicit_old + lr*error*q_old.
        rng = np.random.default_rng(13)
        x = rng.normal(size=(3, 4))
        norm = 1 / np.sqrt(3)
        implicit = norm * x.sum(axis=0)
        lr, reg = 0.01, 0.06
        for _ in range(6):
            error, q = rng.normal(), rng.normal(size=4)
            x += lr * (norm * error * q - reg * x)
            implicit = (1 - lr * reg) * implicit + lr * error * q
            np.testing.assert_allclose(implicit, norm * x.sum(axis=0), atol=1e-12)

    def test_same_seed_gives_same_model(self):
        a = ImplicitMF(factors=4, max_epochs=3, patience=3, seed=42).fit(self.train, self.val)
        b = ImplicitMF(factors=4, max_epochs=3, patience=3, seed=42).fit(self.train, self.val)
        np.testing.assert_allclose(a.predict(self.val), b.predict(self.val))
        np.testing.assert_allclose(a.x, b.x)

    def test_prediction_depends_on_implicit_vectors(self):
        m = ImplicitMF(factors=3, max_epochs=2, patience=2, seed=11).fit(self.train, self.val)
        m.q[3] = 1.0
        before = m.predict(self.val)[0]
        m.x[m.history[0]] += 0.05
        after = m.predict(self.val)[0]
        self.assertNotAlmostEqual(before, after)

    def test_invalid_update_mode(self):
        with self.assertRaises(ValueError):
            ImplicitMF(update_mode="stale")


if __name__ == "__main__":
    unittest.main()
