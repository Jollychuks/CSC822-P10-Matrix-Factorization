"""Independent numerical checks that accelerated SGD matches Python SGD."""

import copy
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.mf_basic import BasicMF
from src.mf_bias import BiasMF
from src.mf_temporal import TemporalMF
from src.mf_implicit import ImplicitMF
from experiments import compare_models


class OptimizedEquivalenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        g = np.random.default_rng(334)
        pairs = g.choice(12 * 14, size=100, replace=False)
        cls.train = pd.DataFrame({
            "user_id": pairs // 14,
            "item_id": pairs % 14,
            "rating": g.integers(1, 6, len(pairs)),
            "timestamp": 870000000 + g.integers(0, 100000, len(pairs)),
        })
        cls.validation = cls.train.iloc[:15].copy()

    def check_against_python_reference(self, Model, delayed=False):
        opts = dict(factors=6, seed=42, max_epochs=2, patience=2)
        if Model is ImplicitMF:
            opts["update_mode"] = "delayed" if delayed else "online"
        actual = Model(**opts)
        expected = Model(**opts)
        users, items, ratings, times = actual._arrays(self.train)
        actual._initialize(self.train, users, items, ratings, times,
                           np.random.default_rng(42))
        expected._initialize(self.train, users, items, ratings, times,
                             np.random.default_rng(42))
        if Model is ImplicitMF:
            # Include nonzero x so that regularization and overlap matter.
            g = np.random.default_rng(17)
            actual.x[:] = g.normal(0, 0.01, actual.x.shape)
            expected.x[:] = actual.x.copy()
        actual._epoch(users, items, ratings, times, np.random.default_rng(18))

        rng = np.random.default_rng(18)
        lr, reg = expected.learning_rate, expected.regularization
        if Model is not ImplicitMF:
            for j in rng.permutation(len(ratings)):
                u, i = int(users[j]), int(items[j])
                pu, qi = expected.p[u].copy(), expected.q[i].copy()
                extra = 0
                if Model is BasicMF:
                    error = ratings[j] - (pu @ qi)
                else:
                    if Model is TemporalMF:
                        dev = expected._drift(u, times[j])
                        extra = expected.alpha[u] * dev
                    error = ratings[j] - (expected.mu + expected.bu[u]
                                          + expected.bi[i] + pu @ qi + extra)
                expected.p[u] += lr * (error * qi - reg * pu)
                expected.q[i] += lr * (error * pu - reg * qi)
                if Model is not BasicMF:
                    expected.bu[u] += lr * (error - reg * expected.bu[u])
                    expected.bi[i] += lr * (error - reg * expected.bi[i])
                if Model is TemporalMF:
                    expected.alpha[u] += lr * (error * dev - reg * expected.alpha[u])
        else:
            order = np.argsort(users, kind="stable")
            boundaries = np.searchsorted(users[order], np.arange(expected.n_users + 1))
            for u in rng.permutation(expected.n_users):
                block = order[boundaries[u]:boundaries[u + 1]]
                if not len(block):
                    continue
                hist = expected.history[u]
                norm = expected.norm[u]
                implicit = norm * expected.x[hist].sum(axis=0)
                grad_sum = np.zeros(expected.factors)
                for j in rng.permutation(block):
                    i = int(items[j])
                    pu, qi = expected.p[u].copy(), expected.q[i].copy()
                    effective = pu + implicit
                    error = ratings[j] - (expected.mu + expected.bu[u]
                                          + expected.bi[i] + qi @ effective)
                    expected.p[u] += lr * (error * qi - reg * pu)
                    expected.q[i] += lr * (error * effective - reg * qi)
                    expected.bu[u] += lr * (error - reg * expected.bu[u])
                    expected.bi[i] += lr * (error - reg * expected.bi[i])
                    if delayed:
                        grad_sum += error * qi
                    else:
                        expected.x[hist] += lr * (norm * error * qi - reg * expected.x[hist])
                        implicit = (1 - lr * reg) * implicit + lr * error * qi
                if delayed:
                    expected.x[hist] += lr * (norm * grad_sum - reg * expected.x[hist])
        for parameter in actual._parameters():
            np.testing.assert_allclose(getattr(actual, parameter),
                                       getattr(expected, parameter),
                                       atol=1e-12, rtol=1e-12,
                                       err_msg=parameter)

    def test_basic_sgd(self):
        self.check_against_python_reference(BasicMF)

    def test_bias_sgd(self):
        self.check_against_python_reference(BiasMF)

    def test_temporal_sgd(self):
        self.check_against_python_reference(TemporalMF)

    def test_exact_lazy_implicit_sgd(self):
        self.check_against_python_reference(ImplicitMF)

    def test_delayed_ablation_sgd(self):
        self.check_against_python_reference(ImplicitMF, delayed=True)

    def test_checkpoint_reuse(self):
        train = self.train.iloc[:80].copy()
        validation = self.train.iloc[80:].copy()
        signature = compare_models.experiment_fingerprint(train, validation)
        with tempfile.TemporaryDirectory() as folder:
            args = ("implicit", 5, 0.005, 0.05, 2, 2, 42, train, validation, "online")
            first, model = compare_models.train_and_record(
                *args, cache_dir=folder, experiment_digest=signature)
            second, restored = compare_models.train_and_record(
                *args, cache_dir=folder, experiment_digest=signature)
            self.assertFalse(first["cached"])
            self.assertTrue(second["cached"])
            np.testing.assert_allclose(model.predict(validation),
                                       restored.predict(validation), atol=1e-12)


if __name__ == "__main__":
    unittest.main()
