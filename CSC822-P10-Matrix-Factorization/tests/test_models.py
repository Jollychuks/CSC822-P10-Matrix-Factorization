"""Executable checks for the fitting path and train-only features."""
import unittest
import numpy as np
import pandas as pd
from src.mf_basic import BasicMF
from src.mf_bias import BiasMF
from src.mf_implicit import ImplicitMF
from src.mf_temporal import TemporalMF
from src.metrics import calculate_rmse

class ModelTests(unittest.TestCase):
    def setUp(self):
        self.train = pd.DataFrame({"user_id": [0, 0, 1, 1, 2, 2],
                                   "item_id": [0, 1, 0, 2, 1, 2],
                                   "rating": [5, 4, 1, 2, 4, 3],
                                   "timestamp": [900000000, 900000010, 900000000,
                                                 900086400, 900086400, 900172800]})
        self.val = pd.DataFrame({"user_id": [0, 1, 2], "item_id": [2, 1, 0],
                                 "rating": [3, 2, 5],
                                 "timestamp": [900172800, 900172800, 900172800]})

    def test_variants_fit_and_are_reproducible(self):
        for variant, cls in (("basic", BasicMF), ("bias", BiasMF),
                             ("implicit", ImplicitMF), ("temporal", TemporalMF)):
            with self.subTest(variant=variant):
                def fit():
                    return cls(factors=3,
                                               max_epochs=4, patience=2).fit(self.train, self.val)
                first, second = fit(), fit()
                self.assertTrue(np.array_equal(first.predict(self.val), second.predict(self.val)))
                self.assertTrue(np.isfinite(calculate_rmse(self.val.rating, first.predict(self.val))))
                self.assertGreaterEqual(first.best_epoch, 1)
                self.assertEqual(len(first.history_train_rmse), len(first.history_rmse))
                self.assertTrue(np.isfinite(first.history_train_rmse).all())

    def test_team_training_defaults_apply_to_all_models(self):
        for model_cls in (BasicMF, BiasMF, ImplicitMF, TemporalMF):
            with self.subTest(model=model_cls.__name__):
                m = model_cls()
                self.assertEqual(m.max_epochs, 200)
                self.assertEqual(m.patience, 30)
                self.assertEqual(m.seed, 42)
                self.assertEqual(m.learning_rate, 0.005)
                self.assertEqual(m.regularization, 0.05)

    def test_implicit_history_uses_training_only(self):
        train = self.train[self.train.user_id != 0].copy().reset_index(drop=True)
        train.loc[len(train)] = [0, 0, 3, 900000000]
        model = ImplicitMF(factors=2,
                                    max_epochs=2).fit(train, self.val)
        self.assertEqual(model.history[0].tolist(), [0])

    def test_temporal_reference_is_train_only(self):
        model = TemporalMF(factors=2,
                                    max_epochs=2).fit(self.train, self.val)
        expected = np.mean(self.train[self.train.user_id == 0].timestamp) / 86400
        self.assertAlmostEqual(model.mean_day[0], expected)

    def test_plain_model_predicts_only_factor_dot_product(self):
        model = BasicMF(factors=2, max_epochs=2).fit(self.train, self.val)
        user, item = int(self.val.user_id.iloc[0]), int(self.val.item_id.iloc[0])
        expected = np.clip(model.p[user] @ model.q[item], 1.0, 5.0)
        self.assertAlmostEqual(model.predict(self.val)[0], expected)

if __name__ == "__main__":
    unittest.main()
