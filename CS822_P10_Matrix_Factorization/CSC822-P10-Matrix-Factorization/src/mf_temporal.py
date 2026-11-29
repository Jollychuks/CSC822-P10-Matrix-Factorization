"""Equation 7 subset: time-varying user bias with static item and user factors.

Member 3 owns this module. Run independently: python -m src.mf_temporal
"""

import numpy as np
from src.mf_basic import run_model
from src.mf_bias import BiasMF


class TemporalMF(BiasMF):
    """A signed time-deviation term is added to the learned user bias."""

    def _initialize(self, train, users, items, ratings, timestamps, rng):
        super()._initialize(train, users, items, ratings, timestamps, rng)
        days = timestamps.astype(float) / 86400.0
        counts = np.bincount(users, minlength=self.n_users)
        self.mean_day = np.bincount(users, weights=days, minlength=self.n_users) / np.maximum(counts, 1)
        self.alpha = np.zeros(self.n_users)

    def _parameters(self):
        return (*super()._parameters(), "alpha")

    def _drift(self, users, timestamps):
        delta = np.asarray(timestamps, dtype=float) / 86400.0 - self.mean_day[users]
        return np.sign(delta) * (np.abs(delta) / 365.0) ** 0.4

    def _epoch(self, users, items, ratings, timestamps, rng):
        lr, reg = self.learning_rate, self.regularization
        for j in rng.permutation(len(ratings)):
            u, i = int(users[j]), int(items[j])
            pu, qi = self.p[u].copy(), self.q[i].copy()
            drift = self._drift(u, timestamps[j])
            error = ratings[j] - (self.mu + self.bu[u] + self.bi[i] + pu @ qi + self.alpha[u] * drift)
            self.p[u] += lr * (error * qi - reg * pu)
            self.q[i] += lr * (error * pu - reg * qi)
            self.bu[u] += lr * (error - reg * self.bu[u])
            self.bi[i] += lr * (error - reg * self.bi[i])
            self.alpha[u] += lr * (error * drift - reg * self.alpha[u])

    def _raw_predictions(self, users, items, timestamps):
        prediction = super()._raw_predictions(users, items, timestamps)
        known_u = (users >= 0) & (users < self.n_users)
        prediction[known_u] += self.alpha[users[known_u]] * self._drift(users[known_u], timestamps[known_u])
        return prediction


if __name__ == "__main__":
    run_model(TemporalMF)
