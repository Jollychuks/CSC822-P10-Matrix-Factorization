"""Bias-aware matrix factorization: Equations 4 and 5.

Member 1 owns this module. Run independently: python -m src.mf_bias
"""

import numpy as np
from src.mf_basic import BasicMF, run_model


class BiasMF(BasicMF):
    """Global mean and regularized user/item offsets plus factors."""
    factor_scale = 0.05

    def _initialize(self, train, users, items, ratings, timestamps, rng):
        super()._initialize(train, users, items, ratings, timestamps, rng)
        self.bu = np.zeros(self.n_users)
        self.bi = np.zeros(self.n_items)

    def _parameters(self):
        return (*super()._parameters(), "bu", "bi")

    def _epoch(self, users, items, ratings, timestamps, rng):
        lr, reg = self.learning_rate, self.regularization
        for j in rng.permutation(len(ratings)):
            u, i = int(users[j]), int(items[j])
            pu, qi = self.p[u].copy(), self.q[i].copy()
            error = ratings[j] - (self.mu + self.bu[u] + self.bi[i] + pu @ qi)
            self.p[u] += lr * (error * qi - reg * pu)
            self.q[i] += lr * (error * pu - reg * qi)
            self.bu[u] += lr * (error - reg * self.bu[u])
            self.bi[i] += lr * (error - reg * self.bi[i])

    def _raw_predictions(self, users, items, timestamps):
        known_u = (users >= 0) & (users < self.n_users)
        known_i = (items >= 0) & (items < self.n_items)
        both = known_u & known_i
        prediction = np.full(len(users), self.mu)
        prediction[known_u] += self.bu[users[known_u]]
        prediction[known_i] += self.bi[items[known_i]]
        prediction[both] += np.einsum("ij,ij->i", self.p[users[both]], self.q[items[both]])
        return prediction


if __name__ == "__main__":
    run_model(BiasMF)
