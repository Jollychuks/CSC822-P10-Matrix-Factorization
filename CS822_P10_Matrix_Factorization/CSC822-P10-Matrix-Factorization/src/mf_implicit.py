"""Koren et al. (2009), Eq. 6: SVD++ with training-only implicit histories.

The default `online` mode updates x_j after *every rating* and uses the
updated implicit representation on the next rating. `delayed` retains the
previous user-block approximation solely for an ablation comparison.

Member 2 owns this module. Run: python -m src.mf_implicit
"""

import numpy as np
from src.mf_basic import run_model
from src.mf_bias import BiasMF


class ImplicitMF(BiasMF):
    """Bias-aware matrix factorization with learned rating-presence factors."""

    def __init__(self, *args, update_mode="online", **kwargs):
        super().__init__(*args, **kwargs)
        if update_mode not in ("online", "delayed"):
            raise ValueError("update_mode must be 'online' or 'delayed'")
        self.update_mode = update_mode

    def _initialize(self, train, users, items, ratings, timestamps, rng):
        super()._initialize(train, users, items, ratings, timestamps, rng)
        self.x = np.zeros((self.n_items, self.factors), dtype=float)
        # N(u) contains only the UNIQUE movies rated by u in TRAINING.
        self.history = [np.unique(items[users == u]) for u in range(self.n_users)]
        self.norm = np.array([1 / np.sqrt(len(h)) if len(h) else 0.0
                              for h in self.history], dtype=float)

    def _parameters(self):
        return (*super()._parameters(), "x")

    def _epoch(self, users, items, ratings, timestamps, rng):
        """Shuffle users, then ratings within a user; apply exact online SGD.

        The two modes use identical rating order, initialization, and learning
        rates. Only the implicit-factor update schedule is different.
        """
        lr, reg = self.learning_rate, self.regularization
        order = np.argsort(users, kind="stable")
        boundaries = np.searchsorted(users[order], np.arange(self.n_users + 1))
        for u in rng.permutation(self.n_users):
            block = order[boundaries[u]:boundaries[u + 1]]
            if len(block) == 0:
                continue
            hist = self.history[u]
            normalizer = self.norm[u]
            implicit = normalizer * self.x[hist].sum(axis=0)
            grad_implicit = np.zeros(self.factors, dtype=float)

            for j in rng.permutation(block):
                i = int(items[j])
                old_p, old_q = self.p[u].copy(), self.q[i].copy()
                effective = old_p + implicit
                error = ratings[j] - (
                    self.mu + self.bu[u] + self.bi[i] + old_q @ effective
                )
                # Use the same pre-update parameter values for all gradients.
                old_bu, old_bi = self.bu[u], self.bi[i]
                self.p[u] += lr * (error * old_q - reg * old_p)
                self.q[i] += lr * (error * effective - reg * old_q)
                self.bu[u] += lr * (error - reg * old_bu)
                self.bi[i] += lr * (error - reg * old_bi)

                if self.update_mode == "online":
                    # Per-rating SGD: each history vector has its own L2 penalty.
                    # Includes the current target item because N(u) is a user's
                    # rating-presence history, not a leave-one-out history.
                    self.x[hist] += lr * (
                        normalizer * error * old_q - reg * self.x[hist]
                    )
                    # This recurrence exactly matches norm * sum(x[hist]) after
                    # the update (since len(hist) * norm**2 == 1). It avoids
                    # re-summing all history vectors after each rating.
                    implicit = (1.0 - lr * reg) * implicit + lr * error * old_q
                else:
                    # Original approximation: x and implicit are frozen across
                    # the user block; the L2 penalty is applied once per block.
                    grad_implicit += error * old_q

            if self.update_mode == "delayed":
                self.x[hist] += lr * (
                    normalizer * grad_implicit - reg * self.x[hist]
                )

    def _raw_predictions(self, users, items, timestamps):
        predictions = super()._raw_predictions(users, items, timestamps)
        both = (users >= 0) & (users < self.n_users) & (
            items >= 0) & (items < self.n_items
        )
        if not np.any(both):
            return predictions
        implicit_users = np.zeros((self.n_users, self.factors), dtype=float)
        for u, hist in enumerate(self.history):
            if len(hist):
                implicit_users[u] = self.norm[u] * self.x[hist].sum(axis=0)
        predictions[both] += np.einsum(
            "ij,ij->i", implicit_users[users[both]], self.q[items[both]]
        )
        return predictions


if __name__ == "__main__":
    run_model(ImplicitMF)
