"""Koren et al. (2009), Eq. 6: SVD++ with training-only implicit histories.

The default `online` mode updates x_j after *every rating* and uses the
updated implicit representation on the next rating. `delayed` retains the
previous user-block approximation solely for an ablation comparison.

Member 2 owns this module. Run: python -m src.mf_implicit
"""

import numpy as np
from src.mf_basic import run_model
from src.mf_bias import BiasMF
from src.fast_kernels import implicit_user_block_sgd, implicit_user_representations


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
        self.history_ptr = np.zeros(self.n_users + 1, dtype=np.int64)
        for u, hist in enumerate(self.history):
            self.history_ptr[u + 1] = self.history_ptr[u] + len(hist)
        self.history_items = np.concatenate(self.history).astype(np.int64)


    def _parameters(self):
        return (*super()._parameters(), "x")

    def _epoch(self, users, items, ratings, timestamps, rng):
        """User-block per-rating SGD with an exact, lazy implicit-factor update.

        In online mode the prediction and gradients are computed after every
        prior rating update. The combined x update is algebraically equivalent
        to direct writes after every rating, without repeated history writes.
        The delayed mode is retained only for the controlled ablation.
        """
        order = np.argsort(users, kind="stable")
        boundaries = np.searchsorted(users[order], np.arange(self.n_users + 1))
        block_users = rng.permutation(self.n_users).astype(np.int64)
        block_ptr = np.zeros(self.n_users + 1, dtype=np.int64)
        permutations = []
        for b, u in enumerate(block_users):
            block = order[boundaries[u]:boundaries[u + 1]]
            if len(block):
                permutations.append(rng.permutation(block))
            block_ptr[b + 1] = block_ptr[b] + len(block)
        rating_order = np.concatenate(permutations).astype(np.int64)
        implicit_user_block_sgd(
            block_users, block_ptr, rating_order, users, items, ratings,
            self.history_ptr, self.history_items, self.norm, self.p,
            self.q, self.bu, self.bi, self.x, self.mu,
            self.learning_rate, self.regularization,
            self.update_mode == "delayed",
        )

    def _raw_predictions(self, users, items, timestamps):
        predictions = super()._raw_predictions(users, items, timestamps)
        both = (users >= 0) & (users < self.n_users) & (
            items >= 0) & (items < self.n_items
        )
        if not np.any(both):
            return predictions
        implicit_users = implicit_user_representations(
            self.history_ptr, self.history_items, self.norm, self.x
        )
        predictions[both] += np.einsum(
            "ij,ij->i", implicit_users[users[both]], self.q[items[both]]
        )
        return predictions


if __name__ == "__main__":
    run_model(ImplicitMF)
