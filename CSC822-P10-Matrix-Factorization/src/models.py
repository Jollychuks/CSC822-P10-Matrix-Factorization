"""Paper models. All updates use only observed ratings from the training frame.

The implicit variant implements the rating-presence portion of Equation 6,
without user attributes. The temporal variant implements b_u(t) in Equation 7,
not time-varying item biases or factors. Those scope choices matter when
comparing this small-data experiment with the Netflix Figure 4 curves.
"""

from __future__ import annotations

import copy
import numpy as np

from src.metrics import calculate_rmse


class MatrixFactorization:
    def __init__(self, variant="basic", factors=20, learning_rate=0.005,
                 regularization=0.05, max_epochs=50, patience=7, seed=42):
        if variant not in {"basic", "bias", "implicit", "temporal"}:
            raise ValueError(f"Unknown model: {variant}")
        if factors < 1 or max_epochs < 1 or patience < 1:
            raise ValueError("factors, max_epochs, and patience must be positive")
        if learning_rate <= 0 or regularization < 0:
            raise ValueError("Invalid learning rate or regularization")
        self.variant = variant
        self.factors = factors
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.max_epochs = max_epochs
        self.patience = patience
        self.seed = seed

    @staticmethod
    def _arrays(frame):
        return (frame["user_id"].to_numpy(dtype=np.int64),
                frame["item_id"].to_numpy(dtype=np.int64),
                frame["rating"].to_numpy(dtype=float),
                frame["timestamp"].to_numpy(dtype=np.int64))

    def fit(self, train, validation):
        if len(train) == 0 or len(validation) == 0:
            raise ValueError("Training and validation must be nonempty")
        u, i, r, t = self._arrays(train)
        if min(u.min(), i.min()) < 0 or not np.all(np.isfinite(r)):
            raise ValueError("Invalid training IDs or ratings")
        rng = np.random.default_rng(self.seed)
        self.n_users = int(u.max()) + 1
        self.n_items = int(i.max()) + 1
        self.mu = float(r.mean())
        # Zero-centered initialization for the bias models avoids a large
        # interaction term competing with the train-only global mean.
        scale = 0.1 if self.variant == "basic" else 0.05
        self.p = rng.normal(0, scale, (self.n_users, self.factors))
        self.q = rng.normal(0, scale, (self.n_items, self.factors))
        self.bu = np.zeros(self.n_users)
        self.bi = np.zeros(self.n_items)
        if self.variant == "implicit":
            self.x = np.zeros((self.n_items, self.factors))
            # Sets are built solely from training ratings. Held-out item IDs
            # must never enter N(u), even for validation or test predictions.
            self.history = [np.unique(i[u == user]) for user in range(self.n_users)]
            self.norm = np.array([1 / np.sqrt(len(h)) if len(h) else 0
                                  for h in self.history])
        if self.variant == "temporal":
            days = t.astype(float) / 86400.0
            counts = np.bincount(u, minlength=self.n_users)
            self.mean_day = np.bincount(u, weights=days, minlength=self.n_users) / np.maximum(counts, 1)
            self.alpha = np.zeros(self.n_users)

        best = float("inf")
        stale = 0
        self.history_rmse = []
        params = ["p", "q", "bu", "bi"]
        if self.variant == "implicit":
            params.append("x")
        if self.variant == "temporal":
            params.append("alpha")
        for epoch in range(self.max_epochs):
            if self.variant == "implicit":
                self._implicit_epoch(u, i, r, rng)
            else:
                self._sgd_epoch(u, i, r, t, rng)
            score = calculate_rmse(validation["rating"], self.predict(validation))
            self.history_rmse.append(score)
            if score < best - 1e-8:
                best, stale = score, 0
                best_state = {key: copy.deepcopy(getattr(self, key)) for key in params}
                self.best_epoch = epoch + 1
            else:
                stale += 1
                if stale >= self.patience:
                    break
        for key, value in best_state.items():
            setattr(self, key, value)
        self.best_val_rmse = best
        return self

    def _sgd_epoch(self, users, items, ratings, times, rng):
        lr, reg = self.learning_rate, self.regularization
        for j in rng.permutation(len(ratings)):
            u, i = int(users[j]), int(items[j])
            pu, qi = self.p[u].copy(), self.q[i].copy()
            pred = float(pu @ qi)
            if self.variant != "basic":
                pred += self.mu + self.bu[u] + self.bi[i]
            if self.variant == "temporal":
                drift = self._drift(u, times[j])
                pred += self.alpha[u] * drift
            error = ratings[j] - pred
            self.p[u] += lr * (error * qi - reg * pu)
            self.q[i] += lr * (error * pu - reg * qi)
            if self.variant != "basic":
                self.bu[u] += lr * (error - reg * self.bu[u])
                self.bi[i] += lr * (error - reg * self.bi[i])
            if self.variant == "temporal":
                self.alpha[u] += lr * (error * drift - reg * self.alpha[u])

    def _drift(self, users, timestamps):
        delta = np.asarray(timestamps, dtype=float) / 86400.0 - self.mean_day[users]
        # Koren's time-weighted signed deviation, scaled to years for stable
        # SGD on MovieLens. beta=0.4, a fixed modeling choice (not test tuned).
        return np.sign(delta) * (np.abs(delta) / 365.0) ** 0.4

    def _implicit_epoch(self, users, items, ratings, rng):
        """User-block SGD; accumulate item-history gradients once per user.

        During a user's block, y = |N(u)|^-1/2 sum_j x_j is held fixed. The
        accumulated gradient for x_j is then applied to all j in N(u).
        This avoids applying the same user history update for every rating.
        """
        lr, reg = self.learning_rate, self.regularization
        order = np.argsort(users, kind="stable")
        boundaries = np.searchsorted(users[order], np.arange(self.n_users + 1))
        for u in rng.permutation(self.n_users):
            block = order[boundaries[u]:boundaries[u + 1]]
            if not len(block):
                continue
            hist = self.history[u]
            normalizer = self.norm[u]
            implicit = normalizer * self.x[hist].sum(axis=0)
            grad_implicit = np.zeros(self.factors)
            for j in rng.permutation(block):
                i = int(items[j])
                pu, qi = self.p[u].copy(), self.q[i].copy()
                effective = pu + implicit
                error = ratings[j] - (self.mu + self.bu[u] + self.bi[i] + qi @ effective)
                self.p[u] += lr * (error * qi - reg * pu)
                self.q[i] += lr * (error * effective - reg * qi)
                self.bu[u] += lr * (error - reg * self.bu[u])
                self.bi[i] += lr * (error - reg * self.bi[i])
                grad_implicit += error * qi
            # Gradient of the block's summed errors w.r.t. every x_j.
            # Shrink x once per user block, matching the block objective.
            self.x[hist] += lr * (normalizer * grad_implicit - reg * self.x[hist])

    def predict(self, frame):
        if not hasattr(self, "p"):
            raise RuntimeError("Call fit before predict")
        u, i, _, t = self._arrays(frame)
        known_u = (u >= 0) & (u < self.n_users)
        known_i = (i >= 0) & (i < self.n_items)
        both = known_u & known_i
        out = np.full(len(frame), self.mu if self.variant != "basic" else 3.0)
        if self.variant != "basic":
            out[known_u] += self.bu[u[known_u]]
            out[known_i] += self.bi[i[known_i]]
        out[both] += np.einsum("ij,ij->i", self.p[u[both]], self.q[i[both]])
        if self.variant == "implicit":
            representations = np.zeros((self.n_users, self.factors))
            for user, hist in enumerate(self.history):
                if len(hist):
                    representations[user] = self.norm[user] * self.x[hist].sum(axis=0)
            out[both] += np.einsum("ij,ij->i", representations[u[both]], self.q[i[both]])
        if self.variant == "temporal":
            out[known_u] += self.alpha[u[known_u]] * self._drift(u[known_u], t[known_u])
        return np.clip(out, 1.0, 5.0)
