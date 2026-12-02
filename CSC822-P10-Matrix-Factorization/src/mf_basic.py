"""Plain matrix factorization: Equations 1 and 2 of Koren et al. (2009).

Member 1 owns this module. Fit uses observed training ratings, regularized
stochastic gradient descent, and early stopping on validation RMSE.
Run independently: python -m src.mf_basic
"""

import argparse
import copy
import numpy as np
from src.metrics import calculate_rmse
from src.fast_kernels import basic_sgd


class BasicMF:
    factor_scale = 0.1

    def __init__(self, factors=20, learning_rate=0.005, regularization=0.05,
                 max_epochs=200, patience=30, seed=42):
        if factors < 1 or max_epochs < 1 or patience < 1:
            raise ValueError("factors, max_epochs, and patience must be positive")
        if learning_rate <= 0 or regularization < 0:
            raise ValueError("Invalid learning rate or regularization")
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

    def _initialize(self, train, users, items, ratings, timestamps, rng):
        self.n_users = int(users.max()) + 1
        self.n_items = int(items.max()) + 1
        self.mu = float(ratings.mean())
        self.p = rng.normal(0, self.factor_scale, (self.n_users, self.factors))
        self.q = rng.normal(0, self.factor_scale, (self.n_items, self.factors))

    def _parameters(self):
        return ("p", "q")

    def fit(self, train, validation):
        if len(train) == 0 or len(validation) == 0:
            raise ValueError("Training and validation must be nonempty")
        users, items, ratings, timestamps = self._arrays(train)
        if min(users.min(), items.min()) < 0 or not np.all(np.isfinite(ratings)):
            raise ValueError("Invalid training IDs or ratings")
        rng = np.random.default_rng(self.seed)
        self._initialize(train, users, items, ratings, timestamps, rng)
        best, stale = float("inf"), 0
        progress_every = int(getattr(self, "progress_every", 0))
        self.history_rmse = []
        self.history_train_rmse = []
        for epoch in range(self.max_epochs):
            self._epoch(users, items, ratings, timestamps, rng)
            train_score = calculate_rmse(train["rating"], self.predict(train))
            score = calculate_rmse(validation["rating"], self.predict(validation))
            self.history_train_rmse.append(train_score)
            self.history_rmse.append(score)
            if score < best - 1e-8:
                best, stale = score, 0
                checkpoint = {key: copy.deepcopy(getattr(self, key))
                              for key in self._parameters()}
                self.best_epoch = epoch + 1
            else:
                stale += 1
            if progress_every > 0 and (epoch == 0 or
                    (epoch + 1) % progress_every == 0 or
                    stale >= self.patience or epoch + 1 == self.max_epochs):
                print(f"    epoch {epoch + 1:3d}/{self.max_epochs} | "
                      f"train RMSE {train_score:.5f} | "
                      f"val RMSE {score:.5f} | "
                      f"best {best:.5f} (epoch {self.best_epoch})",
                      flush=True)
            if stale >= self.patience:
                if progress_every > 0:
                    print(f"    early stop: {stale} epochs without validation improvement",
                          flush=True)
                break
        for key, value in checkpoint.items():
            setattr(self, key, value)
        self.best_val_rmse = best
        return self

    def _epoch(self, users, items, ratings, timestamps, rng):
        # Same SGD and shuffled order; the numerical loop is JIT compiled.
        basic_sgd(rng.permutation(len(ratings)), users, items, ratings,
                  self.p, self.q, self.learning_rate, self.regularization)

    def _raw_predictions(self, users, items, timestamps):
        known_u = (users >= 0) & (users < self.n_users)
        known_i = (items >= 0) & (items < self.n_items)
        both = known_u & known_i
        prediction = np.full(len(users), 3.0)
        prediction[both] = np.einsum("ij,ij->i", self.p[users[both]], self.q[items[both]])
        return prediction

    def predict(self, frame):
        if not hasattr(self, "p"):
            raise RuntimeError("Call fit before predict")
        users, items, _, timestamps = self._arrays(frame)
        return np.clip(self._raw_predictions(users, items, timestamps), 1.0, 5.0)


def run_model(cls):
    """Per-member CLI; defaults to validation only to preserve the test set."""
    from src.data_loader import prepare_data
    parser = argparse.ArgumentParser(description=cls.__doc__)
    parser.add_argument("--factors", type=int, default=20)
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--learning-rate", type=float, default=0.005)
    parser.add_argument("--regularization", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42, help="Model initialization seed")
    parser.add_argument("--split-seed", type=int, default=42,
                        help="Keep validation split fixed across model seeds")
    parser.add_argument("--final-test", action="store_true",
                        help="Blocked here; use experiments.final_evaluation after selection")
    parser.add_argument("--test", dest="final_test", action="store_true",
                        help=argparse.SUPPRESS)  # Backward-compatible alias
    args = parser.parse_args()
    if args.final_test:
        parser.error("The held-out test must be evaluated only after validation selection. "
                     "Run python -m experiments.final_evaluation with saved checkpoints.")
    train, validation, _ = prepare_data(seed=args.split_seed, fold=1)
    model = cls(factors=args.factors, max_epochs=args.max_epochs,
                patience=args.patience, learning_rate=args.learning_rate,
                regularization=args.regularization, seed=args.seed).fit(train, validation)
    print(f"{cls.__name__}: factors={model.factors}, best epoch={model.best_epoch}, "
          f"validation RMSE={model.best_val_rmse:.4f}")


if __name__ == "__main__":
    run_model(BasicMF)
