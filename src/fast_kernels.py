"""Compiled numerical loops for the project's original SGD equations.

Only computational execution is optimized. The prediction equations,
regularization, user-block order, and per-rating update semantics are unchanged.
Numba compiles on first use, so the first epoch has a one-time startup cost.
"""

import numpy as np
from numba import njit


@njit(cache=True)
def basic_sgd(order, users, items, ratings, p, q, lr, reg):
    for j in order:
        u, i = users[j], items[j]
        prediction = 0.0
        for k in range(p.shape[1]):
            prediction += p[u, k] * q[i, k]
        err = ratings[j] - prediction
        for k in range(p.shape[1]):
            pu, qi = p[u, k], q[i, k]
            p[u, k] = pu + lr * (err * qi - reg * pu)
            q[i, k] = qi + lr * (err * pu - reg * qi)


@njit(cache=True)
def bias_sgd(order, users, items, ratings, p, q, bu, bi, mu, lr, reg):
    for j in order:
        u, i = users[j], items[j]
        prediction = mu + bu[u] + bi[i]
        for k in range(p.shape[1]):
            prediction += p[u, k] * q[i, k]
        err = ratings[j] - prediction
        for k in range(p.shape[1]):
            pu, qi = p[u, k], q[i, k]
            p[u, k] = pu + lr * (err * qi - reg * pu)
            q[i, k] = qi + lr * (err * pu - reg * qi)
        bu[u] += lr * (err - reg * bu[u])
        bi[i] += lr * (err - reg * bi[i])


@njit(cache=True)
def temporal_sgd(order, users, items, ratings, drift, p, q, bu, bi,
                 alpha, mu, lr, reg):
    for j in order:
        u, i = users[j], items[j]
        dev = drift[j]
        prediction = mu + bu[u] + bi[i] + alpha[u] * dev
        for k in range(p.shape[1]):
            prediction += p[u, k] * q[i, k]
        err = ratings[j] - prediction
        for k in range(p.shape[1]):
            pu, qi = p[u, k], q[i, k]
            p[u, k] = pu + lr * (err * qi - reg * pu)
            q[i, k] = qi + lr * (err * pu - reg * qi)
        bu[u] += lr * (err - reg * bu[u])
        bi[i] += lr * (err - reg * bi[i])
        alpha[u] += lr * (err * dev - reg * alpha[u])


@njit(cache=True)
def implicit_user_block_sgd(block_users, block_ptr, rating_order, users,
                             items, ratings, history_ptr, history_items,
                             norms, p, q, bu, bi, x, mu, lr, reg,
                             delayed=False):
    """Exact per-rating SVD++ SGD with lazy application of common x updates.

    While processing one user's consecutive ratings, each implicit x_j receives
    the same additive update and L2 shrinkage. Composing these operations is
    algebraically identical to writing all x_j after each rating. This avoids
    O(number_of_ratings * history_length * factors) repeated memory writes.

    The ``delayed`` option intentionally reproduces the original approximation
    for the controlled ablation, and is NOT the recommended optimizer.
    """
    factors = p.shape[1]
    c = 1.0 - lr * reg
    for b in range(len(block_users)):
        u = block_users[b]
        a, z = block_ptr[b], block_ptr[b + 1]
        if a == z:
            continue
        hs, he = history_ptr[u], history_ptr[u + 1]
        normalizer = norms[u]
        implicit = np.zeros(factors)
        offset = np.zeros(factors)
        old_q = np.empty(factors)
        effective = np.empty(factors)
        grad_sum = np.zeros(factors)
        for h in range(hs, he):
            item = history_items[h]
            for k in range(factors):
                implicit[k] += normalizer * x[item, k]
        scale = 1.0
        for pos in range(a, z):
            j = rating_order[pos]
            i = items[j]
            prediction = mu + bu[u] + bi[i]
            for k in range(factors):
                old_q[k] = q[i, k]
                effective[k] = p[u, k] + implicit[k]
                prediction += old_q[k] * effective[k]
            err = ratings[j] - prediction
            for k in range(factors):
                pu = p[u, k]
                qi = old_q[k]
                p[u, k] = pu + lr * (err * qi - reg * pu)
                q[i, k] = qi + lr * (err * effective[k] - reg * qi)
            bu[u] += lr * (err - reg * bu[u])
            bi[i] += lr * (err - reg * bi[i])
            if delayed:
                for k in range(factors):
                    grad_sum[k] += err * old_q[k]
            else:
                # x_j(t+1) = c*x_j(t) + lr*norm*err*q_old for every j in N(u)
                # The effective implicit term is updated immediately.
                scale *= c
                for k in range(factors):
                    offset[k] = c * offset[k] + lr * normalizer * err * old_q[k]
                    implicit[k] = c * implicit[k] + lr * err * old_q[k]
        if delayed:
            for h in range(hs, he):
                item = history_items[h]
                for k in range(factors):
                    x[item, k] += lr * (normalizer * grad_sum[k] - reg * x[item, k])
        else:
            # Execute accumulated updates once per user's block. Identical
            # mathematical per-rating parameter trajectory for this user.
            for h in range(hs, he):
                item = history_items[h]
                for k in range(factors):
                    x[item, k] = scale * x[item, k] + offset[k]


@njit(cache=True)
def implicit_user_representations(history_ptr, history_items, norms, x):
    n_users = len(norms)
    out = np.zeros((n_users, x.shape[1]))
    for u in range(n_users):
        for h in range(history_ptr[u], history_ptr[u + 1]):
            for k in range(x.shape[1]):
                out[u, k] += norms[u] * x[history_items[h], k]
    return out
