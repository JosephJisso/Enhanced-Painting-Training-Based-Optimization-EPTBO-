"""
algorithms/base_optimizer.py
Shared abstract base class — with fast batch evaluation support.
"""

import numpy as np


class BaseOptimizer:
    """Abstract base class for metaheuristic optimizers."""

    def __init__(self, obj_func, dim, lb, ub, max_fes=60000, seed=None):
        self.obj_func = obj_func
        self.dim = dim
        self.lb = np.full(dim, lb, dtype=float) if np.isscalar(lb) else np.asarray(lb, dtype=float)
        self.ub = np.full(dim, ub, dtype=float) if np.isscalar(ub) else np.asarray(ub, dtype=float)
        self.max_fes = max_fes
        self.rng = np.random.default_rng(seed)

        # tracking
        self.fes_count = 0
        self.best_x = None
        self.best_f = np.inf
        self.history = []  # list of (fes_count, best_f)

    # ── single evaluation ────────────────────────────────────────────────────

    def _evaluate(self, x):
        """Evaluate one solution, track FEs and best."""
        x = np.clip(x, self.lb, self.ub)
        val = float(self.obj_func(x))
        self.fes_count += 1
        if val < self.best_f:
            self.best_f = val
            self.best_x = x.copy()
            self.history.append((self.fes_count, self.best_f))
        return val

    # ── batch evaluation (faster init + population eval) ────────────────────

    def _evaluate_batch(self, X):
        """
        Evaluate a (N, dim) array. Always returns shape (N,).
        Solutions beyond the budget return inf.
        """
        X = np.clip(X, self.lb, self.ub)
        n_total   = len(X)
        remaining = self.budget_remaining()
        n_eval    = min(n_total, remaining)

        fits = np.full(n_total, np.inf)   # default: inf for budget-exceeded
        for i in range(n_eval):
            f = float(self.obj_func(X[i]))
            self.fes_count += 1
            fits[i] = f
            if f < self.best_f:
                self.best_f = f
                self.best_x = X[i].copy()
                self.history.append((self.fes_count, self.best_f))
        return fits


    # ── utilities ────────────────────────────────────────────────────────────

    def budget_remaining(self):
        return self.max_fes - self.fes_count

    def optimize(self):
        raise NotImplementedError("Subclass must implement optimize()")

    def reset(self, seed=None):
        self.fes_count = 0
        self.best_x = None
        self.best_f = np.inf
        self.history = []
        if seed is not None:
            self.rng = np.random.default_rng(seed)
