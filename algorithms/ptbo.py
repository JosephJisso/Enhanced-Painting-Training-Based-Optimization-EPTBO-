"""
Original Painting Training Based Optimization (PTBO)
Vectorized: position updates computed for all N individuals at once
using numpy array arithmetic, eliminating the inner Python loop.
"""

import numpy as np
from algorithms.base_optimizer import BaseOptimizer


class PTBO(BaseOptimizer):
    def __init__(self, obj_func, dim, lb, ub, pop_size=50,
                 max_fes=60000, seed=None, **kwargs):
        super().__init__(obj_func, dim, lb, ub, max_fes=max_fes, seed=seed)
        self.N = pop_size

    def optimize(self):
        N = self.N
        dim = self.dim

        # ── Initialise population ────────────────────────────────────────────
        X = self.lb + self.rng.random((N, dim)) * (self.ub - self.lb)
        fitness = self._evaluate_batch(X)

        while self.budget_remaining() > 0:
            progress = self.fes_count / self.max_fes
            I = self.best_x  # instructor = global best

            # ── Phase 1: learning (vectorised) ───────────────────────────────
            # Compute ALL candidate positions at once
            r = self.rng.normal(0, 1, size=(N, 1))   # (N, 1) broadcast
            TC = r * progress                          # (N, 1)
            X_new = X + TC * (I - X)                  # (N, dim) — one numpy op
            X_new = np.clip(X_new, self.lb, self.ub)

            # Evaluate only as many as the budget allows
            f_new = self._evaluate_batch(X_new)

            # Greedy selection (vectorised)
            improved = f_new < fitness
            X[improved]       = X_new[improved]
            fitness[improved] = f_new[improved]

            if self.budget_remaining() <= 0:
                break

            # ── Phase 2: self-practice (vectorised) ──────────────────────────
            r2 = self.rng.random(size=(N, 1))
            X_new2 = X + (1 - 2 * r2) * progress     # (N, dim) — one numpy op
            X_new2 = np.clip(X_new2, self.lb, self.ub)

            f_new2 = self._evaluate_batch(X_new2)

            improved2 = f_new2 < fitness
            X[improved2]       = X_new2[improved2]
            fitness[improved2] = f_new2[improved2]

        return self.best_x, self.best_f, self.history
