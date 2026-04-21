"""
Dung Beetle Optimizer (DBO)
Xue & Shen (2023), J. Supercomputing, 79, 7274-7315.
"""

import numpy as np
from algorithms.base_optimizer import BaseOptimizer


class DBO(BaseOptimizer):
    def __init__(self, obj_func, dim, lb, ub, pop_size=50,
                 max_fes=60000, seed=None, **kwargs):
        super().__init__(obj_func, dim, lb, ub, max_fes=max_fes, seed=seed)
        self.pop_size = pop_size

    def optimize(self):
        N = self.pop_size
        D = self.dim

        X = self.lb + self.rng.random((N, D)) * (self.ub - self.lb)
        fitness = np.array([self._evaluate(x) for x in X])
        X_prev = X.copy()  # previous positions for ball rollers

        # group boundaries
        n1 = max(1, int(0.2 * N))     # ball-rolling (20%)
        n2 = max(1, int(0.2 * N))     # brood balls  (20%)
        n3 = max(1, int(0.3 * N))     # small dung   (30%)
        # thieves: rest               # thieves      (30%)

        while self.budget_remaining() > 0:
            sorted_idx = np.argsort(fitness)
            best_x = X[sorted_idx[0]].copy()
            worst_x = X[sorted_idx[-1]].copy()

            # local bounds for brood balls
            Lb = X.min(axis=0)
            Ub = X.max(axis=0)

            # ── Group 1: Ball-rolling beetles (navigation) ──
            for i in range(0, n1):
                if self.budget_remaining() <= 0:
                    break
                alpha = self.rng.uniform(0, np.pi)
                # avoid tan(pi/2)
                while abs(alpha - np.pi / 2) < 0.01:
                    alpha = self.rng.uniform(0, np.pi)
                k = np.tan(alpha)

                delta_x = X[i] - X_prev[i]

                # obstacle check based on improvement
                if fitness[i] <= np.median(fitness):
                    x_new = X[i] + 0.1 * k * delta_x
                else:
                    x_new = X[i] + 0.1 * abs(k) * (-delta_x)

                x_new = np.clip(x_new, self.lb, self.ub)
                f_new = self._evaluate(x_new)
                X_prev[i] = X[i].copy()
                if f_new < fitness[i]:
                    X[i] = x_new
                    fitness[i] = f_new

            # ── Group 2: Brood balls (perturbation) ──
            for i in range(n1, n1 + n2):
                if self.budget_remaining() <= 0:
                    break
                r1 = self.rng.random(D)
                r2 = self.rng.random(D)
                x_new = best_x + r1 * (X[i] - Lb) + r2 * (X[i] - Ub)
                x_new = np.clip(x_new, self.lb, self.ub)
                f_new = self._evaluate(x_new)
                if f_new < fitness[i]:
                    X[i] = x_new
                    fitness[i] = f_new

            # ── Group 3: Small dung beetles (foraging) ──
            for i in range(n1 + n2, n1 + n2 + n3):
                if self.budget_remaining() <= 0:
                    break
                r3 = self.rng.random(D)
                r4 = self.rng.random(D)
                x_new = X[i] + r3 * (X[i] - worst_x) + r4 * (X[i] - best_x)
                x_new = np.clip(x_new, self.lb, self.ub)
                f_new = self._evaluate(x_new)
                if f_new < fitness[i]:
                    X[i] = x_new
                    fitness[i] = f_new

            # ── Group 4: Thieves (stealing from best) ──
            for i in range(n1 + n2 + n3, N):
                if self.budget_remaining() <= 0:
                    break
                r5 = self.rng.random(D)
                St = 0.2  # step size factor
                x_new = best_x + r5 * (
                    np.abs(X[i] - best_x) + np.abs(X[i] - worst_x)) * St
                x_new = np.clip(x_new, self.lb, self.ub)
                f_new = self._evaluate(x_new)
                if f_new < fitness[i]:
                    X[i] = x_new
                    fitness[i] = f_new

        return self.best_x, self.best_f, self.history
