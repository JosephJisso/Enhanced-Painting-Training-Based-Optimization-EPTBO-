"""
Whale Optimization Algorithm (WOA)
Mirjalili & Lewis (2016), Adv. Eng. Software, 95, 51-67.
"""

import numpy as np
from algorithms.base_optimizer import BaseOptimizer


class WOA(BaseOptimizer):
    def __init__(self, obj_func, dim, lb, ub, pop_size=50,
                 max_fes=60000, seed=None, **kwargs):
        super().__init__(obj_func, dim, lb, ub, max_fes=max_fes, seed=seed)
        self.pop_size = pop_size
        self.b = 1  # spiral shape constant

    def optimize(self):
        N = self.pop_size

        X = self.lb + self.rng.random((N, self.dim)) * (self.ub - self.lb)
        fitness = np.array([self._evaluate(x) for x in X])

        while self.budget_remaining() > 0:
            a = 2 - 2 * (self.fes_count / self.max_fes)

            for i in range(N):
                if self.budget_remaining() <= 0:
                    break

                p = self.rng.random()
                l_param = self.rng.uniform(-1, 1)

                if p < 0.5:
                    A = 2 * a * self.rng.random(self.dim) - a
                    C = 2 * self.rng.random(self.dim)

                    if np.linalg.norm(A) < 1:
                        # shrinking encircling (exploitation)
                        D = np.abs(C * self.best_x - X[i])
                        X[i] = np.clip(self.best_x - A * D, self.lb, self.ub)
                    else:
                        # random search (exploration)
                        rand_idx = self.rng.integers(0, N)
                        D = np.abs(C * X[rand_idx] - X[i])
                        X[i] = np.clip(X[rand_idx] - A * D, self.lb, self.ub)
                else:
                    # bubble-net spiral
                    D = np.abs(self.best_x - X[i])
                    X[i] = np.clip(
                        D * np.exp(self.b * l_param) * np.cos(2 * np.pi * l_param) + self.best_x,
                        self.lb, self.ub
                    )

                fitness[i] = self._evaluate(X[i])

        return self.best_x, self.best_f, self.history
