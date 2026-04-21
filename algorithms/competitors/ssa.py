"""
Salp Swarm Algorithm (SSA)
Mirjalili et al. (2017), Adv. Eng. Software, 114, 163-191.
"""

import numpy as np
from algorithms.base_optimizer import BaseOptimizer


class SSA(BaseOptimizer):
    def __init__(self, obj_func, dim, lb, ub, pop_size=50,
                 max_fes=60000, seed=None, **kwargs):
        super().__init__(obj_func, dim, lb, ub, max_fes=max_fes, seed=seed)
        self.pop_size = pop_size

    def optimize(self):
        N = self.pop_size
        max_iter = max(1, self.max_fes // N)

        X = self.lb + self.rng.random((N, self.dim)) * (self.ub - self.lb)
        fitness = np.array([self._evaluate(x) for x in X])

        it = 0
        while self.budget_remaining() > 0:
            it += 1
            c1 = 2 * np.exp(-(4 * it / max_iter) ** 2)

            # sort population
            sorted_idx = np.argsort(fitness)
            X = X[sorted_idx]
            fitness = fitness[sorted_idx]
            food = X[0].copy()  # best = food source

            half = N // 2

            # leaders (first half)
            for i in range(half):
                if self.budget_remaining() <= 0:
                    break
                r1 = self.rng.random(self.dim)
                r2 = self.rng.random(self.dim)

                mask = r2 >= 0.5
                x_new = np.where(
                    mask,
                    food + c1 * ((self.ub - self.lb) * r1 + self.lb),
                    food - c1 * ((self.ub - self.lb) * r1 + self.lb)
                )
                X[i] = np.clip(x_new, self.lb, self.ub)
                fitness[i] = self._evaluate(X[i])

            # followers (second half)
            for i in range(half, N):
                if self.budget_remaining() <= 0:
                    break
                X[i] = np.clip(0.5 * (X[i] + X[i - 1]), self.lb, self.ub)
                fitness[i] = self._evaluate(X[i])

        return self.best_x, self.best_f, self.history
