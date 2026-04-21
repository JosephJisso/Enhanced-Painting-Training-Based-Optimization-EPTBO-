"""
Moth-Flame Optimization (MFO)
Mirjalili (2015), KBS, 89, 228-249.
"""

import numpy as np
from algorithms.base_optimizer import BaseOptimizer


class MFO(BaseOptimizer):
    def __init__(self, obj_func, dim, lb, ub, pop_size=50,
                 max_fes=60000, seed=None, **kwargs):
        super().__init__(obj_func, dim, lb, ub, max_fes=max_fes, seed=seed)
        self.pop_size = pop_size
        self.b = 1  # spiral shape constant

    def optimize(self):
        N = self.pop_size
        max_iter = max(1, self.max_fes // N)

        X = self.lb + self.rng.random((N, self.dim)) * (self.ub - self.lb)
        fitness = np.array([self._evaluate(x) for x in X])

        # sort to get flames
        sorted_idx = np.argsort(fitness)
        flames = X[sorted_idx].copy()
        flames_f = fitness[sorted_idx].copy()

        it = 0
        while self.budget_remaining() > 0:
            it += 1

            # number of flames decreases over time
            n_flames = round(N - it * (N - 1) / max_iter)
            n_flames = max(1, min(n_flames, N))

            for i in range(N):
                if self.budget_remaining() <= 0:
                    break

                flame_idx = min(i, n_flames - 1)
                flame = flames[flame_idx]

                D = np.abs(flame - X[i])
                t_param = self.rng.uniform(-1, 1, self.dim)

                X[i] = np.clip(
                    D * np.exp(self.b * t_param) * np.cos(2 * np.pi * t_param) + flame,
                    self.lb, self.ub
                )
                fitness[i] = self._evaluate(X[i])

            # merge moths and flames, keep best N
            all_X = np.vstack([flames, X])
            all_f = np.concatenate([flames_f, fitness])
            sorted_idx = np.argsort(all_f)[:N]
            flames = all_X[sorted_idx].copy()
            flames_f = all_f[sorted_idx].copy()

        return self.best_x, self.best_f, self.history
