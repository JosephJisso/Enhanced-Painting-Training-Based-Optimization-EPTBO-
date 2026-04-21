"""
Artificial Rabbit Optimization (ARO)
Wang et al. (2022), Engineering Applications of AI, 114, 105082.
"""

import numpy as np
from algorithms.base_optimizer import BaseOptimizer


class ARO(BaseOptimizer):
    def __init__(self, obj_func, dim, lb, ub, pop_size=50,
                 max_fes=60000, seed=None, **kwargs):
        super().__init__(obj_func, dim, lb, ub, max_fes=max_fes, seed=seed)
        self.pop_size = pop_size

    def optimize(self):
        N = self.pop_size
        D = self.dim

        X = self.lb + self.rng.random((N, D)) * (self.ub - self.lb)
        fitness = np.array([self._evaluate(x) for x in X])

        while self.budget_remaining() > 0:
            progress = self.fes_count / self.max_fes

            for i in range(N):
                if self.budget_remaining() <= 0:
                    break

                # number of dimensions to modify
                L_val = D * (np.e ** (-progress))
                L = max(1, int(round(L_val)))

                theta = self.rng.uniform(0, 2 * np.pi)
                r1 = self.rng.random()
                r2 = self.rng.random()

                if r1 < 0.5:
                    # Phase 1 — Random hiding (exploration)
                    j = self.rng.integers(0, N)
                    while j == i:
                        j = self.rng.integers(0, N)

                    x_new = X[i].copy()
                    # select L random dimensions
                    dims = self.rng.choice(D, size=min(L, D), replace=False)
                    for idx, d in enumerate(dims):
                        if idx < L // 2:
                            x_new[d] = X[i][d] + np.sin(theta) * r2 * (X[j][d] - X[i][d])
                        else:
                            x_new[d] = X[i][d] + np.cos(theta) * r2 * (X[j][d] - X[i][d])

                    x_new = np.clip(x_new, self.lb, self.ub)
                    f_new = self._evaluate(x_new)
                    if f_new < fitness[i]:
                        X[i] = x_new
                        fitness[i] = f_new
                else:
                    # Phase 2 — Detour foraging (exploitation)
                    g = np.exp(-0.5 + progress * 0.5)
                    r3 = self.rng.random()

                    x_new = X[i] + g * r3 * (self.best_x - X[i])
                    x_new = np.clip(x_new, self.lb, self.ub)
                    f_new = self._evaluate(x_new)
                    if f_new < fitness[i]:
                        X[i] = x_new
                        fitness[i] = f_new

        return self.best_x, self.best_f, self.history
