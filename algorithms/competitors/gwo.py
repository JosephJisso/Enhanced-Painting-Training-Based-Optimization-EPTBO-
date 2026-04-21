"""
Grey Wolf Optimizer (GWO)
Mirjalili et al. (2014), Adv. Eng. Software, 69, 46-61.
"""

import numpy as np
from algorithms.base_optimizer import BaseOptimizer


class GWO(BaseOptimizer):
    def __init__(self, obj_func, dim, lb, ub, pop_size=50,
                 max_fes=60000, seed=None, **kwargs):
        super().__init__(obj_func, dim, lb, ub, max_fes=max_fes, seed=seed)
        self.pop_size = pop_size

    def optimize(self):
        N = self.pop_size

        X = self.lb + self.rng.random((N, self.dim)) * (self.ub - self.lb)
        fitness = np.array([self._evaluate(x) for x in X])

        # find alpha, beta, delta
        sorted_idx = np.argsort(fitness)
        alpha_x, alpha_f = X[sorted_idx[0]].copy(), float(fitness[sorted_idx[0]])
        beta_x, beta_f = X[sorted_idx[1]].copy(), float(fitness[sorted_idx[1]])
        delta_x, delta_f = X[sorted_idx[2]].copy(), float(fitness[sorted_idx[2]])

        while self.budget_remaining() > 0:
            a = 2 - 2 * (self.fes_count / self.max_fes)

            for i in range(N):
                if self.budget_remaining() <= 0:
                    break

                A1 = 2 * a * self.rng.random(self.dim) - a
                C1 = 2 * self.rng.random(self.dim)
                D_alpha = np.abs(C1 * alpha_x - X[i])
                X1 = alpha_x - A1 * D_alpha

                A2 = 2 * a * self.rng.random(self.dim) - a
                C2 = 2 * self.rng.random(self.dim)
                D_beta = np.abs(C2 * beta_x - X[i])
                X2 = beta_x - A2 * D_beta

                A3 = 2 * a * self.rng.random(self.dim) - a
                C3 = 2 * self.rng.random(self.dim)
                D_delta = np.abs(C3 * delta_x - X[i])
                X3 = delta_x - A3 * D_delta

                X[i] = np.clip((X1 + X2 + X3) / 3, self.lb, self.ub)
                fitness[i] = self._evaluate(X[i])

                if fitness[i] < alpha_f:
                    delta_x, delta_f = beta_x.copy(), beta_f
                    beta_x, beta_f = alpha_x.copy(), alpha_f
                    alpha_x, alpha_f = X[i].copy(), float(fitness[i])
                elif fitness[i] < beta_f:
                    delta_x, delta_f = beta_x.copy(), beta_f
                    beta_x, beta_f = X[i].copy(), float(fitness[i])
                elif fitness[i] < delta_f:
                    delta_x, delta_f = X[i].copy(), float(fitness[i])

        return self.best_x, self.best_f, self.history
