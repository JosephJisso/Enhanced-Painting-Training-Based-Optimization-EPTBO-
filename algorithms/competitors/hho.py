"""
Harris Hawks Optimization (HHO)
Heidari et al. (2019), Future Gen. Comp. Systems, 97, 849-872.
"""

import numpy as np
from math import gamma
from algorithms.base_optimizer import BaseOptimizer


class HHO(BaseOptimizer):
    def __init__(self, obj_func, dim, lb, ub, pop_size=50,
                 max_fes=60000, seed=None, **kwargs):
        super().__init__(obj_func, dim, lb, ub, max_fes=max_fes, seed=seed)
        self.pop_size = pop_size

    def _levy_flight(self):
        beta = 1.5
        num = gamma(1 + beta) * np.sin(np.pi * beta / 2)
        den = gamma((1 + beta) / 2) * beta * (2 ** ((beta - 1) / 2))
        sigma = (num / den) ** (1 / beta)
        u = self.rng.normal(0, sigma, self.dim)
        v = self.rng.normal(0, 1, self.dim)
        return u / (np.abs(v) ** (1 / beta))

    def optimize(self):
        N = self.pop_size

        X = self.lb + self.rng.random((N, self.dim)) * (self.ub - self.lb)
        fitness = np.array([self._evaluate(x) for x in X])

        while self.budget_remaining() > 0:
            for i in range(N):
                if self.budget_remaining() <= 0:
                    break

                E0 = 2 * self.rng.random() - 1
                E = 2 * E0 * (1 - self.fes_count / self.max_fes)
                J = 2 * (1 - self.rng.random())
                q = self.rng.random()
                r = self.rng.random()

                if abs(E) >= 1:
                    # Exploration
                    if q >= 0.5:
                        rand_idx = self.rng.integers(0, N)
                        x_new = X[rand_idx] - self.rng.random(self.dim) * np.abs(
                            X[rand_idx] - 2 * self.rng.random(self.dim) * X[i])
                    else:
                        X_m = X.mean(axis=0)
                        x_new = (self.best_x - X_m -
                                 self.rng.random(self.dim) * (
                                     self.lb + self.rng.random(self.dim) * (self.ub - self.lb)))

                    x_new = np.clip(x_new, self.lb, self.ub)
                    f_new = self._evaluate(x_new)
                    if f_new < fitness[i]:
                        X[i] = x_new
                        fitness[i] = f_new
                else:
                    # Exploitation — 4 sub-strategies
                    if r >= 0.5 and abs(E) >= 0.5:
                        # soft besiege
                        x_new = np.clip(self.best_x - E * np.abs(J * self.best_x - X[i]),
                                        self.lb, self.ub)
                        f_new = self._evaluate(x_new)
                        if f_new < fitness[i]:
                            X[i] = x_new
                            fitness[i] = f_new

                    elif r >= 0.5 and abs(E) < 0.5:
                        # hard besiege
                        x_new = np.clip(self.best_x - E * np.abs(self.best_x - X[i]),
                                        self.lb, self.ub)
                        f_new = self._evaluate(x_new)
                        if f_new < fitness[i]:
                            X[i] = x_new
                            fitness[i] = f_new

                    elif r < 0.5 and abs(E) >= 0.5:
                        # soft besiege + rapid dives (Levy)
                        Y = np.clip(self.best_x - E * np.abs(J * self.best_x - X[i]),
                                    self.lb, self.ub)
                        f_Y = self._evaluate(Y)
                        if self.budget_remaining() <= 0:
                            if f_Y < fitness[i]:
                                X[i] = Y
                                fitness[i] = f_Y
                            break

                        if f_Y < fitness[i]:
                            X[i] = Y
                            fitness[i] = f_Y
                        else:
                            Z = np.clip(Y + self.rng.random(self.dim) * self._levy_flight(),
                                        self.lb, self.ub)
                            f_Z = self._evaluate(Z)
                            if f_Z < fitness[i]:
                                X[i] = Z
                                fitness[i] = f_Z
                    else:
                        # hard besiege + rapid dives (Levy)
                        X_m = X.mean(axis=0)
                        Y = np.clip(self.best_x - E * np.abs(J * self.best_x - X_m),
                                    self.lb, self.ub)
                        f_Y = self._evaluate(Y)
                        if self.budget_remaining() <= 0:
                            if f_Y < fitness[i]:
                                X[i] = Y
                                fitness[i] = f_Y
                            break

                        if f_Y < fitness[i]:
                            X[i] = Y
                            fitness[i] = f_Y
                        else:
                            Z = np.clip(Y + self.rng.random(self.dim) * self._levy_flight(),
                                        self.lb, self.ub)
                            f_Z = self._evaluate(Z)
                            if f_Z < fitness[i]:
                                X[i] = Z
                                fitness[i] = f_Z

        return self.best_x, self.best_f, self.history
