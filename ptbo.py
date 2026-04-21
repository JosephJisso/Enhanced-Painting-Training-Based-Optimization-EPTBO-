"""
Original Painting Training Based Optimization (PTBO)
Based on Amin and Dehghani (2025), ETASR Vol. 15(2).
"""

import numpy as np


class PTBO:
    def __init__(self, obj_func, dim, lb, ub, pop_size=30, max_fes=60000, seed=None):
        self.f = obj_func
        self.dim = dim
        self.lb = np.full(dim, lb, dtype=float) if np.isscalar(lb) else np.asarray(lb, dtype=float)
        self.ub = np.full(dim, ub, dtype=float) if np.isscalar(ub) else np.asarray(ub, dtype=float)
        self.pop_size = pop_size
        self.max_fes = max_fes
        self.rng = np.random.default_rng(seed)
        self.fe_count = 0
        self.best_x = None
        self.best_f = np.inf
        self.history = []

    def _eval(self, x):
        # count each function call
        if self.fe_count >= self.max_fes:
            return np.inf
        self.fe_count += 1
        return self.f(x)

    def _clip(self, x):
        return np.clip(x, self.lb, self.ub)

    def optimize(self):
        N = self.pop_size

        # random initialization
        X = self.lb + self.rng.random((N, self.dim)) * (self.ub - self.lb)
        fitness = np.array([self._eval(x) for x in X])

        # find initial best
        best_idx = int(np.argmin(fitness))
        self.best_x = X[best_idx].copy()
        self.best_f = float(fitness[best_idx])
        self.history.append((self.fe_count, self.best_f))

        while self.fe_count < self.max_fes:
            progress = self.fe_count / self.max_fes

            # instructor is the current best
            I = self.best_x.copy()

            # Phase 1: learning from instructor
            for i in range(N):
                if self.fe_count >= self.max_fes:
                    break
                r = self.rng.normal(0, 1)
                TC = r * progress
                x_new = X[i] + TC * (I - X[i])
                x_new = self._clip(x_new)
                f_new = self._eval(x_new)
                if f_new < fitness[i]:
                    X[i] = x_new
                    fitness[i] = f_new

            # Phase 2: self practice
            for i in range(N):
                if self.fe_count >= self.max_fes:
                    break
                r = self.rng.random()
                x_new = X[i] + (1 - 2 * r) * progress
                x_new = self._clip(x_new)
                f_new = self._eval(x_new)
                if f_new < fitness[i]:
                    X[i] = x_new
                    fitness[i] = f_new

            # update global best
            best_idx = int(np.argmin(fitness))
            if fitness[best_idx] < self.best_f:
                self.best_f = float(fitness[best_idx])
                self.best_x = X[best_idx].copy()

            self.history.append((self.fe_count, self.best_f))

        return self.best_x, self.best_f, self.history
