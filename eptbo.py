"""
Enhanced Painting Training Based Optimization (EPTBO)

Improved version of PTBO (Amin and Dehghani, 2025) with fixes for
three core gaps in the original algorithm:
  Gap 1: convergence trap (single attractor + greedy selection)
  Gap 2: blind walk (directionless Phase 2 perturbation)
  Gap 3: rigid schedule (static training coefficient)

Enhancements:
  1. Elite archive with multi-instructor exploration
  2. Diversity-driven adaptive training coefficient
  3. Differential mutation + Levy flight exploitation
  4. Simulated annealing style probabilistic acceptance
  5. Opposition-based re-diversification for stagnant candidates
  6. Linear population size reduction
"""

import numpy as np
from math import gamma, pi, sin


class EPTBO:
    def __init__(self, obj_func, dim, lb, ub, pop_size=30, max_fes=60000,
                 archive_size=5, F=0.5, beta=1.5, epsilon_frac=0.01, seed=None):
        self.f = obj_func
        self.dim = dim
        self.lb = np.full(dim, lb, dtype=float) if np.isscalar(lb) else np.asarray(lb, dtype=float)
        self.ub = np.full(dim, ub, dtype=float) if np.isscalar(ub) else np.asarray(ub, dtype=float)

        self.pop_size = pop_size
        self.n_min = max(4, pop_size // 2)
        self.max_fes = max_fes
        self.K = archive_size
        self.F = F
        self.beta = beta

        diagonal = np.linalg.norm(self.ub - self.lb)
        self.epsilon = epsilon_frac * diagonal

        self.rng = np.random.default_rng(seed)

        self.fe_count = 0
        self.X = None
        self.fitness = None
        self.archive = None
        self.archive_fit = None
        self.diversity_max = 0.0
        self.T0 = 1.0
        self.best_x = None
        self.best_f = np.inf
        self.history = []

    def _eval(self, x):
        if self.fe_count >= self.max_fes:
            return np.inf
        self.fe_count += 1
        return self.f(x)

    def _clip(self, x):
        return np.clip(x, self.lb, self.ub)

    def _initialize(self):
        # random starting population
        self.X = self.lb + self.rng.random((self.pop_size, self.dim)) * (self.ub - self.lb)
        self.fitness = np.array([self._eval(x) for x in self.X])

        # build elite archive from top K solutions
        order = np.argsort(self.fitness)
        self.archive = self.X[order[:self.K]].copy()
        self.archive_fit = self.fitness[order[:self.K]].copy()

        # initial diversity
        self.diversity_max = self._compute_diversity(self.X)

        # SA temperature from fitness spread
        f_range = float(self.fitness.max() - self.fitness.min())
        self.T0 = max(f_range / 10.0, 1e-8)

        # track best
        best_idx = int(np.argmin(self.fitness))
        self.best_x = self.X[best_idx].copy()
        self.best_f = float(self.fitness[best_idx])

    def _compute_diversity(self, X):
        # average distance from the centroid
        mean = X.mean(axis=0)
        return float(np.mean(np.sqrt(np.sum((X - mean) ** 2, axis=1))))

    def _levy(self, size):
        # Mantegna's algorithm for Levy flight
        num = gamma(1 + self.beta) * sin(pi * self.beta / 2)
        den = gamma((1 + self.beta) / 2) * self.beta * 2 ** ((self.beta - 1) / 2)
        sigma = (num / den) ** (1 / self.beta)
        u = self.rng.normal(0, sigma, size=size)
        v = self.rng.normal(0, 1, size=size)
        return u / (np.abs(v) ** (1 / self.beta))

    def _accept(self, f_new, f_old, temp):
        # SA-style probabilistic acceptance
        if f_new < f_old:
            return True
        if temp <= 0:
            return False
        delta = f_new - f_old
        prob = np.exp(-delta / temp)
        return self.rng.random() < prob

    def _update_archive(self, x_new, f_new):
        # replace worst archive member if new solution is better and diverse enough
        worst_idx = int(np.argmax(self.archive_fit))
        if f_new >= self.archive_fit[worst_idx]:
            return
        dists = np.linalg.norm(self.archive - x_new, axis=1)
        if dists.min() > self.epsilon:
            self.archive[worst_idx] = x_new.copy()
            self.archive_fit[worst_idx] = f_new

    def optimize(self):
        self._initialize()
        self.history.append((self.fe_count, self.best_f))

        while self.fe_count < self.max_fes:
            N = len(self.X)
            progress = self.fe_count / self.max_fes

            # adaptive parameters
            div_t = self._compute_diversity(self.X)
            self.diversity_max = max(self.diversity_max, div_t)
            div_ratio = div_t / self.diversity_max if self.diversity_max > 0 else 0.0
            temp_t = self.T0 * (1 - progress)

            improved_p1 = np.zeros(N, dtype=bool)
            improved_p2 = np.zeros(N, dtype=bool)

            # Phase 1: multi-instructor exploration
            for i in range(N):
                if self.fe_count >= self.max_fes:
                    break
                r_n = self.rng.normal(0, 1)
                TC = r_n * (1 - div_ratio)

                # pick random instructor from archive
                k = self.rng.integers(0, len(self.archive))
                I_k = self.archive[k]

                x_new = self.X[i] + TC * (I_k - self.X[i])
                x_new = self._clip(x_new)
                f_new = self._eval(x_new)

                if self._accept(f_new, self.fitness[i], temp_t):
                    self.X[i] = x_new
                    self.fitness[i] = f_new
                    improved_p1[i] = True

                self._update_archive(x_new, f_new)

            # Phase 2: differential + levy exploitation
            for i in range(N):
                if self.fe_count >= self.max_fes:
                    break
                if N < 3:
                    break
                idxs = [j for j in range(N) if j != i]
                r1, r2 = self.rng.choice(idxs, size=2, replace=False)

                diff = self.F * (self.X[r1] - self.X[r2])
                levy_step = self._levy(self.dim) * (self.X[i] - self.best_x) * progress

                x_new = self.X[i] + diff + levy_step
                x_new = self._clip(x_new)
                f_new = self._eval(x_new)

                if self._accept(f_new, self.fitness[i], temp_t):
                    self.X[i] = x_new
                    self.fitness[i] = f_new
                    improved_p2[i] = True

                self._update_archive(x_new, f_new)

            # opposition-based jump for stagnant individuals
            for i in range(N):
                if self.fe_count >= self.max_fes:
                    break
                if not improved_p1[i] and not improved_p2[i]:
                    x_opp = self.lb + self.ub - self.X[i]
                    f_opp = self._eval(x_opp)
                    if f_opp < self.fitness[i]:
                        self.X[i] = x_opp
                        self.fitness[i] = f_opp
                    self._update_archive(x_opp, f_opp)

            # reduce population size over time
            n_target = round(self.pop_size + (self.n_min - self.pop_size) * progress)
            n_target = max(self.n_min, n_target)
            if n_target < N:
                keep = np.argsort(self.fitness)[:n_target]
                self.X = self.X[keep]
                self.fitness = self.fitness[keep]

            # update global best
            best_idx = int(np.argmin(self.fitness))
            if self.fitness[best_idx] < self.best_f:
                self.best_f = float(self.fitness[best_idx])
                self.best_x = self.X[best_idx].copy()

            # also check archive
            arch_best_idx = int(np.argmin(self.archive_fit))
            if self.archive_fit[arch_best_idx] < self.best_f:
                self.best_f = float(self.archive_fit[arch_best_idx])
                self.best_x = self.archive[arch_best_idx].copy()

            self.history.append((self.fe_count, self.best_f))

        return self.best_x, self.best_f, self.history
