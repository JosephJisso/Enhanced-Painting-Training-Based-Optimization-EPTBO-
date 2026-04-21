"""
Enhanced Painting Training Based Optimization (EPTBO) — Vectorized

All N-individual inner loops replaced with numpy array operations.
Per-function evaluation overhead reduced by ~N times on position updates.

Enhancements over PTBO:
  1. Elite archive with multi-instructor exploration
  2. Diversity-driven adaptive training coefficient
  3. Differential mutation + Levy flight exploitation
  4. Simulated annealing probabilistic acceptance
  5. Opposition-based re-diversification for stagnant agents
  6. Linear population size reduction
"""

import numpy as np
from math import gamma, pi, sin
from algorithms.base_optimizer import BaseOptimizer


class EPTBO(BaseOptimizer):
    def __init__(self, obj_func, dim, lb, ub,
                 pop_size=50, n_init=50, n_min=None, max_fes=60000,
                 archive_size=5, F=0.5, beta=1.5,
                 epsilon_frac=0.01, seed=None, **kwargs):
        super().__init__(obj_func, dim, lb, ub, max_fes=max_fes, seed=seed)
        self.pop_size = pop_size if pop_size else n_init
        self.n_init   = n_init if n_init else pop_size
        self.n_min    = n_min if n_min else max(4, self.n_init // 2)
        self.K        = archive_size
        self.F        = F
        self.beta     = beta

        diagonal    = np.linalg.norm(self.ub - self.lb)
        self.epsilon = epsilon_frac * diagonal

        # pre-compute Levy sigma once (constant per run)
        num = gamma(1 + self.beta) * sin(pi * self.beta / 2)
        den = gamma((1 + self.beta) / 2) * self.beta * 2 ** ((self.beta - 1) / 2)
        self._levy_sigma = (num / den) ** (1 / self.beta)

    # ── helpers ──────────────────────────────────────────────────────────────

    def _compute_diversity(self, X):
        mean = X.mean(axis=0)
        return float(np.mean(np.linalg.norm(X - mean, axis=1)))

    def _levy_batch(self, N):
        """Return (N, dim) Levy steps."""
        u = self.rng.normal(0, self._levy_sigma, size=(N, self.dim))
        v = self.rng.normal(0, 1,                size=(N, self.dim))
        return u / (np.abs(v) ** (1 / self.beta))

    def _update_archive_batch(self, X_candidates, f_candidates):
        """Update archive with a batch of candidate solutions."""
        order = np.argsort(f_candidates)
        for idx in order:
            x_c = X_candidates[idx]
            f_c = f_candidates[idx]
            worst = int(np.argmax(self.archive_fit))
            if f_c < self.archive_fit[worst]:
                dists = np.linalg.norm(self.archive - x_c, axis=1)
                if dists.min() > self.epsilon:
                    self.archive[worst]     = x_c.copy()
                    self.archive_fit[worst] = f_c

    def optimize(self):
        N = self.n_init
        dim = self.dim

        # ── Initialise ───────────────────────────────────────────────────────
        X       = self.lb + self.rng.random((N, dim)) * (self.ub - self.lb)
        fitness = self._evaluate_batch(X)

        order            = np.argsort(fitness)
        self.archive     = X[order[:self.K]].copy()
        self.archive_fit = fitness[order[:self.K]].copy()

        diversity_max = self._compute_diversity(X)
        f_range       = float(np.ptp(fitness))
        T0            = max(f_range / 10.0, 1e-8)

        while self.budget_remaining() > 0:
            N        = len(X)
            progress = self.fes_count / self.max_fes

            # adaptive parameters
            div_t         = self._compute_diversity(X)
            diversity_max = max(diversity_max, div_t)
            div_ratio     = div_t / diversity_max if diversity_max > 0 else 0.0
            temp_t        = T0 * (1 - progress)

            # ── Phase 1: multi-instructor exploration (vectorised) ───────────
            r_n   = self.rng.normal(0, 1, size=(N, 1))
            TC    = r_n * (1 - div_ratio)

            # Each individual picks a random instructor from the archive
            k_idx = self.rng.integers(0, len(self.archive), size=N)
            I_k   = self.archive[k_idx]          # (N, dim)

            X_new = X + TC * (I_k - X)           # vectorised (N, dim)
            X_new = np.clip(X_new, self.lb, self.ub)

            f_new = self._evaluate_batch(X_new)
            if self.budget_remaining() <= 0:
                # still do greedy accept on evaluated solutions
                improved = f_new < fitness
                X[improved]       = X_new[improved]
                fitness[improved] = f_new[improved]
                self._update_archive_batch(X_new, f_new)
                break

            # SA acceptance (vectorised)
            delta    = f_new - fitness
            improved = f_new < fitness   # always accept improvement
            if temp_t > 0:
                probs   = np.exp(-np.clip(delta, 0, 700) / max(temp_t, 1e-300))
                sa_roll = self.rng.random(N)
                accept  = improved | (sa_roll < probs)
            else:
                accept = improved

            X[accept]       = X_new[accept]
            fitness[accept] = f_new[accept]
            self._update_archive_batch(X_new, f_new)

            improved_p1 = accept.copy()

            if self.budget_remaining() <= 0:
                break

            # ── Phase 2: differential + Lévy exploitation (vectorised) ───────
            if N < 3:
                break   # need at least 3 individuals for diff mutation

            # safe vectorised r1, r2 != i for all i
            # shift trick: r1=i+1, r2=i+2 mod N (then shuffle to decorrelate)
            perm = self.rng.permutation(N)
            r1   = (perm + 1) % N
            r2   = (perm + 2) % N

            diff       = self.F * (X[r1] - X[r2])          # (N, dim)
            levy_steps = self._levy_batch(N)
            levy_term  = levy_steps * (X - self.best_x) * progress

            X_new2 = X + diff + levy_term
            X_new2 = np.clip(X_new2, self.lb, self.ub)

            f_new2 = self._evaluate_batch(X_new2)
            if self.budget_remaining() <= 0:
                improved2 = f_new2 < fitness
                X[improved2]       = X_new2[improved2]
                fitness[improved2] = f_new2[improved2]
                self._update_archive_batch(X_new2, f_new2)
                break

            delta2       = f_new2 - fitness
            improved2    = f_new2 < fitness
            if temp_t > 0:
                probs2   = np.exp(-np.clip(delta2, 0, 700) / max(temp_t, 1e-300))
                sa_roll2 = self.rng.random(N)
                accept2  = improved2 | (sa_roll2 < probs2)
            else:
                accept2 = improved2

            X[accept2]       = X_new2[accept2]
            fitness[accept2] = f_new2[accept2]
            self._update_archive_batch(X_new2, f_new2)

            stagnant = ~(improved_p1 | accept2)

            if self.budget_remaining() <= 0:
                break

            # ── Opposition-based re-diversification (vectorised) ─────────────
            if stagnant.any():
                X_opp   = self.lb + self.ub - X[stagnant]  # (M, dim) one op
                f_opp   = self._evaluate_batch(X_opp)
                better  = f_opp < fitness[stagnant]
                idx_stagnant = np.where(stagnant)[0]
                X[idx_stagnant[better]]       = X_opp[better]
                fitness[idx_stagnant[better]] = f_opp[better]
                self._update_archive_batch(X_opp, f_opp)

            # ── Linear population size reduction ─────────────────────────────
            n_target = max(self.n_min,
                           round(self.n_init + (self.n_min - self.n_init) * progress))
            if n_target < N:
                keep    = np.argsort(fitness)[:n_target]
                X       = X[keep]
                fitness = fitness[keep]

            # Sync archive best to global best
            ab = int(np.argmin(self.archive_fit))
            if self.archive_fit[ab] < self.best_f:
                self.best_f = float(self.archive_fit[ab])
                self.best_x = self.archive[ab].copy()
                self.history.append((self.fes_count, self.best_f))

        return self.best_x, self.best_f, self.history
