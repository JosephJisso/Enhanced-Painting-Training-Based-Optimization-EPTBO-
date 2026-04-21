"""
CEC-2020 Benchmark Functions (F1-F10)
10 functions for the IEEE CEC 2020 Competition on Single Objective
Bound Constrained Numerical Optimization.

Reference: Yue, C.T., Price, K.V., Suganthan, P.N. et al. (2020)
Problem Definitions and Evaluation Criteria for the CEC 2020 Special Session.

Functions:
  F1: Shifted and Rotated Bent Cigar (Unimodal)
  F2: Shifted and Rotated Schwefel (Multimodal)  
  F3: Shifted and Rotated Lunacek Bi-Rastrigin (Multimodal)
  F4: Shifted and Rotated Expanded Rosenbrock + Griewank (Expanded)
  F5: Shifted and Rotated Hybrid 1 (3 components)
  F6: Shifted and Rotated Hybrid 2 (4 components)
  F7: Shifted and Rotated Hybrid 3 (5 components)
  F8: Composition 1 (3 functions)
  F9: Composition 2 (4 functions)
  F10: Composition 3 (5 functions)
"""

import numpy as np
from pathlib import Path

# Reuse base functions
from benchmarks.cec2014.cec2014_functions import (
    CEC2014DataLoader, _elliptic, _bent_cigar, _discus,
    _rosenbrock, _ackley, _weierstrass, _griewank, _rastrigin,
    _schwefel, _happycat, _hgbat,
    _expanded_griewank_rosenbrock, _expanded_scaffer_f6,
)
from benchmarks.cec2017.cec2017_functions import (
    _zakharov, _levy, _modified_schwefel, _lunacek_bi_rastrigin,
)


class CEC2020DataLoader(CEC2014DataLoader):
    """Same interface, different data directory."""
    pass


class CEC2020:
    """Callable CEC-2020 benchmark function (F1-F10)."""

    def __init__(self, func_num, dim, data_dir="benchmarks/cec2020/input_data"):
        assert 1 <= func_num <= 10, f"func_num must be 1-10, got {func_num}"
        self.func_num = func_num
        self.dim = dim
        self.f_opt = func_num * 100
        self.bounds = (-100, 100)
        self.lb = np.full(dim, -100.0)
        self.ub = np.full(dim, 100.0)
        self._loader = CEC2020DataLoader(data_dir, dim)

    def __call__(self, x):
        x = np.asarray(x, dtype=np.float64)
        fn = self.func_num
        loader = self._loader
        o = loader.shift(fn)
        M = loader.rotation(fn)

        if fn == 1:
            # Shifted Rotated Bent Cigar
            z = M @ (x - o)
            return _bent_cigar(z) + self.f_opt

        elif fn == 2:
            # Shifted Rotated Schwefel
            z = M @ (x - o) * 1000 / 100
            return _modified_schwefel(z) + self.f_opt

        elif fn == 3:
            # Shifted Rotated Lunacek Bi-Rastrigin
            z = M @ (x - o) * 5.12 / 100
            return _lunacek_bi_rastrigin(z) + self.f_opt

        elif fn == 4:
            # Shifted Rotated Expanded Rosenbrock + Griewank
            z = M @ (x - o) * 5 / 100
            return _expanded_griewank_rosenbrock(z) + self.f_opt

        elif fn == 5:
            # Hybrid 1: Schwefel(0.3) + Rastrigin(0.3) + Elliptic(0.4)
            return self._hybrid(fn, x,
                [0.3, 0.3, 0.4],
                [_modified_schwefel, _rastrigin, _elliptic],
                [1, 5.12/100, 1]) + self.f_opt

        elif fn == 6:
            # Hybrid 2: Scaffer(0.2) + HGBat(0.2) + Rosenbrock(0.3) + Schwefel(0.3)
            return self._hybrid(fn, x,
                [0.2, 0.2, 0.3, 0.3],
                [_expanded_scaffer_f6, _hgbat, _rosenbrock, _modified_schwefel],
                [1, 5/100, 2.048/100, 1]) + self.f_opt

        elif fn == 7:
            # Hybrid 3: Scaffer(0.1) + HGBat(0.2) + Rosenbrock(0.2) + Schwefel(0.2) + Elliptic(0.3)
            return self._hybrid(fn, x,
                [0.1, 0.2, 0.2, 0.2, 0.3],
                [_expanded_scaffer_f6, _hgbat, _rosenbrock, _modified_schwefel, _elliptic],
                [1, 5/100, 2.048/100, 1, 1]) + self.f_opt

        elif fn == 8:
            # Composition 1: Rastrigin + Griewank + Schwefel
            return self._composition(x,
                [_rastrigin, _griewank, _modified_schwefel],
                [10, 20, 30], [1, 10, 1],
                [0, 100, 200]) + self.f_opt

        elif fn == 9:
            # Composition 2: Ackley + Elliptic + Griewank + Rastrigin
            return self._composition(x,
                [_ackley, _elliptic, _griewank, _rastrigin],
                [10, 20, 30, 40], [10, 1e-6, 10, 1],
                [0, 100, 200, 300]) + self.f_opt

        elif fn == 10:
            # Composition 3: Rastrigin + HappyCat + Ackley + Griewank + Rosenbrock
            return self._composition(x,
                [_rastrigin, _happycat, _ackley, _griewank, _rosenbrock],
                [10, 20, 30, 40, 50], [10, 1, 1e-6, 10, 1],
                [0, 100, 200, 300, 400]) + self.f_opt

        return 0.0

    def _hybrid(self, fn, x, props, funcs, scales):
        D = self.dim
        loader = self._loader
        o = loader.shift(fn)
        M = loader.rotation(fn)
        shuffle = loader.shuffle(fn)
        z = M @ (x - o)
        z_shuf = z[shuffle]

        result = 0.0
        start = 0
        for p, func, sc in zip(props, funcs, scales):
            n_i = max(1, round(p * D))
            end = min(start + n_i, D)
            z_sub = z_shuf[start:end] * sc
            result += func(z_sub)
            start = end
        return result

    def _composition(self, x, funcs, sigmas, lambdas, biases):
        D = self.dim
        loader = self._loader
        n_funcs = len(funcs)

        o = loader.shift(self.func_num)
        M = loader.rotation(self.func_num)

        W = np.zeros(n_funcs)
        for k in range(n_funcs):
            o_k = o.copy()
            if k > 0:
                o_k = o + k * 10
            diff = x - o_k
            W[k] = np.exp(-np.sum(diff ** 2) / (2 * D * sigmas[k] ** 2))

        W_sum = np.sum(W)
        if W_sum == 0:
            W = np.ones(n_funcs) / n_funcs
        else:
            W = W / W_sum

        z = M @ (x - o)
        result = 0.0
        for k in range(n_funcs):
            result += W[k] * (lambdas[k] * funcs[k](z) + biases[k])
        return result


def _generate_random_data(data_dir, dims=(5, 10, 15, 20)):
    """Generate random shift/rotation data for CEC-2020."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(2020)
    for dim in dims:
        for i in range(1, 11):
            shift = rng.uniform(-80, 80, dim)
            np.savetxt(data_dir / f"shift_data_{i}.txt", shift.reshape(1, -1))

            A = rng.standard_normal((dim, dim))
            Q, _ = np.linalg.qr(A)
            np.savetxt(data_dir / f"M_{i}_D{dim}.txt", Q)

            shuffle = np.arange(1, dim + 1)
            rng.shuffle(shuffle)
            np.savetxt(data_dir / f"shuffle_data_{i}_D{dim}.txt",
                       shuffle.reshape(1, -1), fmt='%d')


def get_cec2020_suite(dim, data_dir="benchmarks/cec2020/input_data"):
    """Return list of 10 callable CEC-2020 function objects."""
    data_path = Path(data_dir)
    if not data_path.exists() or len(list(data_path.glob("*.txt"))) < 3:
        _generate_random_data(data_dir, dims=[dim])
    return [CEC2020(i, dim, data_dir) for i in range(1, 11)]
