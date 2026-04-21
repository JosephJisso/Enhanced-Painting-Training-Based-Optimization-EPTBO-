"""
CEC-2022 Benchmark Functions (F1-F12)
12 functions for the IEEE CEC 2022 Competition on Single Objective
Bound Constrained Numerical Optimization.

Reference: Abhishek Kumar, Kenneth V. Price, Ali Wagdy Mohamed,
Anas A. Hadi, P. N. Suganthan (2022). Problem Definitions and
Evaluation Criteria for CEC 2022 Special Session.

Functions:
  F1: Shifted and Full Rotated Zakharov (Unimodal)
  F2: Shifted and Full Rotated Rosenbrock (Multimodal)
  F3: Shifted and Full Rotated Schaffer F7 (Multimodal)
  F4: Shifted and Full Rotated Non-continuous Rastrigin (Multimodal)
  F5: Shifted and Full Rotated Levy (Multimodal)
  F6: Shifted and Full Rotated Hybrid 1 (3 components)
  F7: Shifted and Full Rotated Hybrid 2 (6 components)
  F8: Shifted and Full Rotated Hybrid 3 (5 components)
  F9: Composition 1 (5 functions)
  F10: Composition 2 (4 functions)
  F11: Composition 3 (5 functions)
  F12: Composition 4 (6 functions)
"""

import numpy as np
from pathlib import Path

from benchmarks.cec2014.cec2014_functions import (
    CEC2014DataLoader, _elliptic, _bent_cigar, _discus,
    _rosenbrock, _ackley, _weierstrass, _griewank, _rastrigin,
    _schwefel, _happycat, _hgbat,
    _expanded_griewank_rosenbrock, _expanded_scaffer_f6,
)
from benchmarks.cec2017.cec2017_functions import (
    _zakharov, _levy, _modified_schwefel, _lunacek_bi_rastrigin,
)


class CEC2022DataLoader(CEC2014DataLoader):
    pass


def _schaffer_f7(z):
    """Schaffer F7 function."""
    D = len(z)
    if D < 2:
        return z[0] ** 2
    s = np.sqrt(z[:-1] ** 2 + z[1:] ** 2)
    result = (1.0 / (D - 1)) * np.sum(np.sqrt(s) * (np.sin(50.0 * s ** 0.2) + 1))
    return result ** 2


def _non_continuous_rastrigin(z):
    """Non-continuous Rastrigin function."""
    D = len(z)
    y = z.copy()
    mask = np.abs(z) > 0.5
    y[mask] = np.round(2 * z[mask]) / 2
    return np.sum(y ** 2 - 10 * np.cos(2 * np.pi * y) + 10)


class CEC2022:
    """Callable CEC-2022 benchmark function (F1-F12)."""

    def __init__(self, func_num, dim, data_dir="benchmarks/cec2022/input_data"):
        assert 1 <= func_num <= 12, f"func_num must be 1-12, got {func_num}"
        self.func_num = func_num
        self.dim = dim
        self.f_opt = func_num * 100 + 300  # CEC-2022 uses 300 offset
        self.bounds = (-100, 100)
        self.lb = np.full(dim, -100.0)
        self.ub = np.full(dim, 100.0)
        self._loader = CEC2022DataLoader(data_dir, dim)

    def __call__(self, x):
        x = np.asarray(x, dtype=np.float64)
        fn = self.func_num
        loader = self._loader
        o = loader.shift(fn)
        M = loader.rotation(fn)

        if fn == 1:
            z = M @ (x - o)
            return _zakharov(z) + self.f_opt

        elif fn == 2:
            z = M @ (x - o) * 2.048 / 100
            return _rosenbrock(z) + self.f_opt

        elif fn == 3:
            z = M @ (x - o)
            return _schaffer_f7(z) + self.f_opt

        elif fn == 4:
            z = M @ (x - o) * 5.12 / 100
            return _non_continuous_rastrigin(z) + self.f_opt

        elif fn == 5:
            z = M @ (x - o)
            return _levy(z) + self.f_opt

        elif fn == 6:
            # Hybrid 1: Bent Cigar(0.4) + HGBat(0.3) + Rastrigin(0.3)
            return self._hybrid(fn, x,
                [0.4, 0.3, 0.3],
                [_bent_cigar, _hgbat, _rastrigin],
                [1, 5/100, 5.12/100]) + self.f_opt

        elif fn == 7:
            # Hybrid 2: HGBat(0.1) + Ackley(0.2) + Schwefel(0.2)
            #          + Rastrigin(0.2) + Elliptic(0.2) + Bent Cigar(0.1)
            return self._hybrid(fn, x,
                [0.1, 0.2, 0.2, 0.2, 0.2, 0.1],
                [_hgbat, _ackley, _modified_schwefel, _rastrigin, _elliptic, _bent_cigar],
                [5/100, 1, 1, 5.12/100, 1, 1]) + self.f_opt

        elif fn == 8:
            # Hybrid 3: Scaffer(0.2) + HGBat(0.2) + Rosenbrock(0.3)
            #          + Schwefel(0.2) + Elliptic(0.1)
            return self._hybrid(fn, x,
                [0.2, 0.2, 0.3, 0.2, 0.1],
                [_expanded_scaffer_f6, _hgbat, _rosenbrock, _modified_schwefel, _elliptic],
                [1, 5/100, 2.048/100, 1, 1]) + self.f_opt

        elif fn == 9:
            # Composition 1: Rosenbrock + Elliptic + Bent Cigar + Discus + Elliptic
            return self._composition(x,
                [_rosenbrock, _elliptic, _bent_cigar, _discus, _elliptic],
                [10, 20, 30, 40, 50], [1, 1e-6, 1e-26, 1e-6, 1e-6],
                [0, 100, 200, 300, 400]) + self.f_opt

        elif fn == 10:
            # Composition 2: Schwefel + Rastrigin + Elliptic + Ackley
            return self._composition(x,
                [_modified_schwefel, _rastrigin, _elliptic, _ackley],
                [10, 20, 30, 40], [10, 1, 1e-6, 1],
                [0, 100, 200, 300]) + self.f_opt

        elif fn == 11:
            # Composition 3: Ackley + Griewank + Discus + Rosenbrock + HappyCat
            return self._composition(x,
                [_ackley, _griewank, _discus, _rosenbrock, _happycat],
                [10, 20, 30, 40, 50], [10, 10, 1e-6, 1, 1],
                [0, 100, 200, 300, 400]) + self.f_opt

        elif fn == 12:
            # Composition 4: Rastrigin + HappyCat + Ackley + Griewank + Rosenbrock + Schwefel
            return self._composition(x,
                [_rastrigin, _happycat, _ackley, _griewank, _rosenbrock, _modified_schwefel],
                [10, 20, 30, 40, 50, 60],
                [10, 1, 1e-6, 1, 10, 1e-6],
                [0, 100, 200, 300, 400, 500]) + self.f_opt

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


def _generate_random_data(data_dir, dims=(10, 20)):
    """Generate random shift/rotation data for CEC-2022."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(2022)
    for dim in dims:
        for i in range(1, 13):
            shift = rng.uniform(-80, 80, dim)
            np.savetxt(data_dir / f"shift_data_{i}.txt", shift.reshape(1, -1))

            A = rng.standard_normal((dim, dim))
            Q, _ = np.linalg.qr(A)
            np.savetxt(data_dir / f"M_{i}_D{dim}.txt", Q)

            shuffle = np.arange(1, dim + 1)
            rng.shuffle(shuffle)
            np.savetxt(data_dir / f"shuffle_data_{i}_D{dim}.txt",
                       shuffle.reshape(1, -1), fmt='%d')


def get_cec2022_suite(dim, data_dir="benchmarks/cec2022/input_data"):
    """Return list of 12 callable CEC-2022 function objects."""
    data_path = Path(data_dir)
    if not data_path.exists() or len(list(data_path.glob("*.txt"))) < 3:
        _generate_random_data(data_dir, dims=[dim])
    return [CEC2022(i, dim, data_dir) for i in range(1, 13)]
