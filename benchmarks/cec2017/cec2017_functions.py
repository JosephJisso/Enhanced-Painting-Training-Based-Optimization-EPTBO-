"""
CEC-2017 Benchmark Functions (F1-F29, F2 excluded)
Pure Python/NumPy implementation with shift/rotation support.

Reference: Wu, Mallipeddi, Suganthan (2017) - Problem Definitions and
Evaluation Criteria for CEC 2017 Special Session.
"""

import numpy as np
from pathlib import Path

# reuse base functions from CEC-2014
from benchmarks.cec2014.cec2014_functions import (
    CEC2014DataLoader, _elliptic, _bent_cigar, _discus,
    _rosenbrock, _ackley, _weierstrass, _griewank, _rastrigin,
    _schwefel, _katsuura, _happycat, _hgbat,
    _expanded_griewank_rosenbrock, _expanded_scaffer_f6,
)

_cache_2017 = {}


class CEC2017DataLoader(CEC2014DataLoader):
    """Same interface, different data directory."""
    pass


def _zakharov(z):
    D = len(z)
    idx = np.arange(1, D + 1)
    s1 = np.sum(z ** 2)
    s2 = 0.5 * np.sum(idx * z)
    return s1 + s2 ** 2 + s2 ** 4


def _levy(z):
    D = len(z)
    w = 1 + (z - 1) / 4
    term1 = np.sin(np.pi * w[0]) ** 2
    term2 = np.sum((w[:-1] - 1) ** 2 * (1 + 10 * np.sin(np.pi * w[:-1] + 1) ** 2))
    term3 = (w[-1] - 1) ** 2 * (1 + np.sin(2 * np.pi * w[-1]) ** 2)
    return term1 + term2 + term3


def _modified_schwefel(z):
    D = len(z)
    g = z + 4.209687462275036e3
    h = np.zeros(D)
    for i in range(D):
        gi = g[i]
        agi = abs(gi)
        if agi <= 500:
            h[i] = gi * np.sin(np.sqrt(agi))
        elif gi > 500:
            m = 500 - (gi % 500)
            h[i] = m * np.sin(np.sqrt(abs(m))) - (gi - 500) ** 2 / (10000 * D)
        else:
            m = (agi % 500) - 500
            h[i] = m * np.sin(np.sqrt(abs(m))) - (gi + 500) ** 2 / (10000 * D)
    return 418.9829 * D - np.sum(h)


def _lunacek_bi_rastrigin(z):
    D = len(z)
    mu0 = 2.5
    s = 1 - 1 / (2 * np.sqrt(D + 20) - 8.2)
    mu1 = -np.sqrt((mu0 ** 2 - 1) / s)
    d = 1
    t1 = np.sum((z - mu0) ** 2)
    t2 = d * D + s * np.sum((z - mu1) ** 2)
    t3 = 10 * (D - np.sum(np.cos(2 * np.pi * (z - mu0))))
    return min(t1, t2) + t3


class CEC2017:
    """Callable CEC-2017 benchmark function."""

    def __init__(self, func_num, dim, data_dir="benchmarks/cec2017/input_data"):
        assert 1 <= func_num <= 30 and func_num != 2, \
            f"func_num must be 1-30 (excluding 2), got {func_num}"
        self.func_num = func_num
        self.dim = dim
        self.f_opt = func_num * 100
        self.bounds = (-100, 100)
        self.lb = np.full(dim, -100.0)
        self.ub = np.full(dim, 100.0)
        self._loader = CEC2017DataLoader(data_dir, dim)

    def __call__(self, x):
        x = np.asarray(x, dtype=np.float64)
        fn = self.func_num
        loader = self._loader

        if fn == 1:
            o = loader.shift(1)
            M = loader.rotation(1)
            z = M @ (x - o)
            return _bent_cigar(z) + self.f_opt

        elif fn == 3:
            o = loader.shift(3)
            M = loader.rotation(3)
            z = M @ (x - o)
            return _zakharov(z) + self.f_opt

        elif fn == 4:
            o = loader.shift(4)
            M = loader.rotation(4)
            z = M @ (x - o) * 2.048 / 100
            return _rosenbrock(z) + self.f_opt

        elif fn == 5:
            o = loader.shift(5)
            M = loader.rotation(5)
            z = M @ (x - o) * 5.12 / 100
            return _rastrigin(z) + self.f_opt

        elif fn == 6:
            o = loader.shift(6)
            M = loader.rotation(6)
            z = M @ (x - o)
            return _expanded_scaffer_f6(z) + self.f_opt

        elif fn == 7:
            o = loader.shift(7)
            M = loader.rotation(7)
            z = M @ (x - o)
            return _levy(z) + self.f_opt

        elif fn == 8:
            o = loader.shift(8)
            M = loader.rotation(8)
            z = M @ (x - o) * 1000 / 100
            return _modified_schwefel(z) + self.f_opt

        elif fn == 9:
            o = loader.shift(9)
            M = loader.rotation(9)
            z = M @ (x - o)
            return _ackley(z) + self.f_opt

        elif fn == 10:
            o = loader.shift(10)
            M = loader.rotation(10)
            z = M @ (x - o) * 0.5 / 100
            return _weierstrass(z) + self.f_opt

        elif 11 <= fn <= 20:
            return self._hybrid(fn, x) + self.f_opt

        elif 21 <= fn <= 30:
            return self._composition(fn, x) + self.f_opt

        return 0.0

    def _hybrid(self, fn, x):
        """Hybrid functions F11-F20."""
        D = self.dim
        loader = self._loader
        o = loader.shift(fn)
        M = loader.rotation(fn)
        shuffle = loader.shuffle(fn)
        z = M @ (x - o)
        z_shuf = z[shuffle]

        configs = {
            11: ([0.2, 0.4, 0.4], [_zakharov, _rosenbrock, _rastrigin],
                 [1, 2.048 / 100, 5.12 / 100]),
            12: ([0.4, 0.3, 0.3], [_elliptic, _ackley, _bent_cigar],
                 [1, 1, 1]),
            13: ([0.4, 0.4, 0.2], [_bent_cigar, _rosenbrock, _lunacek_bi_rastrigin],
                 [1, 2.048 / 100, 1]),
            14: ([0.3, 0.3, 0.4], [_hgbat, _rastrigin, _modified_schwefel],
                 [5 / 100, 5.12 / 100, 1]),
            15: ([0.1, 0.2, 0.2, 0.2, 0.3],
                 [_bent_cigar, _hgbat, _rastrigin, _rosenbrock, _modified_schwefel],
                 [1, 5 / 100, 5.12 / 100, 2.048 / 100, 1]),
            16: ([0.2, 0.2, 0.3, 0.3],
                 [_expanded_scaffer_f6, _hgbat, _rosenbrock, _bent_cigar],
                 [1, 5 / 100, 2.048 / 100, 1]),
            17: ([0.1, 0.2, 0.2, 0.2, 0.3],
                 [_hgbat, _rastrigin, _modified_schwefel, _bent_cigar, _elliptic],
                 [5 / 100, 5.12 / 100, 1, 1, 1]),
            18: ([0.2, 0.2, 0.3, 0.1, 0.1, 0.1],
                 [_hgbat, _rastrigin, _modified_schwefel, _bent_cigar, _elliptic, _expanded_scaffer_f6],
                 [5 / 100, 5.12 / 100, 1, 1, 1, 1]),
            19: ([0.2, 0.1, 0.2, 0.1, 0.2, 0.2],
                 [_ackley, _bent_cigar, _modified_schwefel, _rosenbrock, _lunacek_bi_rastrigin, _expanded_scaffer_f6],
                 [1, 1, 1, 2.048 / 100, 1, 1]),
            20: ([0.1, 0.1, 0.2, 0.2, 0.2, 0.2],
                 [_hgbat, _ackley, _modified_schwefel, _rastrigin, _bent_cigar, _elliptic],
                 [5 / 100, 1, 1, 5.12 / 100, 1, 1]),
        }

        props, funcs, scales = configs[fn]
        result = 0.0
        start = 0
        for p, func, sc in zip(props, funcs, scales):
            n_i = max(1, round(p * D))
            end = min(start + n_i, D)
            z_sub = z_shuf[start:end] * sc
            result += func(z_sub)
            start = end
        return result

    def _composition(self, fn, x):
        """Composition functions F21-F30."""
        D = self.dim
        loader = self._loader

        configs = {
            21: ([_rosenbrock] * 5,
                 [10, 20, 30, 40, 50], [1, 1e-6, 1e-6, 1e-6, 1e-6],
                 [0, 100, 200, 300, 400]),
            22: ([_rastrigin] * 5,
                 [10, 20, 30, 40, 50], [1, 10, 1, 10, 5],
                 [0, 100, 200, 300, 400]),
            23: ([_ackley] * 5 + [_rastrigin] * 5,
                 [10] * 10, [1, 10, 1, 10, 1, 10, 1, 10, 1, 10],
                 [0, 100, 200, 300, 400, 500, 600, 700, 800, 900]),
            24: ([_rosenbrock, _ackley, _weierstrass, _hgbat, _rastrigin],
                 [10, 20, 15, 20, 10], [10, 1e-6, 10, 1, 10],
                 [0, 100, 200, 300, 400]),
            25: ([_rastrigin] * 5 + [_griewank] * 5,
                 [10] * 10, [10] * 10,
                 [0, 100, 200, 300, 400, 500, 600, 700, 800, 900]),
            26: ([_rosenbrock] * 5 + [_griewank] * 5,
                 [10] * 10, [10, 1e-4, 10, 1, 10, 1e-4, 10, 1, 10, 1e-4],
                 [0, 100, 200, 300, 400, 500, 600, 700, 800, 900]),
            27: ([_ackley] * 6 + [_rastrigin] * 6,
                 [10, 10, 10, 20, 20, 20, 10, 10, 10, 20, 20, 20],
                 [10, 1, 1e-6, 10, 1, 1e-6, 10, 1, 1e-6, 10, 1, 1e-6],
                 [0, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100]),
            28: ([_rastrigin] * 10 + [_rosenbrock] * 10,
                 [10] * 20, [10, 1, 1e-6] * 6 + [10, 1],
                 list(range(0, 2000, 100))),
            29: ([_rastrigin, _happycat, _ackley, _griewank, _rosenbrock,
                  _modified_schwefel, _hgbat, _elliptic, _expanded_scaffer_f6, _bent_cigar],
                 [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
                 [10, 1, 1e-6, 1, 10, 1e-6, 10, 1, 1e-6, 1],
                 [0, 100, 200, 300, 400, 500, 600, 700, 800, 900]),
            30: ([_rastrigin, _happycat, _ackley, _griewank, _rosenbrock] * 2,
                 [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
                 [10, 1, 1e-6, 1, 10, 1e-6, 10, 1, 1e-6, 1],
                 [0, 100, 200, 300, 400, 500, 600, 700, 800, 900]),
        }

        funcs, sigmas, lambdas, biases = configs[fn]
        n_funcs = len(funcs)

        o = loader.shift(fn)
        M = loader.rotation(fn)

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


def get_cec2017_suite(dim, data_dir="benchmarks/cec2017/input_data"):
    """Return list of callable CEC-2017 function objects (skip F2)."""
    suite = []
    for i in range(1, 31):
        if i == 2:
            continue  # F2 deprecated in CEC-2017
        suite.append(CEC2017(i, dim, data_dir))
    return suite
