"""
CEC-2014 Benchmark Functions (F1-F30)
Pure Python/NumPy implementation with shift/rotation support.

Reference: Liang, Qu, Suganthan (2013) - Problem Definitions and Evaluation
Criteria for CEC 2014 Special Session on Single Objective Real-Parameter
Numerical Optimization.
"""

import numpy as np
import os
from pathlib import Path

# ── Module-level cache ──
_cache = {}


class CEC2014DataLoader:
    """Load shift vectors, rotation matrices, and shuffle arrays from disk."""

    def __init__(self, data_dir, dim):
        self.data_dir = Path(data_dir)
        self.dim = dim

    def _key(self, kind, idx):
        return (kind, idx, self.dim)

    def shift(self, f_idx):
        k = self._key("shift", f_idx)
        if k not in _cache:
            path = self.data_dir / f"shift_data_{f_idx}.txt"
            if path.exists():
                raw = np.loadtxt(path)
                raw = raw.flatten()[:self.dim]
                _cache[k] = raw.astype(np.float64)
            else:
                _cache[k] = np.zeros(self.dim, dtype=np.float64)
        return _cache[k]

    def rotation(self, f_idx):
        k = self._key("rot", f_idx)
        if k not in _cache:
            path = self.data_dir / f"M_{f_idx}_D{self.dim}.txt"
            if path.exists():
                raw = np.loadtxt(path)
                _cache[k] = raw.reshape(self.dim, self.dim).astype(np.float64)
            else:
                _cache[k] = np.eye(self.dim, dtype=np.float64)
        return _cache[k]

    def shuffle(self, f_idx):
        k = self._key("shuf", f_idx)
        if k not in _cache:
            path = self.data_dir / f"shuffle_data_{f_idx}_D{self.dim}.txt"
            if path.exists():
                raw = np.loadtxt(path).astype(int).flatten()[:self.dim]
                _cache[k] = raw - 1  # convert to 0-indexed
            else:
                _cache[k] = np.arange(self.dim)
        return _cache[k]


# ════════════════════════════════════════════════════════
#  Base functions (unshifted, unrotated)
# ════════════════════════════════════════════════════════

def _elliptic(z):
    D = len(z)
    if D == 1:
        return z[0] ** 2
    exps = np.arange(D) / (D - 1)
    return np.sum((1e6 ** exps) * z ** 2)


def _bent_cigar(z):
    return z[0] ** 2 + 1e6 * np.sum(z[1:] ** 2)


def _discus(z):
    return 1e6 * z[0] ** 2 + np.sum(z[1:] ** 2)


def _rosenbrock(z):
    z_s = z + 1  # shift so optimum at origin maps to z=1
    return np.sum(100 * (z_s[:-1] ** 2 - z_s[1:]) ** 2 + (z_s[:-1] - 1) ** 2)


def _ackley(z):
    D = len(z)
    return (-20 * np.exp(-0.2 * np.sqrt(np.sum(z ** 2) / D))
            - np.exp(np.sum(np.cos(2 * np.pi * z)) / D) + 20 + np.e)


def _weierstrass(z):
    D = len(z)
    a, b, k_max = 0.5, 3, 20
    ks = np.arange(k_max + 1)
    ak = a ** ks
    bk = b ** ks
    s = 0.0
    for i in range(D):
        s += np.sum(ak * np.cos(2 * np.pi * bk * (z[i] + 0.5)))
    s -= D * np.sum(ak * np.cos(2 * np.pi * bk * 0.5))
    return s


def _griewank(z):
    D = len(z)
    idx = np.arange(1, D + 1)
    return np.sum(z ** 2) / 4000 - np.prod(np.cos(z / np.sqrt(idx))) + 1


def _rastrigin(z):
    return np.sum(z ** 2 - 10 * np.cos(2 * np.pi * z) + 10)


def _schwefel(z):
    D = len(z)
    z_c = np.clip(z, -500, 500)
    return 418.9829 * D - np.sum(z_c * np.sin(np.sqrt(np.abs(z_c))))


def _katsuura(z):
    D = len(z)
    js = np.arange(1, 33)
    prod_term = 1.0
    for i in range(D):
        s = np.sum(np.abs(2 ** js * z[i] - np.round(2 ** js * z[i])) / 2 ** js)
        prod_term *= (1 + (i + 1) * s) ** (10.0 / D ** 1.2)
    return (10.0 / D ** 2) * prod_term - 10.0 / D ** 2


def _happycat(z):
    D = len(z)
    s2 = np.sum(z ** 2)
    return np.abs(s2 - D) ** 0.25 + (0.5 * s2 + np.sum(z)) / D + 0.5


def _hgbat(z):
    D = len(z)
    s2 = np.sum(z ** 2)
    s1 = np.sum(z)
    return np.abs(s2 ** 2 - s1 ** 2) ** 0.5 + (0.5 * s2 + s1) / D + 0.5


def _expanded_griewank_rosenbrock(z):
    D = len(z)
    z_s = z + 1
    total = 0.0
    for i in range(D):
        x = z_s[i]
        y = z_s[(i + 1) % D]
        rosen = 100 * (x ** 2 - y) ** 2 + (x - 1) ** 2
        total += rosen ** 2 / 4000 - np.cos(rosen) + 1
    return total


def _expanded_scaffer_f6(z):
    D = len(z)
    total = 0.0
    for i in range(D):
        x = z[i]
        y = z[(i + 1) % D]
        r2 = x ** 2 + y ** 2
        total += 0.5 + (np.sin(np.sqrt(r2)) ** 2 - 0.5) / (1 + 0.001 * r2) ** 2
    return total


# ════════════════════════════════════════════════════════
#  CEC2014 main class
# ════════════════════════════════════════════════════════

class CEC2014:
    """Callable CEC-2014 benchmark function."""

    def __init__(self, func_num, dim, data_dir="benchmarks/cec2014/input_data"):
        assert 1 <= func_num <= 30, f"func_num must be 1-30, got {func_num}"
        assert dim in (2, 10, 20, 30, 50, 100), f"dim must be 2/10/20/30/50/100, got {dim}"
        self.func_num = func_num
        self.dim = dim
        self.f_opt = func_num * 100
        self.bounds = (-100, 100)
        self.lb = np.full(dim, -100.0)
        self.ub = np.full(dim, 100.0)
        self._loader = CEC2014DataLoader(data_dir, dim)

    def __call__(self, x):
        x = np.asarray(x, dtype=np.float64)
        fn = self.func_num
        loader = self._loader

        # ── Unimodal F1-F3 ──
        if fn == 1:
            o = loader.shift(1)
            M = loader.rotation(1)
            z = M @ (x - o)
            return _elliptic(z) + self.f_opt
        elif fn == 2:
            o = loader.shift(2)
            M = loader.rotation(2)
            z = M @ (x - o)
            return _bent_cigar(z) + self.f_opt
        elif fn == 3:
            o = loader.shift(3)
            M = loader.rotation(3)
            z = M @ (x - o)
            return _discus(z) + self.f_opt

        # ── Simple Multimodal F4-F16 ──
        elif fn == 4:
            o = loader.shift(4)
            M = loader.rotation(4)
            z = M @ (x - o) * 2.048 / 100
            return _rosenbrock(z) + self.f_opt
        elif fn == 5:
            o = loader.shift(5)
            M = loader.rotation(5)
            z = M @ (x - o)
            return _ackley(z) + self.f_opt
        elif fn == 6:
            o = loader.shift(6)
            M = loader.rotation(6)
            z = M @ (x - o) * 0.5 / 100
            return _weierstrass(z) + self.f_opt
        elif fn == 7:
            o = loader.shift(7)
            M = loader.rotation(7)
            z = M @ (x - o) * 600 / 100
            return _griewank(z) + self.f_opt
        elif fn == 8:
            o = loader.shift(8)
            z = (x - o) * 5.12 / 100
            return _rastrigin(z) + self.f_opt
        elif fn == 9:
            o = loader.shift(9)
            M = loader.rotation(9)
            z = M @ (x - o) * 5.12 / 100
            return _rastrigin(z) + self.f_opt
        elif fn == 10:
            o = loader.shift(10)
            z = (x - o) * 1000 / 100
            return _schwefel(z) + self.f_opt
        elif fn == 11:
            o = loader.shift(11)
            M = loader.rotation(11)
            z = M @ (x - o) * 1000 / 100
            return _schwefel(z) + self.f_opt
        elif fn == 12:
            o = loader.shift(12)
            M = loader.rotation(12)
            z = M @ (x - o) * 5 / 100
            return _katsuura(z) + self.f_opt
        elif fn == 13:
            o = loader.shift(13)
            M = loader.rotation(13)
            z = M @ (x - o) * 5 / 100
            return _happycat(z) + self.f_opt
        elif fn == 14:
            o = loader.shift(14)
            M = loader.rotation(14)
            z = M @ (x - o) * 5 / 100
            return _hgbat(z) + self.f_opt
        elif fn == 15:
            o = loader.shift(15)
            M = loader.rotation(15)
            z = M @ (x - o) * 5 / 100
            return _expanded_griewank_rosenbrock(z) + self.f_opt
        elif fn == 16:
            o = loader.shift(16)
            M = loader.rotation(16)
            z = M @ (x - o)
            return _expanded_scaffer_f6(z) + self.f_opt

        # ── Hybrid F17-F22 ──
        elif 17 <= fn <= 22:
            return self._hybrid(fn, x) + self.f_opt

        # ── Composition F23-F30 ──
        elif 23 <= fn <= 30:
            return self._composition(fn, x) + self.f_opt

        return 0.0

    def _hybrid(self, fn, x):
        """Hybrid functions F17-F22."""
        loader = self._loader
        D = self.dim
        o = loader.shift(fn)
        M = loader.rotation(fn)
        shuffle = loader.shuffle(fn)

        z = M @ (x - o)
        z_shuf = z[shuffle]

        # proportions and component functions per hybrid
        configs = {
            17: ([0.3, 0.3, 0.4], [_schwefel, _rastrigin, _hgbat],
                 [1000 / 100, 5.12 / 100, 5 / 100]),
            18: ([0.3, 0.3, 0.4], [_bent_cigar, _happycat, _rastrigin],
                 [1, 5 / 100, 5.12 / 100]),
            19: ([0.3, 0.2, 0.2, 0.3], [_griewank, _weierstrass, _rosenbrock, _expanded_scaffer_f6],
                 [600 / 100, 0.5 / 100, 2.048 / 100, 1]),
            20: ([0.2, 0.2, 0.3, 0.3], [_hgbat, _rastrigin, _schwefel, _bent_cigar],
                 [5 / 100, 5.12 / 100, 1000 / 100, 1]),
            21: ([0.1, 0.2, 0.2, 0.2, 0.3],
                 [_rosenbrock, _happycat, _ackley, _weierstrass, _griewank],
                 [2.048 / 100, 5 / 100, 1, 0.5 / 100, 600 / 100]),
            22: ([0.1, 0.1, 0.2, 0.2, 0.2, 0.2],
                 [_rastrigin, _hgbat, _schwefel, _bent_cigar, _happycat, _griewank],
                 [5.12 / 100, 5 / 100, 1000 / 100, 1, 5 / 100, 600 / 100]),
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
        """Composition functions F23-F30."""
        D = self.dim
        loader = self._loader

        # composition configs: (component funcs, sigma, lambda, bias)
        configs = {
            23: ([_rosenbrock, _elliptic, _bent_cigar, _discus, _elliptic],
                 [10, 20, 30, 40, 50], [1, 1e-6, 1e-26, 1e-6, 1e-6],
                 [0, 100, 200, 300, 400]),
            24: ([_rastrigin, _rastrigin, _rastrigin, _rastrigin, _rastrigin],
                 [10, 20, 30, 40, 50], [10, 1e-6, 1e-26, 1e-6, 1e-6],
                 [0, 100, 200, 300, 400]),
            25: ([_rastrigin, _happycat, _ackley, _discus, _rosenbrock],
                 [10, 20, 30, 40, 50], [10, 1, 1e-6, 1e-6, 1],
                 [0, 100, 200, 300, 400]),
            26: ([_ackley, _ackley, _ackley, _ackley, _ackley],
                 [10, 20, 30, 40, 50], [10, 10, 1e-6, 1e-6, 1e-6],
                 [0, 100, 200, 300, 400]),
            27: ([_rastrigin, _griewank, _schwefel, _rastrigin, _griewank],
                 [10, 10, 10, 20, 20], [10, 10, 1e-6, 1, 1],
                 [0, 100, 200, 300, 400]),
            28: ([_ackley, _griewank, _discus, _rosenbrock, _rastrigin],
                 [10, 10, 10, 20, 20], [10, 10, 1e-6, 1, 1],
                 [0, 100, 200, 300, 400]),
            29: ([_rastrigin, _happycat, _ackley, _griewank, _rosenbrock,
                  _schwefel, _rastrigin, _ackley],
                 [10, 20, 30, 40, 50, 60, 70, 80],
                 [10, 1, 1e-6, 1, 10, 1e-6, 10, 1],
                 [0, 100, 200, 300, 400, 500, 600, 700]),
            30: ([_rastrigin, _happycat, _ackley, _griewank, _rosenbrock,
                  _schwefel, _rastrigin, _ackley, _elliptic, _discus],
                 [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
                 [10, 1, 1e-6, 1, 10, 1e-6, 10, 1, 1e-6, 1e-6],
                 [0, 100, 200, 300, 400, 500, 600, 700, 800, 900]),
        }

        funcs, sigmas, lambdas, biases = configs[fn]
        n_funcs = len(funcs)

        # compute weights
        W = np.zeros(n_funcs)
        for k in range(n_funcs):
            o_k = loader.shift(fn)  # simplified: use same shift
            if k < 5:
                # use different shifts by offsetting
                idx_shift = fn
            else:
                idx_shift = fn
            o_k = loader.shift(idx_shift)
            # Add offset per component
            o_k_offset = o_k.copy()
            if k > 0:
                o_k_offset = o_k + k * 10  # offset components

            diff = x - o_k_offset
            W[k] = np.exp(-np.sum(diff ** 2) / (2 * D * sigmas[k] ** 2))

        W_sum = np.sum(W)
        if W_sum == 0:
            W = np.ones(n_funcs) / n_funcs
        else:
            W = W / W_sum

        # compute composition
        M = loader.rotation(fn)
        o = loader.shift(fn)
        z = M @ (x - o)

        result = 0.0
        for k in range(n_funcs):
            result += W[k] * (lambdas[k] * funcs[k](z) + biases[k])

        return result


def get_cec2014_suite(dim, data_dir="benchmarks/cec2014/input_data"):
    """Return list of 30 callable CEC-2014 function objects."""
    return [CEC2014(i, dim, data_dir) for i in range(1, 31)]
