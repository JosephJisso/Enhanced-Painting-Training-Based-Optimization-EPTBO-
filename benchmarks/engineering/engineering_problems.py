"""
Engineering Design Optimization Problems
5 classical constrained problems with static penalty handling.
"""

import numpy as np


class EngineeringProblem:
    """Base class for engineering problems."""
    name = "base"
    dim = 0
    lb = np.array([])
    ub = np.array([])
    f_best = 0.0
    penalty_coeff = 1e6

    def __call__(self, x):
        """Return penalized objective value."""
        x = np.asarray(x, dtype=np.float64)
        raw = self.raw_objective(x)
        cv = self.constraint_violation(x)
        return raw + self.penalty_coeff * cv

    def raw_objective(self, x):
        raise NotImplementedError

    def constraint_violation(self, x):
        raise NotImplementedError

    def constraints(self, x):
        """Return list of g_i values (≤ 0 is feasible)."""
        raise NotImplementedError


class TensionSpring(EngineeringProblem):
    name = "TensionSpring"
    dim = 3
    lb = np.array([0.05, 0.25, 2.0])
    ub = np.array([2.0, 1.3, 15.0])
    f_best = 0.012665

    def raw_objective(self, x):
        d, D, N = x[0], x[1], x[2]
        return (N + 2) * D * d ** 2

    def constraints(self, x):
        d, D, N = x[0], x[1], x[2]
        g1 = 1 - (D ** 3 * N) / (71785 * d ** 4)
        g2 = (4 * D ** 2 - d * D) / (12566 * (D * d ** 3 - d ** 4)) + 1 / (5108 * d ** 2) - 1
        g3 = 1 - 140.45 * d / (D ** 2 * N)
        g4 = (D + d) / 1.5 - 1
        return [g1, g2, g3, g4]

    def constraint_violation(self, x):
        return sum(max(0, g) ** 2 for g in self.constraints(x))


class PressureVessel(EngineeringProblem):
    name = "PressureVessel"
    dim = 4
    lb = np.array([0.0625, 0.0625, 10.0, 10.0])
    ub = np.array([6.1875, 6.1875, 200.0, 200.0])
    f_best = 6059.714

    def raw_objective(self, x):
        Ts, Th, R, L = x[0], x[1], x[2], x[3]
        return (0.6224 * Ts * R * L + 1.7781 * Th * R ** 2
                + 3.1661 * Ts ** 2 * L + 19.84 * Ts ** 2 * R)

    def constraints(self, x):
        Ts, Th, R, L = x[0], x[1], x[2], x[3]
        g1 = -Ts + 0.0193 * R
        g2 = -Th + 0.00954 * R
        g3 = -np.pi * R ** 2 * L - (4 / 3) * np.pi * R ** 3 + 1296000
        g4 = L - 240
        return [g1, g2, g3, g4]

    def constraint_violation(self, x):
        return sum(max(0, g) ** 2 for g in self.constraints(x))


class WeldedBeam(EngineeringProblem):
    name = "WeldedBeam"
    dim = 4
    lb = np.array([0.1, 0.1, 0.1, 0.1])
    ub = np.array([2.0, 10.0, 10.0, 2.0])
    f_best = 1.7248

    def raw_objective(self, x):
        h, l, t, b = x[0], x[1], x[2], x[3]
        return 1.10471 * h ** 2 * l + 0.04811 * t * b * (14.0 + l)

    def constraints(self, x):
        h, l, t, b = x[0], x[1], x[2], x[3]
        P = 6000
        L_val = 14
        E = 30e6
        G = 12e6
        tau_max = 13600
        sigma_max = 30000
        delta_max = 0.25

        M = P * (L_val + l / 2)
        R = np.sqrt(0.25 * (l ** 2 + (h + t) ** 2))
        J = 2 * (np.sqrt(2) * h * l) * (l ** 2 / 12 + 0.25 * (h + t) ** 2)

        tau_1 = P / (np.sqrt(2) * h * l + 1e-30)
        tau_2 = M * R / (J + 1e-30)
        tau = np.sqrt(tau_1 ** 2 + tau_1 * tau_2 * l / (R + 1e-30) + tau_2 ** 2)
        sigma = 6 * P * L_val / (b * t ** 2 + 1e-30)
        delta = 4 * P * L_val ** 3 / (E * b * t ** 3 + 1e-30)
        Pc = (4.013 * E * np.sqrt(t ** 2 * b ** 6 / 36) / L_val ** 2
              * (1 - t / (2 * L_val) * np.sqrt(E / (4 * G))))

        g1 = tau - tau_max
        g2 = sigma - sigma_max
        g3 = delta - delta_max
        g4 = h - b
        g5 = 0.10471 * h ** 2 + 0.04811 * t * b * (14 + l) - 5.0
        g6 = 0.125 - h
        g7 = P - Pc
        return [g1, g2, g3, g4, g5, g6, g7]

    def constraint_violation(self, x):
        return sum(max(0, g) ** 2 for g in self.constraints(x))


class SpeedReducer(EngineeringProblem):
    name = "SpeedReducer"
    dim = 7
    lb = np.array([2.6, 0.7, 17.0, 7.3, 7.3, 2.9, 5.0])
    ub = np.array([3.6, 0.8, 28.0, 8.3, 8.3, 3.9, 5.5])
    f_best = 2994.47

    def raw_objective(self, x):
        b, m, z, l1, l2, d1, d2 = x
        return (0.7854 * b * m ** 2 * (3.3333 * z ** 2 + 14.9334 * z - 43.0934)
                - 1.508 * b * (d1 ** 2 + d2 ** 2) + 7.477 * (d1 ** 3 + d2 ** 3)
                + 0.7854 * (l1 * d1 ** 2 + l2 * d2 ** 2))

    def constraints(self, x):
        b, m, z, l1, l2, d1, d2 = x
        g1 = 27 / (b * m ** 2 * z + 1e-30) - 1
        g2 = 397.5 / (b * m ** 2 * z ** 2 + 1e-30) - 1
        g3 = 1.93 * l1 ** 3 / (m * z * d1 ** 4 + 1e-30) - 1
        g4 = 1.93 * l2 ** 3 / (m * z * d2 ** 4 + 1e-30) - 1
        g5 = np.sqrt((745 * l1 / (m * z + 1e-30)) ** 2 + 16.9e6) / (110 * d1 ** 3 + 1e-30) - 1
        g6 = np.sqrt((745 * l2 / (m * z + 1e-30)) ** 2 + 157.5e6) / (85 * d2 ** 3 + 1e-30) - 1
        g7 = m * z / 40 - 1
        g8 = 5 * m / (b + 1e-30) - 1
        g9 = b / (12 * m + 1e-30) - 1
        g10 = 1.5 * d1 + 1.9 - l1
        g11 = 1.1 * d2 + 1.9 - l2
        return [g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11]

    def constraint_violation(self, x):
        return sum(max(0, g) ** 2 for g in self.constraints(x))


class CantileverBeam(EngineeringProblem):
    name = "CantileverBeam"
    dim = 5
    lb = np.full(5, 0.01)
    ub = np.full(5, 100.0)
    f_best = 1.3399

    def raw_objective(self, x):
        return 0.0624 * np.sum(x)

    def constraints(self, x):
        g1 = (61 / (x[0] ** 3 + 1e-30) + 37 / (x[1] ** 3 + 1e-30)
              + 19 / (x[2] ** 3 + 1e-30) + 7 / (x[3] ** 3 + 1e-30)
              + 1 / (x[4] ** 3 + 1e-30) - 1)
        return [g1]

    def constraint_violation(self, x):
        return sum(max(0, g) ** 2 for g in self.constraints(x))


def get_engineering_suite():
    """Return list of all engineering problems."""
    return [TensionSpring(), PressureVessel(), WeldedBeam(),
            SpeedReducer(), CantileverBeam()]
