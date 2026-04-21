"""
experiments/config.py
Central configuration for all EPTBO benchmark experiments.
"""

import os

# ── Directory layout ──────────────────────────────────────────────────────────
ROOT_DIR        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_RAW_DIR = os.path.join(ROOT_DIR, "results", "raw")
RESULTS_TAB_DIR = os.path.join(ROOT_DIR, "results", "tables")
RESULTS_FIG_DIR = os.path.join(ROOT_DIR, "results", "figures")
CEC2014_DATA    = os.path.join(ROOT_DIR, "benchmarks", "cec2014", "input_data")
CEC2017_DATA    = os.path.join(ROOT_DIR, "benchmarks", "cec2017", "input_data")
CEC2020_DATA    = os.path.join(ROOT_DIR, "benchmarks", "cec2020", "input_data")
CEC2022_DATA    = os.path.join(ROOT_DIR, "benchmarks", "cec2022", "input_data")

# ── Experiment settings ───────────────────────────────────────────────────────
N_RUNS          = 50          # independent runs per function
MAX_FES         = 60_000      # function evaluations per run
DIMENSIONS      = [10, 30]    # tested dimensions for CEC 2014/2017
DIMENSIONS_2020 = [5, 10, 15, 20]  # CEC-2020 dimensions
DIMENSIONS_2022 = [10, 20]    # CEC-2022 dimensions
BASE_SEED       = 42          # seeds = BASE_SEED + run_index

# ── Parallelism ───────────────────────────────────────────────────────────────
# Change this ONE line to control how many CPU cores are used.
# None  = use all available cores minus 1  (recommended, keeps PC responsive)
# 1     = single-threaded (for debugging)
# 8     = use exactly 8 cores
# -1    = same as None (all cores - 1)
N_WORKERS       = 15       # <- CHANGE THIS to limit CPU usage
POOL_CHUNKSIZE  = 4        # tasks per worker batch (reduces IPC overhead)


# ── Population sizes ──────────────────────────────────────────────────────────
POP_SIZE        = 50          # all algorithms

# ── EPTBO hyperparameters ─────────────────────────────────────────────────────
EPTBO_PARAMS = dict(
    pop_size     = 50,
    n_init       = 50,
    n_min        = 25,
    archive_size = 5,
    F            = 0.5,
    beta         = 1.5,
    epsilon_frac = 0.01,
)

# ── Algorithm registry ────────────────────────────────────────────────────────
# PTBO and EPTBO always first for direct comparison
ALGO_ORDER = ["EPTBO", "PTBO", "GWO", "WOA", "SSA", "MFO", "HHO", "ARO", "DBO"]

def get_algorithms():
    from algorithms.ptbo import PTBO
    from algorithms.eptbo import EPTBO
    from algorithms.competitors.gwo import GWO
    from algorithms.competitors.woa import WOA
    from algorithms.competitors.ssa import SSA
    from algorithms.competitors.mfo import MFO
    from algorithms.competitors.hho import HHO
    from algorithms.competitors.aro import ARO
    from algorithms.competitors.dbo import DBO

    return {
        "EPTBO": (EPTBO, dict(**EPTBO_PARAMS)),
        "PTBO":  (PTBO,  dict(pop_size=POP_SIZE)),
        "GWO":   (GWO,   dict(pop_size=POP_SIZE)),
        "WOA":   (WOA,   dict(pop_size=POP_SIZE)),
        "SSA":   (SSA,   dict(pop_size=POP_SIZE)),
        "MFO":   (MFO,   dict(pop_size=POP_SIZE)),
        "HHO":   (HHO,   dict(pop_size=POP_SIZE)),
        "ARO":   (ARO,   dict(pop_size=POP_SIZE)),
        "DBO":   (DBO,   dict(pop_size=POP_SIZE)),
    }

# ── Statistical settings ──────────────────────────────────────────────────────
ALPHA           = 0.05        # significance level for Wilcoxon test

# ── Plot settings ─────────────────────────────────────────────────────────────
PLOT_DPI        = 150
CONVERGENCE_FUNCS_TO_PLOT = [1, 3, 5, 8, 12, 17, 22, 25, 28]

# ── Plot styles — EPTBO & PTBO get most prominent styles ──────────────────────
ALGO_STYLES = {
    "EPTBO": dict(color="#E63946", lw=2.5, ls="-",  marker="o", ms=5, zorder=10),
    "PTBO":  dict(color="#457B9D", lw=2.2, ls="--", marker="s", ms=5, zorder=9),
    "GWO":   dict(color="#2A9D8F", lw=1.5, ls="-.", marker="^", ms=4),
    "WOA":   dict(color="#264653", lw=1.5, ls=":",  marker="v", ms=4),
    "SSA":   dict(color="#E9C46A", lw=1.5, ls="-",  marker="D", ms=4),
    "MFO":   dict(color="#8338EC", lw=1.5, ls="--", marker="P", ms=4),
    "HHO":   dict(color="#3A86FF", lw=1.5, ls="-.", marker="X", ms=4),
    "ARO":   dict(color="#FB5607", lw=1.5, ls=":",  marker="*", ms=5),
    "DBO":   dict(color="#06D6A0", lw=1.5, ls="-",  marker="h", ms=4),
}

# Create output directories on import
for _d in [RESULTS_RAW_DIR, RESULTS_TAB_DIR, RESULTS_FIG_DIR]:
    os.makedirs(_d, exist_ok=True)
