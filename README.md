# EPTBO Research Project — Complete Guide

> **Enhanced Painting Training Based Optimization (EPTBO)**
> A comparative study against seven state-of-the-art nature-inspired algorithms
> on CEC-2014, CEC-2017, and engineering benchmark problems.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Repository Structure](#2-repository-structure)
3. [Algorithm Descriptions](#3-algorithm-descriptions)
   - 3.1 PTBO (baseline)
   - 3.2 EPTBO (proposed)
4. [Competitor Algorithms](#4-competitor-algorithms)
5. [Benchmark Functions](#5-benchmark-functions)
6. [Experimental Settings](#6-experimental-settings)
7. [File-by-File Build Guide](#7-file-by-file-build-guide)
8. [How to Run Everything](#8-how-to-run-everything)
9. [Expected Outputs](#9-expected-outputs)
10. [Statistical Analysis](#10-statistical-analysis)
11. [Dependency Installation](#11-dependency-installation)
12. [Troubleshooting](#13-troubleshooting)
13. [Citation](#14-citation)

---

## 1. Project Overview

This project implements and benchmarks **EPTBO**, an enhanced version of the
Painting Training Based Optimization algorithm (Amin & Dehghani, ETASR 2025).

EPTBO addresses three structural gaps in the original PTBO:

| Gap | Problem in PTBO | Fix in EPTBO |
|-----|----------------|--------------|
| G1 — Convergence trap | Single best-solution instructor + greedy selection locks the swarm into one basin | Elite archive (K members) used as multi-instructor pool |
| G2 — Blind walk | Phase 2 perturbation `(1-2r)*(t/T)` has no directional information | Differential mutation `F*(X_r1 - X_r2)` + Lévy-flight exploitation |
| G3 — Rigid schedule | Training coefficient `TC = r*(t/T)` is monotone and ignores population state | Diversity-driven adaptive TC; SA-style probabilistic acceptance; opposition-based re-diversification; linear population-size reduction |

The study compares EPTBO against **PTBO + 7 recent algorithms** across:
- CEC-2014 (30 functions, dim = 10 / 30)
- CEC-2017 (29 functions, dim = 10 / 30)
- 4–5 classical engineering design problems

Performance metrics: **Mean, Std-Dev, Rank** (per function), **Convergence curves**, **Wilcoxon rank-sum test** (α = 0.05).

---

## 2. Repository Structure

```
project_root/
│
├── algorithms/
│   ├── ptbo.py               # Original PTBO (baseline)
│   ├── eptbo.py              # Proposed EPTBO
│   ├── competitors/
│   │   ├── gwo.py            # Grey Wolf Optimizer
│   │   ├── woa.py            # Whale Optimization Algorithm
│   │   ├── ssa.py            # Salp Swarm Algorithm
│   │   ├── mfo.py            # Moth-Flame Optimization
│   │   ├── hho.py            # Harris Hawks Optimization
│   │   ├── aro.py            # Artificial Rabbit Optimization
│   │   └── dbo.py            # Dung Beetle Optimizer
│   └── base_optimizer.py     # Shared abstract base class
│
├── benchmarks/
│   ├── cec2014/
│   │   ├── cec2014_functions.py   # F1–F30 pure-Python implementations
│   │   └── input_data/            # Rotation matrices & shift vectors (downloaded)
│   ├── cec2017/
│   │   ├── cec2017_functions.py   # F1–F29
│   │   └── input_data/
│   └── engineering/
│       └── engineering_problems.py  # Tension spring, Pressure vessel, etc.
│
├── experiments/
│   ├── run_cec2014.py         # Main runner for CEC-2014
│   ├── run_cec2017.py         # Main runner for CEC-2017
│   ├── run_engineering.py     # Main runner for engineering problems
│   └── config.py              # Central experiment configuration
│
├── analysis/
│   ├── statistics.py          # Mean, std-dev, Wilcoxon, ranking
│   ├── tables.py              # LaTeX / CSV table generators
│   └── plots.py               # Convergence curves & box plots
│
├── results/
│   ├── raw/                   # Raw numpy arrays (.npy) per run
│   ├── tables/                # CSV + LaTeX tables
│   └── figures/               # PNG convergence curves
│
├── prompts/                   # Detailed build prompts (this folder)
│   ├── 01_base_optimizer.md
│   ├── 02_competitor_algorithms.md
│   ├── 03_cec2014_benchmarks.md
│   ├── 04_cec2017_benchmarks.md
│   ├── 05_engineering_problems.md
│   ├── 06_experiment_config.md
│   ├── 07_run_experiments.md
│   ├── 08_statistics_analysis.md
│   ├── 09_tables.md
│   ├── 10_plots.md
│   └── 11_master_runner.md
│
├── requirements.txt
└── README.md                  # ← you are here
```

---

## 3. Algorithm Descriptions

### 3.1 PTBO — Painting Training Based Optimization (Baseline)

**Source:** `algorithms/ptbo.py`

PTBO mimics a painting class: students (candidate solutions) learn from one
instructor (global best). Two phases per iteration:

**Phase 1 — Education/Exploration**
```
TC(t) = r_normal * (t / T)          # Eq. 4
x_new = x + TC(t) * (I - x)         # Eq. 5  (I = global best)
Accept if f(x_new) < f(x)           # Eq. 6  greedy
```

**Phase 2 — Personal Skill/Exploitation**
```
x_new = x + (1 - 2r) * (t / T)     # Eq. 7
Accept if f(x_new) < f(x)           # Eq. 8  greedy
```

**Known limitations (addressed by EPTBO):**
- Single instructor → premature convergence
- Phase 2 perturbation has no directional bias → random walk
- TC schedule is monotone and population-blind

---

### 3.2 EPTBO — Enhanced PTBO (Proposed)

**Source:** `algorithms/eptbo.py`

Five targeted enhancements:

#### Enhancement 1: Elite Archive (Gap G1)
An archive of K best distinct solutions (diversity-checked via distance ε) is
maintained throughout the run. Each agent draws a random archive member as its
instructor rather than always using the single global best.

```python
k = rng.integers(0, K)
I_k = archive[k]
x_new = x + TC * (I_k - x)
```

#### Enhancement 2: Diversity-Adaptive Training Coefficient (Gap G3)
TC is scaled by the real-time diversity ratio so that a converging swarm
explores more aggressively:

```
div_ratio = diversity(X_t) / diversity_max
TC = r_normal * (1 - div_ratio)
```
When diversity is high (early), TC is small (fine-tune).
When diversity collapses (late), TC grows (push away).

#### Enhancement 3: Differential Mutation + Lévy Flight (Gap G2)
Phase 2 replaces the blind walk with two information-rich components:

```
diff      = F * (X_r1 - X_r2)              # directional gradient
levy_step = L(beta) * (x - best_x) * (t/T) # exploit best, scaled by time
x_new     = x + diff + levy_step
```

Lévy flights produce occasional large jumps, helping escape local optima.

#### Enhancement 4: SA-Style Acceptance (Gap G1 extension)
Both phases use a probabilistic acceptance rule:

```
if f_new < f_old  → always accept
else              → accept with prob exp(-(f_new - f_old) / T_SA)
```
Temperature `T_SA = T0 * (1 - t/T_max)` cools linearly.

#### Enhancement 5: Opposition-Based Re-diversification
Agents that improve in neither phase undergo opposition:

```
x_opp = lb + ub - x
accept x_opp if f(x_opp) < f(x)
```

#### Enhancement 6: Linear Population-Size Reduction (LPSR)
Population shrinks from N_init to N_min over the run, concentrating
evaluations on the best candidates as the search converges.

```
N(t) = round(N_init + (N_min - N_init) * (t / T_max))
```

---

## 4. Competitor Algorithms

All 7 competitors use the same abstract interface (`BaseOptimizer`).
Each is implemented from its original paper with default hyperparameters.

| # | Algorithm | Full Name | Year | Reference |
|---|-----------|-----------|------|-----------|
| 1 | GWO | Grey Wolf Optimizer | 2014 | Mirjalili et al., Adv. Eng. Software |
| 2 | WOA | Whale Optimization Algorithm | 2016 | Mirjalili & Lewis, Adv. Eng. Software |
| 3 | SSA | Salp Swarm Algorithm | 2017 | Mirjalili et al., Adv. Eng. Software |
| 4 | MFO | Moth-Flame Optimization | 2015 | Mirjalili, KBS |
| 5 | HHO | Harris Hawks Optimization | 2019 | Heidari et al., FGCS |
| 6 | ARO | Artificial Rabbit Optimization | 2022 | Wang et al., EngApp AI |
| 7 | DBO | Dung Beetle Optimizer | 2023 | Xue & Shen, J. Supercomputing |

---

## 5. Benchmark Functions

### CEC-2014 (F1–F30, dim = 10 or 30)

| Group | Functions | Type |
|-------|-----------|------|
| Unimodal | F1–F3 | Rotated, shifted |
| Simple multimodal | F4–F16 | Rotated, shifted, hybrid |
| Hybrid | F17–F22 | Composites of unimodal+multimodal |
| Composition | F23–F30 | Weighted composition |

Bounds: `[-100, 100]^D`. Optimum shifted to random position.
Data files (rotation matrices, shift vectors) downloaded from:
`https://github.com/P-N-Suganthan/2014-IEEE-CEC-Special-Session-and-Competition`

### CEC-2017 (F1–F29, dim = 10 or 30)

Similar structure. Uses updated rotation and shuffle arrays.
Data from:
`https://github.com/P-N-Suganthan/CEC2017-BoundedOptimization`

### Engineering Problems (4–5 problems)

| Problem | Variables | Constraints |
|---------|-----------|-------------|
| Tension/Compression Spring | 3 | 4 inequality |
| Pressure Vessel Design | 4 | 4 inequality |
| Welded Beam Design | 4 | 7 inequality |
| Speed Reducer | 7 | 11 inequality |
| Cantilever Beam (optional) | 5 | 1 inequality |

Constraints handled via static penalty: `f_pen = f + sum(penalty_i)`.

---

## 6. Experimental Settings

| Parameter | Value |
|-----------|-------|
| Max function evaluations | 60,000 per function per run |
| Independent runs | 50 |
| Population size (PTBO/EPTBO) | 50 (EPTBO reduces to 25 via LPSR) |
| Dimensions tested | 10, 30 |
| Statistical test | Wilcoxon rank-sum, α = 0.05 |
| EPTBO archive size K | 5 |
| EPTBO mutation factor F | 0.5 |
| EPTBO Lévy index β | 1.5 |

**FEs → iterations mapping:**
```
max_iter = FEs / population_size = 60000 / 50 = 1200
```
For EPTBO with LPSR, use the actual evaluations counter (not iteration count)
to ensure exactly 60,000 FEs.

---

## 7. File-by-File Build Guide

Each file in `prompts/` contains a self-contained specification for one
module. Read the prompt file, implement the module, then verify with the
test snippet at the bottom of each prompt.

| Prompt File | Implements | Est. Lines |
|-------------|-----------|-----------|
| `01_base_optimizer.md` | `algorithms/base_optimizer.py` | ~60 |
| `02_competitor_algorithms.md` | all 7 `algorithms/competitors/*.py` | ~700 |
| `03_cec2014_benchmarks.md` | `benchmarks/cec2014/cec2014_functions.py` | ~500 |
| `04_cec2017_benchmarks.md` | `benchmarks/cec2017/cec2017_functions.py` | ~500 |
| `05_engineering_problems.md` | `benchmarks/engineering/engineering_problems.py` | ~200 |
| `06_experiment_config.md` | `experiments/config.py` | ~80 |
| `07_run_experiments.md` | `experiments/run_cec2014.py`, `run_cec2017.py`, `run_engineering.py` | ~300 |
| `08_statistics_analysis.md` | `analysis/statistics.py` | ~150 |
| `09_tables.md` | `analysis/tables.py` | ~200 |
| `10_plots.md` | `analysis/plots.py` | ~200 |
| `11_master_runner.md` | `run_all.py` | ~80 |

**Recommended build order:** 01 → 02 → 03 → 04 → 05 → 06 → 07 → 08 → 09 → 10 → 11

---

## 8. How to Run Everything

### Step 1 — Install dependencies
```bash
pip install numpy scipy matplotlib pandas openpyxl tqdm
```

### Step 2 — Download CEC data files
```bash
python benchmarks/cec2014/download_data.py
python benchmarks/cec2017/download_data.py
```

### Step 3 — Run all experiments
```bash
python run_all.py --suite cec2014 --dim 10
python run_all.py --suite cec2014 --dim 30
python run_all.py --suite cec2017 --dim 10
python run_all.py --suite cec2017 --dim 30
python run_all.py --suite engineering
```

Each command saves raw results to `results/raw/`.

### Step 4 — Generate tables and figures
```bash
python analysis/tables.py
python analysis/plots.py
```

Outputs go to `results/tables/` and `results/figures/`.

### Step 5 — Run Wilcoxon tests
```bash
python analysis/statistics.py
```

Prints a summary table and saves `results/tables/wilcoxon.csv`.

---

## 9. Expected Outputs

### Tables (in `results/tables/`)

- `cec2014_d10_results.csv` — Mean ± Std, Rank per function
- `cec2014_d30_results.csv`
- `cec2017_d10_results.csv`
- `cec2017_d30_results.csv`
- `engineering_results.csv`
- `wilcoxon_cec2014_d10.csv` — W+/W−/p-value vs each competitor
- `wilcoxon_cec2017_d30.csv`
- `rank_summary.csv` — Average rank across all functions per algorithm

### Figures (in `results/figures/`)

- `convergence_cec2014_F{i}_d{d}.png` — One curve per function (9 algorithms)
- `convergence_cec2017_F{i}_d{d}.png`
- `boxplot_engineering.png` — Box plots per engineering problem
- `radar_rank.png` — Radar chart of average ranks

---

## 10. Statistical Analysis

### Wilcoxon Rank-Sum Test

For each function, compare the 50 best-of-run values of EPTBO against each
competitor using a two-sided Wilcoxon rank-sum test at α = 0.05.

Report format (per table row):
```
W+ = wins, W- = losses, p-value (bold if significant)
```

### Ranking

For each function, rank all 9 algorithms (1 = best mean). Report:
- Per-function rank in result tables
- Average rank across all functions (Friedman-style summary)

---

## 11. Dependency Installation

```
numpy>=1.24
scipy>=1.10
matplotlib>=3.7
pandas>=2.0
openpyxl>=3.1
tqdm>=4.65
```

Install with:
```bash
pip install -r requirements.txt
```

No MATLAB or C extensions required. All CEC functions are implemented in
pure Python/NumPy.

---

## 12. Troubleshooting

**Q: CEC data files not found.**
Run `python benchmarks/cec2014/download_data.py`. If GitHub download fails,
manually place the `.txt` rotation/shift files in `benchmarks/cec2014/input_data/`.

**Q: Wilcoxon test throws `ValueError: All numbers are identical`.**
This means one algorithm returned the same value on all 50 runs (stuck).
The test is skipped for that pair and marked `N/A`.

**Q: Results differ between runs.**
Each experiment runner accepts `--seed INT`. For full reproducibility, set a
fixed seed. Results in the paper used seed = 42.

**Q: Memory error on CEC-2017 D=30 with 50 runs.**
Reduce `--n_jobs` to 1 to disable parallelism: `python run_all.py --n_jobs 1`.

---

## 13. Citation

If you use this code, please cite the original PTBO paper:

```
@article{amin2025ptbo,
  title   = {Painting Training Based Optimization},
  author  = {Amin, ... and Dehghani, ...},
  journal = {Engineering, Technology \& Applied Science Research (ETASR)},
  volume  = {15},
  number  = {2},
  year    = {2025}
}
```

And the EPTBO extension (your work):
```
@article{yourname2025eptbo,
  title   = {Enhanced Painting Training Based Optimization},
  author  = {Your Name},
  year    = {2025}
}
```
