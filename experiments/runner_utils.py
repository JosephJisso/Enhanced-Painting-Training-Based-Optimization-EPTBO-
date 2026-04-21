"""
experiments/runner_utils.py
Shared experiment runner logic.

Parallelism strategy:
  ONE persistent pool per suite, ALL (func x algo x run) tasks submitted
  together. This keeps every worker busy at all times — no idle gaps
  between function/algorithm pairs.
"""

import numpy as np
import traceback
import multiprocessing as mp
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm

# Default worker count from config (overridden per-runner with --workers)
try:
    from experiments.config import N_WORKERS as _CONFIG_N_WORKERS
    from experiments.config import POOL_CHUNKSIZE as _CHUNKSIZE
except ImportError:
    _CONFIG_N_WORKERS = None
    _CHUNKSIZE = 1


# ─── Worker functions (top-level — required for pickling on Windows) ──────────

def _run_single(args):
    """
    Run ONE algorithm on ONE function for ONE seed.
    Returns: (suite_name, dim_tag, func_label, algo_name, run_idx, error, history)
    """
    (suite_name, func_idx, dim, data_dir,
     algo_name, AlgoClass, algo_kwargs,
     max_fes, seed, run_idx, func_label, f_opt) = args

    f_obj = _make_func(suite_name, func_idx, dim, data_dir)

    try:
        lb = f_obj.lb if hasattr(f_obj, 'lb') else np.full(dim, f_obj.bounds[0])
        ub = f_obj.ub if hasattr(f_obj, 'ub') else np.full(dim, f_obj.bounds[1])

        opt = AlgoClass(
            obj_func=f_obj, dim=dim, lb=lb, ub=ub,
            max_fes=max_fes, seed=seed, **algo_kwargs
        )
        _, best_f, history = opt.optimize()
        error = (best_f - f_opt) if f_opt is not None else best_f
        return (suite_name, func_label, algo_name, run_idx, error, history)

    except Exception:
        traceback.print_exc()
        return (suite_name, func_label, algo_name, run_idx, np.nan, [])


def _run_single_engineering(args):
    """Run ONE algorithm on ONE engineering problem for ONE seed."""
    (prob_name, algo_name, AlgoClass, algo_kwargs, max_fes, seed, run_idx) = args
    try:
        prob = _make_eng_prob(prob_name)
        opt = AlgoClass(
            obj_func=prob, dim=prob.dim, lb=prob.lb, ub=prob.ub,
            max_fes=max_fes, seed=seed, **algo_kwargs
        )
        _, best_f, history = opt.optimize()
        return (prob_name, algo_name, run_idx, best_f, history)
    except Exception:
        traceback.print_exc()
        return (prob_name, algo_name, run_idx, float('nan'), [])


def _make_func(suite_name, func_idx, dim, data_dir):
    """Re-create benchmark function object inside worker process."""
    s = suite_name.lower()
    if "cec2014" in s:
        from benchmarks.cec2014.cec2014_functions import CEC2014
        return CEC2014(func_idx, dim, data_dir)
    elif "cec2017" in s:
        from benchmarks.cec2017.cec2017_functions import CEC2017
        return CEC2017(func_idx, dim, data_dir)
    elif "cec2020" in s:
        from benchmarks.cec2020.cec2020_functions import CEC2020
        return CEC2020(func_idx, dim, data_dir)
    elif "cec2022" in s:
        from benchmarks.cec2022.cec2022_functions import CEC2022
        return CEC2022(func_idx, dim, data_dir)
    else:
        raise ValueError(f"Unknown suite: {suite_name}")


def _make_eng_prob(prob_name):
    from benchmarks.engineering.engineering_problems import (
        TensionSpring, PressureVessel, WeldedBeam,
        SpeedReducer, CantileverBeam
    )
    return {
        "TensionSpring":  TensionSpring,
        "PressureVessel": PressureVessel,
        "WeldedBeam":     WeldedBeam,
        "SpeedReducer":   SpeedReducer,
        "CantileverBeam": CantileverBeam,
    }[prob_name]()


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _get_n_workers(n_workers):
    """Priority: caller arg > config N_WORKERS > all cores - 1"""
    avail = mp.cpu_count()
    chosen = n_workers if n_workers is not None else _CONFIG_N_WORKERS
    if chosen is None or chosen < 0:
        return max(1, avail - 1)
    return min(int(chosen), avail)


# ─── Main API ─────────────────────────────────────────────────────────────────

def run_suite(suite, algo_dict, n_runs, max_fes, base_seed,
              raw_dir, suite_name, dim_tag, force=False,
              n_workers=None, data_dir=None):
    """
    Run all algorithms on a benchmark suite.

    Uses ONE persistent pool for the entire suite.
    All (func x algo x run) tasks are submitted together so workers
    are never idle between function/algorithm pairs.
    """
    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)

    n_procs    = _get_n_workers(n_workers)
    algo_names = list(algo_dict.keys())

    print(f"  >> Using {n_procs}/{mp.cpu_count()} CPU cores")

    # ── Build the full task list ──────────────────────────────────────────────
    #    Skip pairs where results already exist (resume-friendly)
    all_tasks  = []
    pair_meta  = {}   # (func_label, algo_name) -> {f_opt, dim, _data_dir, errors[]}

    for f_obj in suite:
        func_num   = f_obj.func_num if hasattr(f_obj, 'func_num') else 0
        func_label = f"F{func_num:02d}" if isinstance(func_num, int) else str(func_num)
        dim        = f_obj.dim
        f_opt      = f_obj.f_opt if hasattr(f_obj, 'f_opt') else None
        _data_dir  = data_dir
        if _data_dir is None and hasattr(f_obj, '_loader'):
            _data_dir = str(f_obj._loader.data_dir)

        for algo_name in algo_names:
            errors_file = (raw_path /
                f"{suite_name}_{dim_tag}_{func_label}_{algo_name}_errors.npy")

            if errors_file.exists() and not force:
                continue   # already done — skip

            AlgoClass, algo_kwargs = algo_dict[algo_name]

            pair_meta[(func_label, algo_name)] = {
                "f_opt": f_opt, "errors": [np.nan] * n_runs
            }

            for run in range(n_runs):
                all_tasks.append((
                    suite_name, func_num, dim, _data_dir,
                    algo_name, AlgoClass, algo_kwargs,
                    max_fes, base_seed + run, run, func_label, f_opt
                ))

    if not all_tasks:
        print(f"  All results exist for {suite_name} {dim_tag} — skipping.")
        return

    total_tasks = len(all_tasks)
    completed_pairs = set()

    print(f"  Tasks: {total_tasks} runs  "
          f"({len(pair_meta)} pairs x {n_runs} runs)")

    # ── One pool, all tasks submitted at once ─────────────────────────────────
    with mp.Pool(processes=n_procs) as pool:
        pbar = tqdm(total=total_tasks,
                    desc=f"{suite_name} {dim_tag}",
                    unit="run")

        for result in pool.imap_unordered(_run_single, all_tasks,
                                          chunksize=_CHUNKSIZE):
            _sname, func_label, algo_name, run_idx, error, history = result

            # Store error
            pair_meta[(func_label, algo_name)]["errors"][run_idx] = error

            # Save history file
            if history:
                hist_file = (raw_path /
                    f"{suite_name}_{dim_tag}_{func_label}_{algo_name}"
                    f"_run{run_idx}.npy")
                np.save(hist_file, np.array(history))

            pbar.update(1)

            # If all runs for this pair done → save errors file + print
            errs = pair_meta[(func_label, algo_name)]["errors"]
            if (func_label, algo_name) not in completed_pairs and \
               not any(np.isnan(e) for e in errs):
                completed_pairs.add((func_label, algo_name))
                errors_file = (raw_path /
                    f"{suite_name}_{dim_tag}_{func_label}_{algo_name}_errors.npy")
                np.save(errors_file, np.array(errs))
                mean_e = np.nanmean(errs)
                std_e  = np.nanstd(errs)
                tqdm.write(f"  {func_label} | {algo_name:6s} | "
                           f"mean={mean_e:.3e}  std={std_e:.3e}")

        pbar.close()

    # Final save for any pairs with NaN runs (edge case: crash recovery)
    for (func_label, algo_name), meta in pair_meta.items():
        if (func_label, algo_name) not in completed_pairs:
            errs = meta["errors"]
            errors_file = (raw_path /
                f"{suite_name}_{dim_tag}_{func_label}_{algo_name}_errors.npy")
            np.save(errors_file, np.array(errs))


def run_engineering(suite, algo_dict, n_runs, max_fes, base_seed,
                    raw_dir, force=False, n_workers=None):
    """Run engineering problems — one pool, all tasks at once."""
    raw_path   = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)
    n_procs    = _get_n_workers(n_workers)
    algo_names = list(algo_dict.keys())

    print(f"  >> Using {n_procs}/{mp.cpu_count()} CPU cores")

    all_tasks = []
    pair_meta = {}

    for prob in suite:
        for algo_name in algo_names:
            errors_file = raw_path / f"engineering_{prob.name}_{algo_name}_errors.npy"
            if errors_file.exists() and not force:
                continue

            AlgoClass, algo_kwargs = algo_dict[algo_name]
            pair_meta[(prob.name, algo_name)] = [np.nan] * n_runs

            for run in range(n_runs):
                all_tasks.append((
                    prob.name, algo_name, AlgoClass, algo_kwargs,
                    max_fes, base_seed + run, run
                ))

    if not all_tasks:
        print("  All engineering results exist — skipping.")
        return

    completed_pairs = set()

    with mp.Pool(processes=n_procs) as pool:
        pbar = tqdm(total=len(all_tasks), desc="Engineering", unit="run")

        for result in pool.imap_unordered(_run_single_engineering, all_tasks,
                                          chunksize=_CHUNKSIZE):
            prob_name, algo_name, run_idx, best_f, history = result
            pair_meta[(prob_name, algo_name)][run_idx] = best_f

            if history:
                hist_file = (raw_path /
                    f"engineering_{prob_name}_{algo_name}_run{run_idx}.npy")
                np.save(hist_file, np.array(history))

            pbar.update(1)

            # Save completed pairs
            errs = pair_meta[(prob_name, algo_name)]
            if (prob_name, algo_name) not in completed_pairs and \
               not any(np.isnan(e) for e in errs):
                completed_pairs.add((prob_name, algo_name))
                np.save(raw_path / f"engineering_{prob_name}_{algo_name}_errors.npy",
                        np.array(errs))
                tqdm.write(f"  {prob_name:20s} | {algo_name:6s} | "
                           f"mean={np.nanmean(errs):.3e}")

        pbar.close()

    # Edge-case final save
    for (pn, an), errs in pair_meta.items():
        if (pn, an) not in completed_pairs:
            np.save(raw_path / f"engineering_{pn}_{an}_errors.npy",
                    np.array(errs))
