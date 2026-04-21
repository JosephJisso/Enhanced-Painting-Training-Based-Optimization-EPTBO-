"""
Run all 9 algorithms on CEC-2020 (F1-F10) for specified dimension.

Usage:
    python experiments/run_cec2020.py --dim 10
    python experiments/run_cec2020.py --dim 15 --workers 12
"""

import argparse
import sys
import os
import multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.config import *
from experiments.runner_utils import run_suite
from benchmarks.cec2020.cec2020_functions import get_cec2020_suite

CEC2020_DATA = os.path.join(ROOT_DIR, "benchmarks", "cec2020", "input_data")


def main():
    parser = argparse.ArgumentParser(description="Run CEC-2020 experiments")
    parser.add_argument("--dim", type=int, default=10, choices=[5, 10, 15, 20])
    parser.add_argument("--funcs", nargs="+", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--workers", type=int, default=None,
                        help=f"CPU cores to use (default: all {mp.cpu_count()} - 1)")
    args = parser.parse_args()

    suite = get_cec2020_suite(dim=args.dim, data_dir=CEC2020_DATA)
    if args.funcs:
        suite = [f for f in suite if f.func_num in args.funcs]

    algo_dict = get_algorithms()

    print(f"\n{'='*60}")
    print(f"  CEC-2020  |  D={args.dim}  |  {len(suite)} functions  |  {N_RUNS} runs")
    print(f"  Algorithms: {', '.join(algo_dict.keys())}")
    print(f"  Workers:    {args.workers or mp.cpu_count() - 1} / {mp.cpu_count()} cores")
    print(f"{'='*60}\n")

    run_suite(suite, algo_dict, N_RUNS, MAX_FES, BASE_SEED,
              RESULTS_RAW_DIR, "cec2020", f"d{args.dim}",
              force=args.force, n_workers=args.workers, data_dir=CEC2020_DATA)


if __name__ == "__main__":
    main()
