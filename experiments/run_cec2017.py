"""
Run all 9 algorithms on CEC-2017 (F1-F29, skip F2) for specified dimension.

Usage:
    python experiments/run_cec2017.py --dim 10
    python experiments/run_cec2017.py --dim 30 --workers 12
"""

import argparse
import sys
import os
import multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.config import *
from experiments.runner_utils import run_suite
from benchmarks.cec2017.cec2017_functions import get_cec2017_suite


def main():
    parser = argparse.ArgumentParser(description="Run CEC-2017 experiments")
    parser.add_argument("--dim", type=int, default=10, choices=[10, 30])
    parser.add_argument("--funcs", nargs="+", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--workers", type=int, default=None,
                        help=f"CPU cores to use (default: all {mp.cpu_count()} - 1)")
    args = parser.parse_args()

    suite = get_cec2017_suite(dim=args.dim, data_dir=CEC2017_DATA)
    if args.funcs:
        suite = [f for f in suite if f.func_num in args.funcs]

    algo_dict = get_algorithms()

    print(f"\n{'='*60}")
    print(f"  CEC-2017  |  D={args.dim}  |  {len(suite)} functions  |  {N_RUNS} runs")
    print(f"  Algorithms: {', '.join(algo_dict.keys())}")
    print(f"  Workers:    {args.workers or mp.cpu_count() - 1} / {mp.cpu_count()} cores")
    print(f"{'='*60}\n")

    run_suite(suite, algo_dict, N_RUNS, MAX_FES, BASE_SEED,
              RESULTS_RAW_DIR, "cec2017", f"d{args.dim}",
              force=args.force, n_workers=args.workers, data_dir=CEC2017_DATA)


if __name__ == "__main__":
    main()
