"""
Run all 9 algorithms on CEC-2014 (F1-F30) for specified dimension.

Usage:
    python experiments/run_cec2014.py --dim 10
    python experiments/run_cec2014.py --dim 30
    python experiments/run_cec2014.py --dim 10 --funcs 1 5 10
    python experiments/run_cec2014.py --dim 10 --force
    python experiments/run_cec2014.py --dim 10 --workers 8
"""

import argparse
import sys
import os
import multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.config import *
from experiments.runner_utils import run_suite
from benchmarks.cec2014.cec2014_functions import get_cec2014_suite


def main():
    parser = argparse.ArgumentParser(description="Run CEC-2014 experiments")
    parser.add_argument("--dim", type=int, default=10, choices=[10, 30])
    parser.add_argument("--funcs", nargs="+", type=int, default=None,
                        help="Subset of function indices to run (1-30)")
    parser.add_argument("--force", action="store_true",
                        help="Re-run even if results exist")
    parser.add_argument("--workers", type=int, default=None,
                        help=f"CPU cores to use (default: all {mp.cpu_count()} - 1)")
    args = parser.parse_args()

    suite = get_cec2014_suite(dim=args.dim, data_dir=CEC2014_DATA)
    if args.funcs:
        suite = [f for f in suite if f.func_num in args.funcs]

    algo_dict = get_algorithms()

    print(f"\n{'='*60}")
    print(f"  CEC-2014  |  D={args.dim}  |  {len(suite)} functions  |  {N_RUNS} runs")
    print(f"  Algorithms: {', '.join(algo_dict.keys())}")
    print(f"  Workers:    {args.workers or mp.cpu_count() - 1} / {mp.cpu_count()} cores")
    print(f"{'='*60}\n")

    run_suite(suite, algo_dict, N_RUNS, MAX_FES, BASE_SEED,
              RESULTS_RAW_DIR, "cec2014", f"d{args.dim}",
              force=args.force, n_workers=args.workers, data_dir=CEC2014_DATA)


if __name__ == "__main__":
    main()
