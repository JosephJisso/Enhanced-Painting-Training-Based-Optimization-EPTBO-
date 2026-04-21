"""
Run all 9 algorithms on the 5 engineering design problems (parallelised).

Usage:
    python experiments/run_engineering.py
    python experiments/run_engineering.py --workers 8
    python experiments/run_engineering.py --force
"""

import argparse
import sys
import os
import multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.config import *
from experiments.runner_utils import run_engineering
from benchmarks.engineering.engineering_problems import get_engineering_suite


def main():
    parser = argparse.ArgumentParser(description="Run engineering experiments")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--workers", type=int, default=None,
                        help=f"CPU cores to use (default: all {mp.cpu_count()} - 1)")
    args = parser.parse_args()

    suite = get_engineering_suite()
    algo_dict = get_algorithms()

    print(f"\n{'='*60}")
    print(f"  Engineering  |  {len(suite)} problems  |  {N_RUNS} runs")
    print(f"  Algorithms:  {', '.join(algo_dict.keys())}")
    print(f"  Workers:     {args.workers or mp.cpu_count() - 1} / {mp.cpu_count()} cores")
    print(f"{'='*60}\n")

    run_engineering(suite, algo_dict, N_RUNS, MAX_FES, BASE_SEED,
                    RESULTS_RAW_DIR, force=args.force, n_workers=args.workers)


if __name__ == "__main__":
    main()
