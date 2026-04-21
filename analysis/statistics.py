"""
analysis/statistics.py
Load raw results and compute statistics, rankings, and Wilcoxon tests.
"""

import numpy as np
import pandas as pd
from scipy.stats import ranksums, rankdata
from pathlib import Path
import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.config import RESULTS_RAW_DIR, RESULTS_TAB_DIR, N_RUNS, ALPHA, ALGO_ORDER


def load_errors(suite_name, dim_tag, func_id, algo_name,
                raw_dir=RESULTS_RAW_DIR):
    """Load the (N_RUNS,) error array for one function × algorithm."""
    if isinstance(func_id, int):
        fname = f"{suite_name}_{dim_tag}_F{func_id:02d}_{algo_name}_errors.npy"
    else:
        fname = f"{suite_name}_{func_id}_{algo_name}_errors.npy"
    path = Path(raw_dir) / fname
    if not path.exists():
        return np.full(N_RUNS, np.nan)
    return np.load(path)


def compute_stats(suite_name, dim_tag, func_ids, algo_names):
    """Compute mean, std, rank per function per algorithm.
    
    Returns DataFrame with columns: func_id, algo, mean, std, rank
    """
    rows = []
    for fid in func_ids:
        means = {}
        for algo in algo_names:
            errs = load_errors(suite_name, dim_tag, fid, algo)
            means[algo] = np.nanmean(errs)

        # rank (1 = best = lowest mean)
        mean_vals = np.array([means[a] for a in algo_names])
        ranks = rankdata(mean_vals, method='min')

        for i, algo in enumerate(algo_names):
            errs = load_errors(suite_name, dim_tag, fid, algo)
            rows.append({
                'func_id': fid,
                'algorithm': algo,
                'mean': np.nanmean(errs),
                'std': np.nanstd(errs),
                'rank': int(ranks[i]),
                'best': np.nanmin(errs),
                'worst': np.nanmax(errs),
                'median': np.nanmedian(errs),
            })

    return pd.DataFrame(rows)


def wilcoxon_test(suite_name, dim_tag, func_ids, algo_names,
                  reference="EPTBO"):
    """Wilcoxon rank-sum test: reference vs each competitor."""
    competitors = [a for a in algo_names if a != reference]
    rows = []

    for fid in func_ids:
        ref_errs = load_errors(suite_name, dim_tag, fid, reference)
        ref_errs = ref_errs[~np.isnan(ref_errs)]

        for comp in competitors:
            comp_errs = load_errors(suite_name, dim_tag, fid, comp)
            comp_errs = comp_errs[~np.isnan(comp_errs)]

            if len(ref_errs) < 2 or len(comp_errs) < 2:
                rows.append({
                    'func_id': fid, 'competitor': comp,
                    'statistic': np.nan, 'p_value': np.nan,
                    'significant': False, 'winner': 'N/A'
                })
                continue

            try:
                stat, p = ranksums(ref_errs, comp_errs)
                sig = p < ALPHA
                if sig:
                    winner = reference if np.mean(ref_errs) < np.mean(comp_errs) else comp
                else:
                    winner = 'tie'
            except Exception:
                stat, p, sig, winner = np.nan, np.nan, False, 'N/A'

            rows.append({
                'func_id': fid, 'competitor': comp,
                'statistic': stat, 'p_value': p,
                'significant': sig, 'winner': winner
            })

    return pd.DataFrame(rows)


def wilcoxon_summary(wilcoxon_df, reference="EPTBO"):
    """Aggregate W+/W-/ties per competitor."""
    competitors = wilcoxon_df['competitor'].unique()
    rows = []
    for comp in competitors:
        sub = wilcoxon_df[wilcoxon_df['competitor'] == comp]
        w_plus = int(np.sum(sub['winner'] == reference))
        w_minus = int(np.sum(sub['winner'] == comp))
        ties = int(np.sum(sub['winner'] == 'tie'))
        na_count = int(np.sum(sub['winner'] == 'N/A'))
        rows.append({
            'competitor': comp,
            'W+ (EPTBO wins)': w_plus,
            'W- (EPTBO losses)': w_minus,
            'ties': ties,
            'N/A': na_count,
        })
    return pd.DataFrame(rows)


def average_rank(stats_df, algo_names):
    """Return average rank per algorithm."""
    ranks = {}
    for algo in algo_names:
        sub = stats_df[stats_df['algorithm'] == algo]
        ranks[algo] = sub['rank'].mean()
    return pd.Series(ranks, name='avg_rank').sort_values()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", required=True,
                        choices=["cec2014", "cec2017", "cec2020", "cec2022", "engineering"])
    parser.add_argument("--dim", type=int, default=10, choices=[5, 10, 15, 20, 30])
    args = parser.parse_args()

    algo_names = ALGO_ORDER
    dim_tag = f"d{args.dim}"

    # discover function ids from files
    raw_path = Path(RESULTS_RAW_DIR)
    if args.suite == "engineering":
        patterns = list(raw_path.glob("engineering_*_EPTBO_errors.npy"))
        func_ids = [p.name.split("_")[1] for p in patterns]
        dim_tag = ""
    else:
        patterns = list(raw_path.glob(f"{args.suite}_{dim_tag}_F*_EPTBO_errors.npy"))
        func_ids = sorted(set(
            int(p.name.split("_F")[1].split("_")[0]) for p in patterns
        ))

    if not func_ids:
        print(f"No results found for {args.suite} {dim_tag}. Run experiments first.")
        return

    print(f"\n{'='*60}")
    print(f"  Statistics: {args.suite} {dim_tag}")
    print(f"  Functions: {len(func_ids)} | Algorithms: {len(algo_names)}")
    print(f"{'='*60}\n")

    # compute stats
    stats_df = compute_stats(args.suite, dim_tag, func_ids, algo_names)
    stats_file = Path(RESULTS_TAB_DIR) / f"{args.suite}_{dim_tag}_stats.csv"
    stats_df.to_csv(stats_file, index=False, float_format="%.6e")
    print(f"Saved: {stats_file}")

    # Wilcoxon test
    wilcoxon_df = wilcoxon_test(args.suite, dim_tag, func_ids, algo_names)
    wilcoxon_file = Path(RESULTS_TAB_DIR) / f"{args.suite}_{dim_tag}_wilcoxon.csv"
    wilcoxon_df.to_csv(wilcoxon_file, index=False, float_format="%.6e")
    print(f"Saved: {wilcoxon_file}")

    # summary
    summary = wilcoxon_summary(wilcoxon_df)
    print(f"\n--- EPTBO vs Competitors (Wilcoxon Summary) ---")
    print(summary.to_string(index=False))

    # average ranks
    avg = average_rank(stats_df, algo_names)
    print(f"\n--- Average Rank ---")
    print(avg.to_string())

    # PTBO vs EPTBO direct comparison
    ptbo_vs_eptbo = wilcoxon_df[wilcoxon_df['competitor'] == 'PTBO']
    eptbo_wins = int(np.sum(ptbo_vs_eptbo['winner'] == 'EPTBO'))
    ptbo_wins = int(np.sum(ptbo_vs_eptbo['winner'] == 'PTBO'))
    ties = int(np.sum(ptbo_vs_eptbo['winner'] == 'tie'))
    print(f"\n{'='*60}")
    print(f"  EPTBO vs PTBO DIRECT COMPARISON")
    print(f"  EPTBO wins: {eptbo_wins} | PTBO wins: {ptbo_wins} | Ties: {ties}")
    print(f"  EPTBO avg rank: {avg.get('EPTBO', 'N/A'):.2f}")
    print(f"  PTBO  avg rank: {avg.get('PTBO', 'N/A'):.2f}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
