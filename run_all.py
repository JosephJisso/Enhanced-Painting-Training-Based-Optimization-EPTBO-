"""
run_all.py — Single master runner for the EPTBO benchmarking project.

Results are saved automatically to:
  results/
    raw/        -- raw .npy files (one per algo/function/run)
    tables/     -- CSV + LaTeX tables
    figures/    -- PNG plots

Usage examples
--------------
# Full pipeline — experiments + analysis + plots (runs overnight)
    python run_all.py --all

# Run experiments only
    python run_all.py --all --no-analyze --no-plot

# Run a single suite (experiments + analysis + plots for that suite)
    python run_all.py --suite cec2014 --dim 10

# Re-run analysis/plots on existing results without re-running experiments
    python run_all.py --analyze
    python run_all.py --plot
    python run_all.py --analyze --plot

# Force re-run even if results already exist
    python run_all.py --all --force

# Override CPU cores for this run only
    python run_all.py --all --workers 4
"""

import argparse
import subprocess
import sys
import os
from pathlib import Path

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

# All (suite, dimension) combinations — D10 only (per assignment requirements)
ALL_SUITES = [
    ("cec2014", 10),
    ("cec2017", 10),
    ("cec2020", 10),
    ("cec2022", 10),
]

RESULTS_DIR = os.path.join(ROOT, "results")


def run_cmd(cmd, label=""):
    tag = f"[{label}] " if label else ""
    print(f"\n{tag}>>> {' '.join(str(c) for c in cmd)}")
    result = subprocess.run([str(c) for c in cmd], cwd=ROOT)
    if result.returncode != 0:
        print(f"  WARNING: exited with code {result.returncode}")
    return result


def print_banner(title):
    print(f"\n{'='*62}")
    print(f"  {title}")
    print(f"{'='*62}")


# ── Phase 1: Run Experiments ──────────────────────────────────────

def run_experiments(targets, run_engineering, force, workers_flag):
    py = sys.executable
    print_banner("PHASE 1 — Running Experiments")

    for suite, dim in targets:
        extra = ["--force"] if force else []
        if workers_flag:
            extra += ["--workers", str(workers_flag)]
        run_cmd(
            [py, os.path.join("experiments", f"run_{suite}.py"),
             "--dim", str(dim)] + extra,
            label=f"{suite} D{dim}"
        )

    if run_engineering:
        extra = ["--force"] if force else []
        if workers_flag:
            extra += ["--workers", str(workers_flag)]
        run_cmd(
            [py, os.path.join("experiments", "run_engineering.py")] + extra,
            label="Engineering"
        )


# ── Phase 2: Statistical Analysis ────────────────────────────────

def run_statistics(targets):
    py = sys.executable
    print_banner("PHASE 2 — Statistical Analysis")

    from experiments.config import RESULTS_RAW_DIR, RESULTS_TAB_DIR, ALGO_ORDER
    from analysis.statistics import compute_stats, wilcoxon_test, wilcoxon_summary, average_rank
    from analysis.tables import make_results_table, make_wilcoxon_table

    raw_path = Path(RESULTS_RAW_DIR)
    tab_path = Path(RESULTS_TAB_DIR)

    # CEC suites
    for suite, dim in targets:
        dim_tag = f"d{dim}"
        patterns = list(raw_path.glob(f"{suite}_{dim_tag}_F*_EPTBO_errors.npy"))
        func_ids = sorted(set(
            int(p.name.split("_F")[1].split("_")[0]) for p in patterns
        ))
        if not func_ids:
            print(f"  [SKIP] No results found for {suite} {dim_tag}")
            continue

        print(f"\n  {suite} {dim_tag}: {len(func_ids)} functions")

        stats_df = compute_stats(suite, dim_tag, func_ids, ALGO_ORDER)
        stats_csv = tab_path / f"{suite}_{dim_tag}_stats.csv"
        stats_df.to_csv(stats_csv, index=False, float_format="%.6e")

        wilcoxon_df = wilcoxon_test(suite, dim_tag, func_ids, ALGO_ORDER)
        wilcoxon_csv = tab_path / f"{suite}_{dim_tag}_wilcoxon.csv"
        wilcoxon_df.to_csv(wilcoxon_csv, index=False, float_format="%.6e")

        make_results_table(str(stats_csv), str(tab_path), suite, dim_tag)
        make_wilcoxon_table(str(wilcoxon_csv), str(tab_path), suite, dim_tag)

        avg = average_rank(stats_df, ALGO_ORDER)
        ptbo_vs = wilcoxon_df[wilcoxon_df['competitor'] == 'PTBO']
        import numpy as np
        ew = int(np.sum(ptbo_vs['winner'] == 'EPTBO'))
        pw = int(np.sum(ptbo_vs['winner'] == 'PTBO'))
        tw = int(np.sum(ptbo_vs['winner'] == 'tie'))
        print(f"  EPTBO avg rank: {avg.get('EPTBO', 0):.2f}  |  "
              f"PTBO avg rank: {avg.get('PTBO', 0):.2f}")
        print(f"  EPTBO vs PTBO  =>  wins={ew}  losses={pw}  ties={tw}")

    # Engineering
    patterns = list(raw_path.glob("engineering_*_EPTBO_errors.npy"))
    eng_probs = [p.name.split("_")[1] for p in patterns]
    if eng_probs:
        print(f"\n  Engineering: {len(eng_probs)} problems")
        stats_df = compute_stats("engineering", "", eng_probs, ALGO_ORDER)
        stats_csv = tab_path / "engineering__stats.csv"
        stats_df.to_csv(stats_csv, index=False, float_format="%.6e")
        wilcoxon_df = wilcoxon_test("engineering", "", eng_probs, ALGO_ORDER)
        wilcoxon_csv = tab_path / "engineering__wilcoxon.csv"
        wilcoxon_df.to_csv(wilcoxon_csv, index=False, float_format="%.6e")
        make_results_table(str(stats_csv), str(tab_path), "engineering", "")
        make_wilcoxon_table(str(wilcoxon_csv), str(tab_path), "engineering", "")


# ── Phase 3: Plots ────────────────────────────────────────────────

def run_plots(targets):
    print_banner("PHASE 3 — Generating Plots")

    from experiments.config import RESULTS_RAW_DIR, RESULTS_FIG_DIR, ALGO_ORDER
    from analysis.plots import (
        plot_convergence, plot_ptbo_vs_eptbo_convergence,
        plot_improvement_chart, plot_engineering_boxplots,
        plot_engineering_ptbo_vs_eptbo, plot_radar_rank,
        plot_wilcoxon_summary, plot_eptbo_concept,
    )

    raw_path = Path(RESULTS_RAW_DIR)

    # Concept diagram (always)
    print("\n  EPTBO concept diagram...")
    plot_eptbo_concept(RESULTS_FIG_DIR)

    for suite, dim in targets:
        dim_tag = f"d{dim}"
        patterns = list(raw_path.glob(f"{suite}_{dim_tag}_F*_EPTBO_run0.npy"))
        func_ids = sorted(set(
            int(p.name.split("_F")[1].split("_")[0]) for p in patterns
        ))
        if not func_ids:
            print(f"  [SKIP] No raw data for {suite} {dim_tag}")
            continue

        print(f"\n  Plots: {suite} {dim_tag} ({len(func_ids)} functions)")
        plot_funcs = func_ids[:9]   # up to 9 for the grid plots

        for fid in plot_funcs:
            plot_convergence(suite, dim_tag, fid, ALGO_ORDER,
                             RESULTS_RAW_DIR, RESULTS_FIG_DIR)

        plot_ptbo_vs_eptbo_convergence(suite, dim_tag, plot_funcs,
                                       RESULTS_RAW_DIR, RESULTS_FIG_DIR)
        plot_improvement_chart(suite, dim_tag, func_ids,
                               RESULTS_RAW_DIR, RESULTS_FIG_DIR)

    # Engineering plots
    patterns = list(raw_path.glob("engineering_*_EPTBO_errors.npy"))
    if patterns:
        print("\n  Engineering plots...")
        plot_engineering_boxplots(ALGO_ORDER, RESULTS_RAW_DIR, RESULTS_FIG_DIR)
        plot_engineering_ptbo_vs_eptbo(RESULTS_RAW_DIR, RESULTS_FIG_DIR)

    # Global radar + Wilcoxon summary
    print("\n  Radar + Wilcoxon summary charts...")
    plot_radar_rank(RESULTS_FIG_DIR)
    plot_wilcoxon_summary(RESULTS_FIG_DIR)


# ── Results Summary ───────────────────────────────────────────────

def print_results_summary():
    from experiments.config import RESULTS_RAW_DIR, RESULTS_TAB_DIR, RESULTS_FIG_DIR
    raw   = list(Path(RESULTS_RAW_DIR).glob("*.npy"))
    tabs  = list(Path(RESULTS_TAB_DIR).glob("*"))
    figs  = list(Path(RESULTS_FIG_DIR).glob("*.png"))

    print(f"\n{'='*62}")
    print(f"  ALL DONE! Results saved to: results/")
    print(f"{'='*62}")
    print(f"  results/raw/     <- {len(raw):4d} .npy files  (raw run data)")
    print(f"  results/tables/  <- {len(tabs):4d} files      (CSV + LaTeX tables)")
    print(f"  results/figures/ <- {len(figs):4d} PNG plots")
    print(f"\n  Full path: {RESULTS_DIR}")
    print(f"{'='*62}\n")


# ── CLI ───────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="EPTBO Master Runner — experiments + analysis + plots",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    # What to run
    parser.add_argument("--all",        action="store_true",
                        help="Run everything end-to-end")
    parser.add_argument("--suite",
                        choices=["cec2014", "cec2017", "cec2020", "cec2022", "engineering"],
                        help="Run a single suite")
    parser.add_argument("--dim",        type=int, choices=[5, 10, 15, 20, 30],
                        help="Dimension for --suite")
    parser.add_argument("--analyze",    action="store_true",
                        help="Run statistics + tables on existing results")
    parser.add_argument("--plot",       action="store_true",
                        help="Generate plots from existing results")

    # Modifiers
    parser.add_argument("--no-analyze", action="store_true",
                        help="Skip analysis phase (use with --all)")
    parser.add_argument("--no-plot",    action="store_true",
                        help="Skip plot phase (use with --all)")
    parser.add_argument("--force",      action="store_true",
                        help="Re-run experiments even if results exist")
    parser.add_argument("--workers",    type=int, default=None,
                        help="Override CPU cores for this run")

    args = parser.parse_args()

    if not any([args.all, args.suite, args.analyze, args.plot]):
        parser.print_help()
        return

    # Determine target suites
    if args.all:
        targets = ALL_SUITES
        run_eng = True
    elif args.suite == "engineering":
        targets = []
        run_eng = True
    elif args.suite:
        dim = args.dim or 10
        targets = [(args.suite, dim)]
        run_eng = False
    else:
        targets = []
        run_eng = False

    do_experiments = args.all or bool(args.suite)
    do_analyze     = (args.all or args.analyze) and not args.no_analyze
    do_plot        = (args.all or args.plot)    and not args.no_plot

    # Phase 1
    if do_experiments:
        run_experiments(targets, run_eng, args.force, args.workers)

    # Phase 2
    if do_analyze:
        run_statistics(ALL_SUITES if args.all else targets)

    # Phase 3
    if do_plot:
        run_plots(ALL_SUITES if args.all else targets)

    print_results_summary()


if __name__ == "__main__":
    main()
