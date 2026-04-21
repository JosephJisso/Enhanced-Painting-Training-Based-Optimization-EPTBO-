"""
analysis/plots.py
Generate all figures: convergence curves, box plots, radar chart,
PTBO vs EPTBO head-to-head comparisons, and EPTBO concept diagram.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from pathlib import Path
import pandas as pd
import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.config import (
    RESULTS_RAW_DIR, RESULTS_FIG_DIR, RESULTS_TAB_DIR,
    PLOT_DPI, CONVERGENCE_FUNCS_TO_PLOT,
    ALGO_ORDER, ALGO_STYLES, N_RUNS
)

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["font.size"] = 10


# ════════════════════════════════════════════════════════
#  Figure 1: Convergence Curves (ALL algorithms)
# ════════════════════════════════════════════════════════

def load_histories(suite_name, dim_tag, func_id, algo_name,
                   raw_dir=RESULTS_RAW_DIR, n_runs=N_RUNS):
    """Load convergence histories for one algo on one function."""
    histories = []
    func_label = f"F{func_id:02d}" if isinstance(func_id, int) else func_id
    for run in range(n_runs):
        path = Path(raw_dir) / f"{suite_name}_{dim_tag}_{func_label}_{algo_name}_run{run}.npy"
        if path.exists():
            hist = np.load(path)
            histories.append(hist)
    return histories


def interpolate_histories(histories, max_fes=60000, n_points=500):
    """Interpolate histories to common FES grid and return median + IQR."""
    if not histories:
        return None, None, None, None

    fes_grid = np.linspace(1, max_fes, n_points)
    curves = []
    for hist in histories:
        fes_arr = hist[:, 0]
        val_arr = hist[:, 1]
        val_arr = np.minimum.accumulate(val_arr)
        interp = np.interp(fes_grid, fes_arr, val_arr)
        curves.append(interp)

    curves = np.array(curves)
    median = np.median(curves, axis=0)
    q25 = np.percentile(curves, 25, axis=0)
    q75 = np.percentile(curves, 75, axis=0)
    return fes_grid, median, q25, q75


def plot_convergence(suite_name, dim_tag, func_id, algo_names,
                     raw_dir=RESULTS_RAW_DIR, out_dir=RESULTS_FIG_DIR):
    """Plot convergence for ALL algorithms on one function."""
    fig, ax = plt.subplots(figsize=(8, 5))

    for algo in algo_names:
        histories = load_histories(suite_name, dim_tag, func_id, algo, raw_dir)
        fes_grid, median, q25, q75 = interpolate_histories(histories)
        if fes_grid is None:
            continue

        style = ALGO_STYLES.get(algo, {})
        # shift by small epsilon so log scale doesn't break
        median_plot = median + 1e-300
        ax.semilogy(fes_grid, median_plot, label=algo,
                    color=style.get("color", "gray"),
                    lw=style.get("lw", 1.5),
                    ls=style.get("ls", "-"),
                    zorder=style.get("zorder", 1))

        # IQR shading
        if q25 is not None:
            ax.fill_between(fes_grid, q25 + 1e-300, q75 + 1e-300,
                           alpha=0.08, color=style.get("color", "gray"))

    ax.set_xlabel("Function Evaluations (FEs)", fontsize=11)
    ax.set_ylabel("Best Error (log scale)", fontsize=11)
    func_label = f"F{func_id}" if isinstance(func_id, int) else func_id
    ax.set_title(f"{suite_name.upper()} {func_label} ({dim_tag}) — Convergence",
                fontsize=12, fontweight='bold')
    ax.legend(fontsize=8, ncol=3, loc="upper right",
             framealpha=0.9, edgecolor='gray')
    ax.grid(True, which="both", ls=":", alpha=0.4)
    plt.tight_layout()

    fname = f"convergence_{suite_name}_{dim_tag}_F{func_id}.png"
    fig.savefig(Path(out_dir) / fname, dpi=PLOT_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {fname}")


# ════════════════════════════════════════════════════════
#  Figure 2: PTBO vs EPTBO HEAD-TO-HEAD convergence
# ════════════════════════════════════════════════════════

def plot_ptbo_vs_eptbo_convergence(suite_name, dim_tag, func_ids,
                                   raw_dir=RESULTS_RAW_DIR, out_dir=RESULTS_FIG_DIR):
    """Side-by-side PTBO vs EPTBO convergence for selected functions."""
    n_funcs = min(len(func_ids), 9)
    if n_funcs == 0:
        return
    ncols = 3
    nrows = (n_funcs + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    if nrows == 1:
        axes = axes.reshape(1, -1)

    for idx, fid in enumerate(func_ids[:n_funcs]):
        ax = axes[idx // ncols, idx % ncols]

        for algo in ["EPTBO", "PTBO"]:
            histories = load_histories(suite_name, dim_tag, fid, algo, raw_dir)
            fes_grid, median, q25, q75 = interpolate_histories(histories)
            if fes_grid is None:
                continue

            style = ALGO_STYLES[algo]
            ax.semilogy(fes_grid, median + 1e-300, label=algo,
                       color=style["color"], lw=style["lw"], ls=style["ls"])
            if q25 is not None:
                ax.fill_between(fes_grid, q25 + 1e-300, q75 + 1e-300,
                               alpha=0.15, color=style["color"])

        func_label = f"F{fid}" if isinstance(fid, int) else fid
        ax.set_title(f"{func_label}", fontsize=10, fontweight='bold')
        ax.set_xlabel("FEs", fontsize=9)
        ax.set_ylabel("Error", fontsize=9)
        ax.legend(fontsize=9, loc="upper right")
        ax.grid(True, which="both", ls=":", alpha=0.4)

    # hide empty subplots
    for idx in range(n_funcs, nrows * ncols):
        axes[idx // ncols, idx % ncols].set_visible(False)

    fig.suptitle(f"PTBO vs EPTBO — {suite_name.upper()} ({dim_tag})",
                fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    fname = f"ptbo_vs_eptbo_{suite_name}_{dim_tag}.png"
    fig.savefig(Path(out_dir) / fname, dpi=PLOT_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {fname}")


# ════════════════════════════════════════════════════════
#  Figure 3: PTBO vs EPTBO Improvement Bar Chart
# ════════════════════════════════════════════════════════

def plot_improvement_chart(suite_name, dim_tag, func_ids,
                           raw_dir=RESULTS_RAW_DIR, out_dir=RESULTS_FIG_DIR):
    """Bar chart showing % improvement of EPTBO over PTBO per function."""
    improvements = []
    labels = []

    for fid in func_ids:
        from analysis.statistics import load_errors
        ptbo_errs = load_errors(suite_name, dim_tag, fid, "PTBO", raw_dir)
        eptbo_errs = load_errors(suite_name, dim_tag, fid, "EPTBO", raw_dir)

        ptbo_mean = np.nanmean(ptbo_errs)
        eptbo_mean = np.nanmean(eptbo_errs)

        if ptbo_mean != 0 and not np.isnan(ptbo_mean):
            pct = ((ptbo_mean - eptbo_mean) / abs(ptbo_mean)) * 100
        else:
            pct = 0
        improvements.append(pct)
        labels.append(f"F{fid}" if isinstance(fid, int) else str(fid))

    fig, ax = plt.subplots(figsize=(max(10, len(labels) * 0.5), 5))
    colors = ['#2A9D8F' if v >= 0 else '#E63946' for v in improvements]
    bars = ax.bar(labels, improvements, color=colors, edgecolor='white', linewidth=0.5)

    ax.axhline(y=0, color='black', linewidth=0.8)
    ax.set_xlabel("Function", fontsize=11)
    ax.set_ylabel("Improvement (%)", fontsize=11)
    ax.set_title(f"EPTBO Improvement over PTBO — {suite_name.upper()} ({dim_tag})",
                fontsize=13, fontweight='bold')
    ax.tick_params(axis='x', rotation=45)
    ax.grid(axis='y', alpha=0.3)

    # annotate values
    for bar, val in zip(bars, improvements):
        va = 'bottom' if val >= 0 else 'top'
        ax.text(bar.get_x() + bar.get_width() / 2, val,
               f'{val:.0f}%', ha='center', va=va, fontsize=7)

    plt.tight_layout()
    fname = f"improvement_{suite_name}_{dim_tag}.png"
    fig.savefig(Path(out_dir) / fname, dpi=PLOT_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {fname}")


# ════════════════════════════════════════════════════════
#  Figure 4: Box Plots (Engineering Problems)
# ════════════════════════════════════════════════════════

def plot_engineering_boxplots(algo_names, raw_dir=RESULTS_RAW_DIR,
                              out_dir=RESULTS_FIG_DIR):
    """Box plots for engineering problems."""
    prob_names = ["TensionSpring", "PressureVessel", "WeldedBeam",
                  "SpeedReducer", "CantileverBeam"]
    n_probs = len(prob_names)
    fig, axes = plt.subplots(1, n_probs, figsize=(4 * n_probs, 5))

    for ax, prob in zip(axes, prob_names):
        data = []
        valid_algos = []
        for algo in algo_names:
            path = Path(raw_dir) / f"engineering_{prob}_{algo}_errors.npy"
            if path.exists():
                data.append(np.load(path))
                valid_algos.append(algo)
            else:
                data.append(np.full(50, np.nan))
                valid_algos.append(algo)

        bp = ax.boxplot(data, patch_artist=True, notch=False)
        for patch, algo in zip(bp["boxes"], valid_algos):
            patch.set_facecolor(ALGO_STYLES.get(algo, {}).get("color", "gray"))
            patch.set_alpha(0.7)
        ax.set_xticklabels(valid_algos, rotation=45, ha="right", fontsize=7)
        ax.set_title(prob, fontsize=10, fontweight='bold')
        ax.set_ylabel("Objective Value")
        ax.grid(True, ls=":", alpha=0.4)

    plt.suptitle("Engineering Design Problems — Box Plots (50 runs)",
                fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    fig.savefig(Path(out_dir) / "boxplot_engineering.png",
               dpi=PLOT_DPI, bbox_inches='tight')
    plt.close(fig)
    print("  Saved: boxplot_engineering.png")


# ════════════════════════════════════════════════════════
#  Figure 5: PTBO vs EPTBO Engineering Comparison
# ════════════════════════════════════════════════════════

def plot_engineering_ptbo_vs_eptbo(raw_dir=RESULTS_RAW_DIR, out_dir=RESULTS_FIG_DIR):
    """Side-by-side violin plots PTBO vs EPTBO on engineering problems."""
    prob_names = ["TensionSpring", "PressureVessel", "WeldedBeam",
                  "SpeedReducer", "CantileverBeam"]

    fig, axes = plt.subplots(1, len(prob_names), figsize=(4 * len(prob_names), 5))

    for ax, prob in zip(axes, prob_names):
        ptbo_path = Path(raw_dir) / f"engineering_{prob}_PTBO_errors.npy"
        eptbo_path = Path(raw_dir) / f"engineering_{prob}_EPTBO_errors.npy"

        ptbo_data = np.load(ptbo_path) if ptbo_path.exists() else np.full(50, np.nan)
        eptbo_data = np.load(eptbo_path) if eptbo_path.exists() else np.full(50, np.nan)

        vp = ax.violinplot([eptbo_data[~np.isnan(eptbo_data)],
                           ptbo_data[~np.isnan(ptbo_data)]],
                          showmeans=True, showmedians=True)

        colors = [ALGO_STYLES["EPTBO"]["color"], ALGO_STYLES["PTBO"]["color"]]
        for body, c in zip(vp['bodies'], colors):
            body.set_facecolor(c)
            body.set_alpha(0.6)

        ax.set_xticks([1, 2])
        ax.set_xticklabels(["EPTBO", "PTBO"], fontsize=10, fontweight='bold')
        ax.set_title(prob, fontsize=10, fontweight='bold')
        ax.set_ylabel("Objective Value")
        ax.grid(True, ls=":", alpha=0.4)

    fig.suptitle("PTBO vs EPTBO — Engineering Problems",
                fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    fig.savefig(Path(out_dir) / "engineering_ptbo_vs_eptbo.png",
               dpi=PLOT_DPI, bbox_inches='tight')
    plt.close(fig)
    print("  Saved: engineering_ptbo_vs_eptbo.png")


# ════════════════════════════════════════════════════════
#  Figure 6: Radar Chart (Average Ranks)
# ════════════════════════════════════════════════════════

def plot_radar_rank(out_dir=RESULTS_FIG_DIR):
    """Radar chart of average ranks across suites."""
    tab_dir = Path(RESULTS_TAB_DIR)
    combos = [
        ("cec2014", "d10"),
        ("cec2017", "d10"),
        ("cec2020", "d10"),
        ("cec2022", "d10"),
    ]

    # collect average ranks
    rank_data = {}
    for suite, dtag in combos:
        stats_file = tab_dir / f"{suite}_{dtag}_stats.csv"
        if not stats_file.exists():
            continue
        df = pd.read_csv(stats_file)
        for algo in ALGO_ORDER:
            sub = df[df['algorithm'] == algo]
            if len(sub) > 0:
                key = f"{suite.upper()}\n{dtag.upper()}"
                if algo not in rank_data:
                    rank_data[algo] = {}
                rank_data[algo][key] = sub['rank'].mean()

    if not rank_data:
        print("  No stats data for radar chart")
        return

    algos = list(rank_data.keys())
    categories = list(list(rank_data.values())[0].keys())
    N = len(categories)

    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, size=9)

    for algo in algos:
        values = [rank_data[algo].get(cat, 5) for cat in categories]
        values += values[:1]
        style = ALGO_STYLES.get(algo, {})
        ax.plot(angles, values, label=algo,
                color=style.get("color", "gray"),
                lw=style.get("lw", 1.5),
                ls=style.get("ls", "-"))
        ax.fill(angles, values, alpha=0.05, color=style.get("color", "gray"))

    ax.set_rlim(1, 9)
    ax.set_title("Average Rank per Suite (lower = better)",
                size=12, fontweight='bold', pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=8)
    plt.tight_layout()
    fig.savefig(Path(out_dir) / "radar_rank.png", dpi=PLOT_DPI, bbox_inches='tight')
    plt.close(fig)
    print("  Saved: radar_rank.png")


# ════════════════════════════════════════════════════════
#  Figure 7: Wilcoxon Summary Bar Chart
# ════════════════════════════════════════════════════════

def plot_wilcoxon_summary(out_dir=RESULTS_FIG_DIR):
    """Bar chart showing EPTBO wins/losses/ties vs each competitor."""
    tab_dir = Path(RESULTS_TAB_DIR)
    combos = [("cec2014", "d10"),
              ("cec2017", "d10"),
              ("cec2020", "d10"),
              ("cec2022", "d10")]

    all_wins = {}
    all_losses = {}
    all_ties = {}

    for suite, dtag in combos:
        wf = tab_dir / f"{suite}_{dtag}_wilcoxon.csv"
        if not wf.exists():
            continue
        df = pd.read_csv(wf)
        for comp in df['competitor'].unique():
            if comp not in all_wins:
                all_wins[comp] = 0
                all_losses[comp] = 0
                all_ties[comp] = 0
            sub = df[df['competitor'] == comp]
            all_wins[comp] += int(np.sum(sub['winner'] == 'EPTBO'))
            all_losses[comp] += int(np.sum(sub['winner'] == comp))
            all_ties[comp] += int(np.sum(sub['winner'] == 'tie'))

    if not all_wins:
        print("  No Wilcoxon data for chart")
        return

    comps = list(all_wins.keys())
    wins = [all_wins[c] for c in comps]
    losses = [all_losses[c] for c in comps]
    ties = [all_ties[c] for c in comps]

    x = np.arange(len(comps))
    w = 0.25

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - w, wins, w, label='EPTBO Wins', color='#2A9D8F', edgecolor='white')
    ax.bar(x, ties, w, label='Ties', color='#E9C46A', edgecolor='white')
    ax.bar(x + w, losses, w, label='EPTBO Losses', color='#E63946', edgecolor='white')

    ax.set_xticks(x)
    ax.set_xticklabels(comps, fontsize=10)
    ax.set_xlabel("Competitor Algorithm", fontsize=11)
    ax.set_ylabel("Number of Functions", fontsize=11)
    ax.set_title("EPTBO Wilcoxon Test Summary (All Suites)",
                fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    fig.savefig(Path(out_dir) / "wilcoxon_summary.png",
               dpi=PLOT_DPI, bbox_inches='tight')
    plt.close(fig)
    print("  Saved: wilcoxon_summary.png")


# ════════════════════════════════════════════════════════
#  Figure 8: EPTBO Enhancement Concept Diagram
# ════════════════════════════════════════════════════════

def plot_eptbo_concept(out_dir=RESULTS_FIG_DIR):
    """Conceptual diagram showing PTBO gaps and EPTBO fixes."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 7))

    # ── PTBO (left) ──
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 10)
    ax1.set_aspect('equal')
    ax1.axis('off')
    ax1.set_title("PTBO (Original)", fontsize=14, fontweight='bold',
                  color='#457B9D')

    boxes_ptbo = [
        (1, 8, "Initialize\nPopulation"),
        (1, 6, "Single Instructor\n(Global Best)"),
        (1, 4, "Phase 1: Learn\nTC = r × (t/T)"),
        (1, 2, "Phase 2: Practice\nx + (1-2r)(t/T)"),
        (6, 4, "Greedy Accept\nf_new < f_old?"),
        (6, 2, "⚠ Premature\nConvergence"),
    ]
    for x, y, text in boxes_ptbo:
        color = '#E63946' if '⚠' in text else '#457B9D'
        ax1.text(x, y, text, fontsize=9, ha='left', va='center',
                bbox=dict(boxstyle='round,pad=0.5', facecolor=color,
                         alpha=0.2, edgecolor=color))

    # arrows
    for i in range(3):
        ax1.annotate('', xy=(2.5, boxes_ptbo[i+1][1] + 0.5),
                    xytext=(2.5, boxes_ptbo[i][1] - 0.5),
                    arrowprops=dict(arrowstyle='->', color='#457B9D'))

    # ── EPTBO (right) ──
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.set_aspect('equal')
    ax2.axis('off')
    ax2.set_title("EPTBO (Enhanced)", fontsize=14, fontweight='bold',
                  color='#E63946')

    boxes_eptbo = [
        (1, 9, "Initialize +\nElite Archive (K=5)"),
        (1, 7.2, "Multi-Instructor\n(Random from Archive)"),
        (1, 5.4, "Phase 1: Adaptive TC\nTC = r × (1 - div_ratio)"),
        (1, 3.6, "Phase 2: Diff + Lévy\nF(X_r1-X_r2) + Lévy"),
        (1, 1.8, "SA Accept\nprob = exp(-Δf/T)"),
        (6, 5.4, "Opposition Jump\n(stagnant agents)"),
        (6, 3.6, "Pop Size Reduction\nN → N_min"),
        (6, 1.8, "✓ Better\nExploration+Exploitation"),
    ]
    for x, y, text in boxes_eptbo:
        color = '#2A9D8F' if '✓' in text else '#E63946'
        ax2.text(x, y, text, fontsize=9, ha='left', va='center',
                bbox=dict(boxstyle='round,pad=0.5', facecolor=color,
                         alpha=0.2, edgecolor=color))

    for i in range(4):
        ax2.annotate('', xy=(2.5, boxes_eptbo[i+1][1] + 0.5),
                    xytext=(2.5, boxes_eptbo[i][1] - 0.5),
                    arrowprops=dict(arrowstyle='->', color='#E63946'))

    plt.suptitle("PTBO vs EPTBO — Algorithm Structure Comparison",
                fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    fig.savefig(Path(out_dir) / "eptbo_concept.png",
               dpi=PLOT_DPI, bbox_inches='tight')
    plt.close(fig)
    print("  Saved: eptbo_concept.png")


# ════════════════════════════════════════════════════════
#  Main CLI
# ════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["cec2014", "cec2017", "cec2020", "cec2022"])
    parser.add_argument("--dim", type=int, default=10)
    parser.add_argument("--engineering", action="store_true")
    parser.add_argument("--radar", action="store_true")
    parser.add_argument("--concept", action="store_true")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    out_dir = RESULTS_FIG_DIR

    if args.all or args.concept:
        print("\n--- EPTBO Concept Diagram ---")
        plot_eptbo_concept(out_dir)

    if args.all or (args.suite and not args.engineering):
        combos = [("cec2014", "d10"),
                  ("cec2017", "d10"),
                  ("cec2020", "d10"),
                  ("cec2022", "d10")] if args.all else \
                 [(args.suite, f"d{args.dim}")]

        for suite, dtag in combos:
            print(f"\n--- Convergence plots: {suite} {dtag} ---")
            raw_path = Path(RESULTS_RAW_DIR)
            patterns = list(raw_path.glob(f"{suite}_{dtag}_F*_EPTBO_run0.npy"))
            func_ids = sorted(set(
                int(p.name.split("_F")[1].split("_")[0]) for p in patterns
            ))

            if not func_ids:
                print(f"  No data for {suite} {dtag}")
                continue

            # all-algorithm convergence for selected functions
            plot_funcs = [f for f in CONVERGENCE_FUNCS_TO_PLOT if f in func_ids]
            if not plot_funcs:
                plot_funcs = func_ids[:9]

            for fid in plot_funcs:
                plot_convergence(suite, dtag, fid, ALGO_ORDER, RESULTS_RAW_DIR, out_dir)

            # PTBO vs EPTBO head-to-head
            print(f"\n--- PTBO vs EPTBO head-to-head: {suite} {dtag} ---")
            plot_ptbo_vs_eptbo_convergence(suite, dtag, plot_funcs,
                                          RESULTS_RAW_DIR, out_dir)

            # improvement chart
            print(f"\n--- Improvement chart: {suite} {dtag} ---")
            plot_improvement_chart(suite, dtag, func_ids, RESULTS_RAW_DIR, out_dir)

    if args.all or args.engineering:
        print("\n--- Engineering box plots ---")
        plot_engineering_boxplots(ALGO_ORDER, RESULTS_RAW_DIR, out_dir)
        plot_engineering_ptbo_vs_eptbo(RESULTS_RAW_DIR, out_dir)

    if args.all or args.radar:
        print("\n--- Radar rank chart ---")
        plot_radar_rank(out_dir)
        plot_wilcoxon_summary(out_dir)


if __name__ == "__main__":
    main()
