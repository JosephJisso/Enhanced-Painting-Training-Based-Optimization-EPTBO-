"""
analysis/tables.py
Generate CSV and LaTeX tables from statistics results.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.config import RESULTS_TAB_DIR, ALGO_ORDER


def sci_latex(val, bold=False):
    """Format float as LaTeX scientific notation."""
    if np.isnan(val) or val == 0:
        return "0" if val == 0 else "N/A"
    exp = int(np.floor(np.log10(abs(val)))) if val != 0 else 0
    mantissa = val / 10 ** exp
    s = f"{mantissa:.2f}\\times10^{{{exp}}}"
    return f"\\mathbf{{{s}}}" if bold else s


def make_results_table(stats_csv, output_dir, suite_name, dim_tag):
    """Generate formatted CSV and LaTeX tables from stats."""
    df = pd.read_csv(stats_csv)
    algos = [a for a in ALGO_ORDER if a in df['algorithm'].unique()]
    func_ids = sorted(df['func_id'].unique())

    # ── Formatted CSV ──
    rows = []
    for fid in func_ids:
        row = {'Function': fid}
        sub = df[df['func_id'] == fid]
        for algo in algos:
            a_row = sub[sub['algorithm'] == algo]
            if len(a_row) == 0:
                row[f"{algo}_Mean"] = np.nan
                row[f"{algo}_Std"] = np.nan
                row[f"{algo}_Rank"] = np.nan
            else:
                row[f"{algo}_Mean"] = a_row['mean'].values[0]
                row[f"{algo}_Std"] = a_row['std'].values[0]
                row[f"{algo}_Rank"] = a_row['rank'].values[0]
        rows.append(row)

    # add average rank row
    avg_row = {'Function': 'Avg Rank'}
    for algo in algos:
        a_data = df[df['algorithm'] == algo]
        avg_row[f"{algo}_Mean"] = a_data['rank'].mean()
        avg_row[f"{algo}_Std"] = np.nan
        avg_row[f"{algo}_Rank"] = np.nan
    rows.append(avg_row)

    result_df = pd.DataFrame(rows)
    csv_path = Path(output_dir) / f"{suite_name}_{dim_tag}_table.csv"
    result_df.to_csv(csv_path, index=False, float_format="%.4e")
    print(f"Saved: {csv_path}")

    # ── LaTeX table ──
    tex_lines = []
    tex_lines.append("\\begin{table}[htbp]")
    tex_lines.append("\\centering")
    tex_lines.append("\\tiny")
    tex_lines.append(f"\\caption{{Results on {suite_name.upper()} (D={dim_tag[1:]}). "
                     f"Mean error $\\pm$ Std over {50} runs. Bold = best.}}")
    tex_lines.append(f"\\label{{tab:{suite_name}_{dim_tag}}}")

    cols = "c|" + "|".join(["cc"] * len(algos))
    tex_lines.append(f"\\begin{{tabular}}{{{cols}}}")
    tex_lines.append("\\toprule")

    # header
    header = "F"
    for algo in algos:
        header += f" & \\multicolumn{{2}}{{c|}}{{{algo}}}"
    tex_lines.append(header + " \\\\")

    subheader = ""
    for _ in algos:
        subheader += " & Mean & Std"
    tex_lines.append(subheader + " \\\\")
    tex_lines.append("\\midrule")

    # data rows
    for fid in func_ids:
        sub = df[df['func_id'] == fid]
        best_rank = sub['rank'].min()
        line = str(fid)
        for algo in algos:
            a_row = sub[sub['algorithm'] == algo]
            if len(a_row) == 0:
                line += " & N/A & N/A"
            else:
                m = a_row['mean'].values[0]
                s = a_row['std'].values[0]
                r = a_row['rank'].values[0]
                is_best = (r == best_rank)
                m_str = sci_latex(m, bold=is_best)
                s_str = sci_latex(s, bold=False)
                line += f" & ${m_str}$ & ${s_str}$"
        tex_lines.append(line + " \\\\")

    tex_lines.append("\\midrule")

    # average rank
    rank_line = "Avg Rank"
    for algo in algos:
        a_data = df[df['algorithm'] == algo]
        avg_r = a_data['rank'].mean()
        rank_line += f" & \\multicolumn{{2}}{{c|}}{{{avg_r:.2f}}}"
    tex_lines.append(rank_line + " \\\\")
    tex_lines.append("\\bottomrule")
    tex_lines.append("\\end{tabular}")
    tex_lines.append("\\end{table}")

    tex_path = Path(output_dir) / f"{suite_name}_{dim_tag}_table.tex"
    with open(tex_path, 'w') as f:
        f.write('\n'.join(tex_lines))
    print(f"Saved: {tex_path}")


def make_wilcoxon_table(wilcoxon_csv, output_dir, suite_name, dim_tag):
    """Generate Wilcoxon comparison LaTeX table."""
    df = pd.read_csv(wilcoxon_csv)
    competitors = [a for a in ALGO_ORDER if a != "EPTBO" and a in df['competitor'].unique()]
    func_ids = sorted(df['func_id'].unique())

    tex_lines = []
    tex_lines.append("\\begin{table}[htbp]")
    tex_lines.append("\\centering")
    tex_lines.append("\\tiny")
    tex_lines.append(f"\\caption{{Wilcoxon rank-sum test: EPTBO vs competitors "
                     f"on {suite_name.upper()} (D={dim_tag[1:]}). "
                     f"+ = EPTBO better, - = competitor better, = = tie.}}")

    cols = "c|" + "|".join(["c"] * len(competitors))
    tex_lines.append(f"\\begin{{tabular}}{{{cols}}}")
    tex_lines.append("\\toprule")
    header = "F & " + " & ".join(f"vs {c}" for c in competitors)
    tex_lines.append(header + " \\\\")
    tex_lines.append("\\midrule")

    totals = {c: {'w+': 0, 'w-': 0, 'tie': 0} for c in competitors}

    for fid in func_ids:
        line = str(fid)
        for comp in competitors:
            row = df[(df['func_id'] == fid) & (df['competitor'] == comp)]
            if len(row) == 0:
                line += " & N/A"
                continue
            w = row['winner'].values[0]
            p = row['p_value'].values[0]
            if w == 'EPTBO':
                sym = f"+({p:.3f})"
                totals[comp]['w+'] += 1
            elif w == comp:
                sym = f"-({p:.3f})"
                totals[comp]['w-'] += 1
            else:
                sym = f"=({p:.3f})"
                totals[comp]['tie'] += 1
            line += f" & {sym}"
        tex_lines.append(line + " \\\\")

    tex_lines.append("\\midrule")
    summary = "W+/W-/tie"
    for comp in competitors:
        t = totals[comp]
        summary += f" & {t['w+']}/{t['w-']}/{t['tie']}"
    tex_lines.append(summary + " \\\\")
    tex_lines.append("\\bottomrule")
    tex_lines.append("\\end{tabular}")
    tex_lines.append("\\end{table}")

    tex_path = Path(output_dir) / f"{suite_name}_{dim_tag}_wilcoxon.tex"
    with open(tex_path, 'w') as f:
        f.write('\n'.join(tex_lines))
    print(f"Saved: {tex_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["cec2014", "cec2017", "cec2020", "cec2022", "engineering"])
    parser.add_argument("--dim", type=int, default=10)
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    tab_dir = RESULTS_TAB_DIR

    if args.all:
        combos = [
            ("cec2014", "d10"),
            ("cec2017", "d10"),
            ("cec2020", "d10"),
            ("cec2022", "d10"),
        ]
    elif args.suite:
        combos = [(args.suite, f"d{args.dim}")]
    else:
        print("Specify --suite or --all")
        return

    for suite, dim_tag in combos:
        stats_csv = Path(tab_dir) / f"{suite}_{dim_tag}_stats.csv"
        if stats_csv.exists():
            make_results_table(stats_csv, tab_dir, suite, dim_tag)
            wilcoxon_csv = Path(tab_dir) / f"{suite}_{dim_tag}_wilcoxon.csv"
            if wilcoxon_csv.exists():
                make_wilcoxon_table(wilcoxon_csv, tab_dir, suite, dim_tag)
        else:
            print(f"Stats not found: {stats_csv}")


if __name__ == "__main__":
    main()
