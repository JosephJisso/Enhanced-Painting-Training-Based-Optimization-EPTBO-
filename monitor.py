"""
monitor.py - Live progress monitor for EPTBO experiments.
Run this in a SEPARATE terminal while run_all.py is running.

    python monitor.py
    python monitor.py --interval 10   # refresh every 10s
"""

import os
import sys
import time
import argparse
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiments.config import RESULTS_RAW_DIR

EXPECTED = {
    "cec2014 d10": 30, "cec2014 d30": 30,
    "cec2017 d10": 29, "cec2017 d30": 29,
    "cec2020 d10": 10, "cec2020 d15": 10,
    "cec2022 d10": 12, "cec2022 d20": 12,
    "engineering": 5,
}
ALGOS = ["EPTBO","PTBO","GWO","WOA","SSA","MFO","HHO","ARO","DBO"]
TOTAL_PAIRS = sum(v * len(ALGOS) for v in EXPECTED.values())


def count_done(raw_path):
    """Count completed (function x algo) error files."""
    return len(list(raw_path.glob("*_errors.npy")))


def suite_status(raw_path):
    rows = []
    for key, n_funcs in EXPECTED.items():
        parts = key.split()
        suite = parts[0]
        dtag  = parts[1] if len(parts) > 1 else ""
        pattern = f"{suite}_{dtag}_*_errors.npy" if dtag else f"{suite}_*_errors.npy"
        done = len(list(raw_path.glob(pattern)))
        total = n_funcs * len(ALGOS)
        pct = done / total * 100 if total else 0
        bar = "#" * int(pct / 5) + "." * (20 - int(pct / 5))
        rows.append((key.upper(), done, total, pct, bar))
    return rows


def clear():
    os.system("cls" if os.name == "nt" else "clear")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval", type=int, default=5,
                        help="Refresh interval in seconds (default: 5)")
    args = parser.parse_args()

    raw_path = Path(RESULTS_RAW_DIR)
    start_time = time.time()

    # track speed - files at last check
    last_done = count_done(raw_path)
    last_time = start_time

    while True:
        clear()

        elapsed = time.time() - start_time
        done    = count_done(raw_path)
        rate    = (done - last_done) / max(1, time.time() - last_time)
        remaining = (TOTAL_PAIRS - done) / rate if rate > 0 else float("inf")

        h, m = divmod(int(elapsed), 3600)
        m, s = divmod(m, 60)

        print("=" * 52)
        print("  EPTBO Experiment Monitor")
        print("=" * 52)
        print(f"  Elapsed : {h:02d}h {m:02d}m {s:02d}s")
        print(f"  Progress: {done} / {TOTAL_PAIRS} pairs complete")
        pct_total = done / TOTAL_PAIRS * 100
        bar = "#" * int(pct_total / 2) + "." * (50 - int(pct_total / 2))
        print(f"  [{bar}] {pct_total:.1f}%")

        if rate > 0:
            eta_h, eta_rem = divmod(int(remaining), 3600)
            eta_m, eta_s   = divmod(eta_rem, 60)
            print(f"  Speed   : {rate*60:.1f} pairs/min")
            print(f"  ETA     : {eta_h:02d}h {eta_m:02d}m {eta_s:02d}s")
        else:
            print(f"  Speed   : waiting for first results...")
            print(f"  ETA     : --")

        print()
        print(f"  {'Suite':<18} {'Done':>5} / {'Total':>5}  Progress")
        print(f"  {'-'*47}")

        for label, d, t, pct, pbar in suite_status(raw_path):
            tick = "OK" if d == t else ".."
            print(f"  {label:<18} {d:>5} / {t:>5}  [{pbar}] {pct:5.1f}% {tick}")

        print()
        print(f"  Raw files in: results/raw/")
        print(f"  (refreshes every {args.interval}s — Ctrl+C to quit)")
        print("=" * 52)

        last_done = done
        last_time = time.time()

        try:
            time.sleep(args.interval)
        except KeyboardInterrupt:
            print("\n  Monitor stopped.")
            break


if __name__ == "__main__":
    main()
