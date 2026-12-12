"""How big each race's biggest one-day move is around a date, before and after a recompute.

    /usr/bin/python3 pipeline/jump_report.py data/award_history_backup_<stamp>.parquet [--day 2026-12-09]
"""
import argparse
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RACES = ["MVP", "All-Star", "All-NBA", "All-Defensive", "Defensive Player of the Year", "Rookie of the Year",
         "Most Improved (win)", "Sixth Man of the Year", "All-Rookie"]


def moves(h, race):
    w = h[h.AWARD == race].pivot_table(index="DATE", columns="Player", values="CHANCE").sort_index().fillna(0.0)
    return (w.diff().abs().max(axis=1) * 100).iloc[1:]


ap = argparse.ArgumentParser()
ap.add_argument("before")
ap.add_argument("--day", default="2026-12-09")
a = ap.parse_args()
old, new = pd.read_parquet(a.before), pd.read_parquet(ROOT / "data" / "award_history.parquet")
day = pd.Timestamp(a.day)
print(f"Biggest one-day move in each race, in points: on {day:%b %d}, and the typical day otherwise (median)")
print(f"{'race':32s} {'before: jump':>13s} {'typical':>8s}   {'after: jump':>12s} {'typical':>8s}")
for r in RACES:
    mo, mn = moves(old, r), moves(new, r)
    print(f"{r:32s} {mo.get(day, float('nan')):13.1f} {mo.drop(day, errors='ignore').median():8.1f}   "
          f"{mn.get(day, float('nan')):12.1f} {mn.drop(day, errors='ignore').median():8.1f}")
