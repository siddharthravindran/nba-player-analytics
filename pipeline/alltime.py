"""NBA.com's all-time leaders (regular season), for Ask's career answers: data/alltime_leaders.parquet.

    python3 pipeline/alltime.py      # 2 requests: totals and per game, top 250 in each stat

Ask ranks a current player all-time by putting his up-to-date career total (site/ask_data.py career_table, from saved
season totals and this season's box scores) among this list, so the list only needs a refresh now and then (retired
players' totals don't change). Goes through the shared throttle (bulk mode); one try, no retries.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "alltime_leaders.parquet"
TOP = 250
STATS = ["PTS", "REB", "AST", "STL", "BLK", "FG3M", "FGM", "FTM", "GP", "TOV", "OREB", "DREB"]


def fetch():
    import nba_throttle
    nba_throttle.install("bulk")
    from nba_api.stats.endpoints import AllTimeLeadersGrids
    rows = []
    for mode in ("Totals", "PerGame"):
        g = AllTimeLeadersGrids(per_mode_simple=mode, topx=TOP, timeout=90)
        frames = dict(zip(g.expected_data.keys(), g.get_data_frames()))
        for s in STATS:
            f = frames.get(f"{s}Leaders")
            if f is None or f.empty:
                continue
            val = s if s in f.columns else [c for c in f.columns if c not in ("PLAYER_ID", "PLAYER_NAME", "IS_ACTIVE_FLAG") and not c.endswith("_RANK")][0]
            rows.append(pd.DataFrame({"MODE": mode, "STAT": s, "PLAYER_ID": f["PLAYER_ID"].astype(int), "PLAYER_NAME": f["PLAYER_NAME"],
                                      "VALUE": f[val].astype(float), "ACTIVE": f.get("IS_ACTIVE_FLAG", pd.Series(["N"] * len(f))).eq("Y"),
                                      "RANK": f[f"{s}_RANK"] if f"{s}_RANK" in f.columns else range(1, len(f) + 1)}))
    out = pd.concat(rows, ignore_index=True).assign(FETCHED=pd.Timestamp.today().normalize())
    out.to_parquet(OUT, index=False)
    return out


if __name__ == "__main__":
    sys.path[:0] = [str(ROOT / "pipeline")]
    x = fetch()
    print(f"saved {OUT.name}: {len(x):,} rows, {x['STAT'].nunique()} stats, {x['MODE'].nunique()} modes")
