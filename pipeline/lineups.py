"""How every group of two to five teammates has done on the floor together (NBA.com lineups).

    python3 pipeline/lineups.py            # refresh data/lineups_current.parquet

Four requests, one per group size, each returning the league's 2,000 most-used groups of that size (far more than the
Lineups page ranks). update_master.py runs it nightly; a failed download leaves last night's file in place, and THROUGH
says which night the numbers run to.
"""
import time

import pandas as pd

from nba_viz_utils import ACTIVE_SEASON, ACTIVE_SEASON_TYPE, DATA_DIR   # importing it also sets the headers NBA.com needs

FILE = DATA_DIR / "lineups_current.parquet"
SIZES = (2, 3, 4, 5)
KEEP = ["GROUP_ID", "TEAM_ABBREVIATION", "GP", "MIN", "POSS", "OFF_RATING", "DEF_RATING", "NET_RATING"]


def fetch(n, season=ACTIVE_SEASON, season_type=ACTIVE_SEASON_TYPE, date_from="", date_to="", tries=3):
    from nba_api.stats.endpoints import leaguedashlineups
    for k in range(tries):
        try:
            x = leaguedashlineups.LeagueDashLineups(
                season=season, season_type_all_star=season_type, group_quantity=n, per_mode_detailed="Totals",
                measure_type_detailed_defense="Advanced", date_from_nullable=date_from, date_to_nullable=date_to,
                timeout=60).get_data_frames()[0]
            return x[KEEP].rename(columns={"TEAM_ABBREVIATION": "TEAM"}).assign(N=n)
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1))


def refresh(day):
    """Fetch every size through `day` and save them together; raises, and saves nothing, if any looks wrong."""
    day = pd.Timestamp(day)
    parts = []
    for n in SIZES:
        x = fetch(n, date_to=day.strftime("%m/%d/%Y"))
        ids = x["GROUP_ID"].str.strip("-").str.split("-")
        if x.empty or x["TEAM"].nunique() < 30 or not (ids.str.len() == n).all():
            raise ValueError(f"{n}-man lineups look wrong: {len(x)} rows, {x['TEAM'].nunique()} teams")
        parts.append(x)
        time.sleep(1)
    out = pd.concat(parts, ignore_index=True)
    if FILE.exists():
        old = pd.read_parquet(FILE)
        if (old["SEASON"].iloc[0] == ACTIVE_SEASON and out["MIN"].sum() < 0.9 * old["MIN"].sum()):
            raise ValueError("fewer lineup minutes than last time")
    out["SEASON"], out["THROUGH"] = ACTIVE_SEASON, day.normalize()
    out.to_parquet(FILE, index=False)
    print(f"💾 {FILE.name}: {len(out):,} groups through {day:%b %-d}")
    return out


if __name__ == "__main__":
    from update_master import game_night
    refresh(game_night())
