"""NBA.com play-by-play (PlayByPlayV3, via nba_api) for every regular-season game, one parquet per game.

    python3 pipeline/pbp_backfill.py                      # every season in SEASONS, skipping games already saved
    python3 pipeline/pbp_backfill.py 2026-27              # one season (the nightly job can call this for last night's games)

Saved to data/pbp/<season>/<GAME_ID>.parquet with the columns in KEEP. Safe to stop and rerun: saved games are skipped.
For the win-probability model (game swing) and, later, rim deterrence. Paced at PAUSE seconds a request, with retries.
"""
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / x) for x in ("", "awards", "pipeline", "ratings", "salary", "site", "team")]

import pandas as pd  # noqa: E402

SEASONS = ["2022-23", "2023-24", "2024-25", "2025-26", "2026-27"]
OUT = ROOT / "data" / "pbp"
PAUSE = 0.7
KEEP = ["gameId", "actionNumber", "clock", "period", "teamId", "teamTricode", "personId", "playerName", "xLegacy",
        "yLegacy", "shotDistance", "shotResult", "isFieldGoal", "scoreHome", "scoreAway", "pointsTotal", "location",
        "description", "actionType", "subType", "shotValue", "actionId"]


import nba_throttle  # noqa: E402
nba_throttle.install("bulk")     # 2.5 s apart, 600 an hour, 3-hour back-off on trouble (Dec 26)


def fetch_game(gid, tries=4):
    from nba_api.stats.endpoints import playbyplayv3
    for k in range(tries):
        try:
            d = playbyplayv3.PlayByPlayV3(game_id=gid, timeout=30).get_data_frames()[0]
            if len(d):
                return d[[c for c in KEEP if c in d.columns]]
        except nba_throttle.NBABlocked:
            raise                        # in back-off: stop, don't knock again
        except Exception as e:
            print(f"   {gid}: {type(e).__name__}, retry {k + 1}", flush=True)
        time.sleep(5 * (k + 1))
    return None


def backfill(season):
    from team_projection import load_games
    games = load_games(season)
    folder = OUT / season
    folder.mkdir(parents=True, exist_ok=True)
    from win_prob import extra_games                       # the NBA Cup final: outside the standings' game log
    ids = list(games["GAME_ID"]) + list(extra_games(season)["GAME_ID"])
    todo = [g for g in ids if not (folder / f"{g}.parquet").exists()]
    print(f"{season}: {len(games)} games, {len(todo)} to fetch", flush=True)
    failed = []
    for i, gid in enumerate(todo, 1):
        d = fetch_game(gid)
        if d is None:
            failed.append(gid)
        else:
            d.to_parquet(folder / f"{gid}.parquet", index=False)
        if i % 100 == 0:
            print(f"   {season}: {i}/{len(todo)}", flush=True)
        time.sleep(PAUSE)
    print(f"{season}: done, {len(failed)} failed {failed[:10]}", flush=True)
    return failed


if __name__ == "__main__":
    for s in (sys.argv[1:] or SEASONS):
        backfill(s)
