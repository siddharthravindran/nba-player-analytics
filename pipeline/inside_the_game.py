"""NBA.com's Inside the Game stats (tracking-based, from 2025-26 on), one parquet per stat and season.

    from inside_the_game import *
    fetch_inside_the_game("2026-27")             # every stat for one season, saved to data/inside_the_game/
    load_inside_the_game("leverage")             # every saved season of one stat, with a SEASON column
    python3 pipeline/inside_the_game.py 2025-26 2026-27

What each one is (NBA.com's pages under /inside-the-game; glossary at /news/inside-the-game-stat-glossary):
  shot_difficulty  shotqualityleaders: expected FG% of each shot for an average player (AVGSHOTQUALITY), FG% above
                   that, defender distance and hand height, shooter speed. Qualified shooters only.
  gravity          gravityleaders: how much a player pulls the defense, on and off the ball, perimeter and interior.
  leverage         leverageleaders: an impact metric (OFFENSE, DEFENSE, FULL) with parts (shooting, turnovers,
                   rebounds, creation, on-ball defense).
  handle_score     handlescore: one row per graded handle (a game moment), not per player.
  zone_defense     zonedefenseteamleaders: team zone-defense possessions and results.

The endpoints return nothing before 2025-26, so these can't be model inputs yet (the models train on 2015-16 on);
the nightly run (update_master.py --extras) saves the active season so the history builds up.
"""
import sys
import time

import pandas as pd
import requests
from nba_api.stats.library.http import NBAStatsHTTP

import nba_viz_utils  # noqa: F401  (installs the x-nba-stats headers on NBAStatsHTTP)
from nba_viz_utils import ACTIVE_SEASON, ACTIVE_SEASON_TYPE, DATA_DIR

__all__ = ["ENDPOINTS", "fetch_inside_the_game", "load_inside_the_game"]

FOLDER = DATA_DIR / "inside_the_game"
# name -> (endpoint, extra query parameters, key of the rows in the JSON)
ENDPOINTS = {
    "shot_difficulty": ("shotqualityleaders", {"TeamID": 0}, "shots"),
    "gravity": ("gravityleaders", {}, "leaders"),
    "leverage": ("leverageleaders", {}, "leaders"),
    "handle_score": ("handlescore", {}, "handleScores"),
    "zone_defense": ("zonedefenseteamleaders", {"type": "defense"}, "teamZoneDefense"),
}
FIRST_SEASON = "2025-26"
# saved each night under daily/ as well: Leverage ignores DateFrom/DateTo, Month, LastNGames and SeasonSegment
# (checked Dec 18, 2026), so testing it against our rating on part of a season needs our own dated copies
DAILY = ("leverage",)


def _path(name, season, season_type):
    return FOLDER / f"{name}_{season}_{season_type.replace(' ', '_').lower()}.parquet"


def _fetch(name, season, season_type, timeout=60, retries=3):
    endpoint, extra, key = ENDPOINTS[name]
    params = {"LeagueID": "00", "Season": season, "SeasonType": season_type, **extra}
    for attempt in range(retries):
        try:
            r = requests.get(f"https://stats.nba.com/stats/{endpoint}", params=params,
                             headers=dict(NBAStatsHTTP.headers), timeout=timeout)
            r.raise_for_status()
            return pd.DataFrame(r.json()[key])
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(5 * (attempt + 1))


def fetch_inside_the_game(season=ACTIVE_SEASON, season_type=ACTIVE_SEASON_TYPE, names=None, pause=1.5):
    """Fetch and save every stat in ENDPOINTS (or `names`) for one season. Returns {name: rows saved}.

    A stat that fails or comes back empty is skipped and its saved file left as it was."""
    if season < FIRST_SEASON:
        raise ValueError(f"Inside the Game starts in {FIRST_SEASON}")
    FOLDER.mkdir(parents=True, exist_ok=True)
    saved = {}
    for name in names or ENDPOINTS:
        try:
            d = _fetch(name, season, season_type)
            if d.empty:
                raise ValueError("no rows")
            d.insert(0, "SEASON", season)
            d.insert(1, "SEASON_TYPE", season_type)
            d.to_parquet(_path(name, season, season_type), index=False)
            if name in DAILY:                    # a dated copy too: the endpoint has no date filter, so this is the
                day = FOLDER / "daily"            # only way to know what it said partway through a season
                day.mkdir(exist_ok=True)
                d.to_parquet(day / f"{name}_{season}_{pd.Timestamp.now():%Y-%m-%d}.parquet", index=False)
            saved[name] = len(d)
        except Exception as e:
            print(f"⚠️ inside the game: {name} {season} not saved ({type(e).__name__}: {e})")
        time.sleep(pause)
    print(f"inside the game {season}: " + ", ".join(f"{k} {v}" for k, v in saved.items()))
    return saved


def load_inside_the_game(name, season_type=ACTIVE_SEASON_TYPE):
    """Every saved season of one stat, stacked."""
    files = sorted(FOLDER.glob(f"{name}_*_{season_type.replace(' ', '_').lower()}.parquet"))
    if not files:
        raise FileNotFoundError(f"nothing saved for {name}; run fetch_inside_the_game first")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


if __name__ == "__main__":
    for s in sys.argv[1:] or [ACTIVE_SEASON]:
        fetch_inside_the_game(s)
