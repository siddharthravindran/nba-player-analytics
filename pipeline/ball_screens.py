"""How teams guard ball screens: NBA.com's coverage tags, per team and per big.

    from ball_screens import *
    pairs = load_pairs("2026-27")                     # one row per handler's defender + screener's defender + coverage
    tm = team_coverage(pairs)                         # one row per team: share of ball screens in each coverage, ranks, PPP
    bg = big_coverage_tags(pairs)                     # one row per screener's defender: his coverage mix

Where it comes from: stats.nba.com's ballscreensplayer endpoint (NBA.com "Inside the Game: Ball Screens"), from
2025-26. Dribble handoffs count as ball screens. With TypeGrouping=defense each row is a pair of defenders (the ball
handler's and the screener's) and one coverage by the screener's defender: Drop, Switch, Blitz, Show, Up to Touch,
Contain, Other; "All" is the pair's total. Counted in ball screens (BALL_SCREENS); points per possession from POSS, PTS.

The coverage is what the screener's man did, so a guard-guard screen that's switched counts as Switch for the team, as
it should for a team's mix. The pairs list is NBA.com's own minimum (minBallScreens=Y), so a team's total is slightly
under all its screens; shares are what's read.

These replace the estimates in pnr_defense.py from 2025-26 on (checked against these tags there: the team drop estimate
had no signal).
"""
import json
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FIRST = "2025-26"
COVERAGES = ["Drop", "Switch", "Blitz", "Show", "Up to Touch", "Contain", "Other"]
GROUPS = {"Drop": "Drop", "Switch": "Switch", "Blitz": "Blitz",            # what a team page shows: three named ones,
          "Show": "Level", "Up to Touch": "Level", "Contain": "Level",      # the three small ones together (6% of screens),
          "Other": "Other"}                                                 # and the rest
GROUP_ORDER = ["Drop", "Switch", "Blitz", "Level", "Other"]
# NBA.com's glossary (Inside the Game, Oct 2025), the screener's defender: Drop sat back behind the screener toward the
# basket; Up to Touch up close to the screener at the level of the screen; Show stepped up toward the handler, then
# recovered; Contain stayed between handler and screener after the screen; Switch onto the handler; Blitz left the
# screener to trap the handler with his defender above the screen; Other anything else, such as staying attached
BIG_MIN = 150                                     # screens defended this season for a big's own row on a team page

__all__ = ["load_pairs", "team_coverage", "big_coverage_tags", "COVERAGES", "GROUPS", "GROUP_ORDER"]


def _path(season):
    return ROOT / "data" / f"ball_screens_def_{season}.parquet"


def _fetch(season):
    import nba_viz_utils  # noqa: F401  (adds the headers stats.nba.com wants)
    from nba_api.stats.library.http import NBAStatsHTTP
    r = NBAStatsHTTP().send_api_request("ballscreensplayer", parameters=dict(
        LeagueID="00", PerMode="Totals", Season=season, SeasonType="Regular Season", TypeGrouping="defense",
        minBallScreens="Y"), timeout=120)
    df = pd.DataFrame(json.loads(r.get_response())["playerBallScreenPairs"])
    keep = ["TEAM_ABBREVIATION", "BALL_HANDLER_DEFENDER_PLAYER_ID", "BALL_HANDLER_DEFENDER_PLAYER_NAME",
            "SCREENER_DEFENDER_PLAYER_ID", "SCREENER_DEFENDER_PLAYER_NAME", "SC_DEF_COVERAGE", "GP", "POSS", "PTS",
            "BALL_SCREENS"]
    return df[keep].rename(columns={"TEAM_ABBREVIATION": "TEAM", "SC_DEF_COVERAGE": "COVERAGE"})


def load_pairs(season, max_age_days=0, refresh=False):
    """The season's defensive pairs, from data/ unless the saved copy is older than max_age_days (0: fetch once a day).
    A failed fetch falls back to the saved copy."""
    p = _path(season)
    fresh = p.exists() and (date.today() - date.fromtimestamp(p.stat().st_mtime)).days <= max_age_days
    if fresh and not refresh:
        return pd.read_parquet(p)
    try:
        df = _fetch(season)
        if len(df):
            df.to_parquet(p, index=False)
            return df
    except Exception as ex:
        print(f"⚠️ ball screens not fetched ({type(ex).__name__}: {ex})")
    return pd.read_parquet(p) if p.exists() else None


def team_coverage(pairs):
    """One row per team: SCREENS, the share (0-100) in each of GROUP_ORDER and each coverage, a rank per group (1 = uses
    it most), PPP allowed on all its ball screens and PPP_RANK (1 = fewest)."""
    c = pairs[pairs["COVERAGE"] != "All"].assign(G=lambda x: x["COVERAGE"].map(GROUPS))
    n = c.groupby("TEAM")["BALL_SCREENS"].sum()
    out = (c.pivot_table(index="TEAM", columns="G", values="BALL_SCREENS", aggfunc="sum").reindex(columns=GROUP_ORDER)
           .fillna(0).div(n, axis=0) * 100)
    each = (c.pivot_table(index="TEAM", columns="COVERAGE", values="BALL_SCREENS", aggfunc="sum").reindex(columns=COVERAGES)
            .fillna(0).div(n, axis=0) * 100)
    out = out.join(each.add_prefix("C_"))
    out["SCREENS"] = n
    a = pairs[pairs["COVERAGE"] == "All"].groupby("TEAM")[["POSS", "PTS"]].sum()
    out["PPP"] = a["PTS"] / a["POSS"]
    for g in GROUP_ORDER:
        out[g + "_RANK"] = out[g].rank(ascending=False, method="min").astype(int)
    out["PPP_RANK"] = out["PPP"].rank(method="min").astype(int)
    return out


def big_coverage_tags(pairs, min_screens=BIG_MIN):
    """One row per screener's defender and team, with min_screens+ for that team: NAME, TEAM, SCREENS, a share per group,
    PPP on the screens he defended there."""
    c = pairs[pairs["COVERAGE"] != "All"].assign(G=lambda x: x["COVERAGE"].map(GROUPS))
    k = ["SCREENER_DEFENDER_PLAYER_ID", "TEAM"]
    n = c.groupby(k)["BALL_SCREENS"].sum()
    out = (c.pivot_table(index=k, columns="G", values="BALL_SCREENS", aggfunc="sum").reindex(columns=GROUP_ORDER)
           .fillna(0).div(n, axis=0) * 100)
    out["SCREENS"] = n
    a = pairs[pairs["COVERAGE"] == "All"]
    g = a.groupby(k)[["POSS", "PTS"]].sum()
    out["PPP"] = g["PTS"] / g["POSS"]
    out["NAME"] = a.drop_duplicates(k[0]).set_index(k[0])["SCREENER_DEFENDER_PLAYER_NAME"].reindex(out.index.get_level_values(0)).values
    out = out.reset_index().rename(columns={k[0]: "PLAYER_ID"})
    return out[out["SCREENS"] >= min_screens].sort_values("SCREENS", ascending=False).reset_index(drop=True)
