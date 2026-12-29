"""Who will the voters pick? A model of All-NBA voting, next to player_ranking's model of impact.

    from player_ranking import *
    from awards import *
    model = fit_rating_model(df_master)
    voters = fit_allnba_model(df_master, model)            # trains, prints how it did season by season
    predict_allnba(voters, df_master, model)               # this season: chance of a spot, projected team
    predict_allnba(voters, df_master, model, "2023-24")    # a past season, next to what really happened
    voters.weights                                         # what voters reward, largest first
    voters.check                                           # one row per season: hits out of 15
    predict_allstars(voters, df_master, model)             # 12 a conference plus the next five, same voting model
    pick_all_defense(model, df_master)                     # All-Defensive teams, from a second model trained on that vote
    fit_alldefense_model(df_master, model).weights         # what All-Defensive voters reward
    mip = fit_mip_model(df_master, model)                  # Most Improved: trained on who finished top five in that vote
    predict_mip(mip, df_master, model)                     # this season's candidates, with what changed
    mvp = fit_mvp_model(df_master, model)                  # MVP: trained on every player's share of the vote
    predict_mvp(mvp, df_master, model)                     # chance of winning and expected share of the vote

player_ranking answers "who has played best". This answers a different
question: given how voters have behaved since 2015-16, who gets a spot. The two
disagree where voters reward things impact metrics don't — scoring volume,
team record, games played and reputation.

How it works
  - One row per rotation player per season. Each stat is measured against that
    season's pool (z-scores), like the rating model.
  - A logistic regression on "made an All-NBA team", penalty chosen by leaving
    out one season at a time. The same leave-one-out runs give the accuracy
    check, so every season in voters.check was predicted without seeing it.
  - The 15 highest chances are the projected teams, five at a time. From
    2023-24 a player must be able to reach 65 games.

What it can't see: positions (teams were two guards, two forwards and a center
until 2022-23; the model ignores that), injuries still to come, appeals against
the 65-game rule, and narrative.
"""
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from bbref_stats import DATA_DIR, _get, fetch_injuries, fetch_mvp_tracker
from nba_viz_utils import SEASONS, norm_name
from player_ranking import _regular_season, rank_players
from salaries import ALLNBA_WEIGHT, _allnba_selections

VOTER_STATS = ["PTS", "REB", "AST", "STL", "BLK", "TS_PCT", "USG_PCT", "MIN", "W_PCT", "PIE", "BBR_BPM",
               "GP_SHARE", "RATING", "WINS_PACE", "PRIOR"]
LABELS = {"PTS": "scoring", "REB": "rebounds", "AST": "assists", "STL": "steals", "BLK": "blocks",
          "TS_PCT": "efficiency", "USG_PCT": "usage", "MIN": "minutes", "W_PCT": "team record", "PIE": "all-round production",
          "BBR_BPM": "BPM", "GP_SHARE": "games played", "RATING": "impact rating", "WINS_PACE": "wins added",
          "PRIOR": "past selections", "MU_DIFFICULTY_PER_100": "who he guards", "MU_TOP_SHARE_PCT": "time on top scorers"}
# Defensive win shares are Basketball-Reference's season total (BBR_DWS), not the master's DEF_WS: that is the NBA's
# per-game figure (short samples top it) and is empty for 2023-24. All-Defensive picks 2015-16 to 2025-26: 74 of 110
# (DEF_WS: 75; one spot, 2020-21, is noise), and voters' weight on it doubles.
DEFENSE_STATS = ["STL", "BLK", "DEFLECTIONS", "CONTESTED_SHOTS", "CHARGES_DRAWN", "DREB_PCT", "PCT_PLUSMINUS", "D_FG_PCT",
                 "DEF_RIM_FGA", "DEF_RIM_FG_PCT", "DEF_RATING", "ONOFF_DEF_RATING", "BBR_DWS", "MIN", "GP_SHARE", "W_PCT",
                 "BBR_DBPM", "D_RATING", "PRIOR"]
# All-Defensive voters (Dec 2026 test, each season predicted without seeing it): the counting stats per 36 minutes, so
# heavy minutes don't pass for defense, plus DSCORE, the "who deserves it" defensive score (deserving_alldefense), the
# strongest input (+1.20). First Team 36 of 55 right, from 31; spots 74 of 110, unchanged. Dončić 2026-27: 20th -> 19th by
# voter score, which fell 5.0% -> 3.2%. Caveat: some DSCORE choices were made by matching past teams, so the gain on past
# seasons flatters it a little. Tried and dropped: "a veteran never named to a team" (6 of the last 23 first-timers had
# 5+ seasons without one; +2 spots, likely luck).
ALLDEF_PER36 = ["STL", "BLK", "DEFLECTIONS", "CONTESTED_SHOTS", "CHARGES_DRAWN"]
# Then who he guards (Dec 11 test, same way): matchup difficulty and time on opponents' top scorers (2017-18 on; earlier
# seasons read as average), with steals and deflections per 36 left to DSCORE's activity part. Spots 76 of 110 (from 74),
# First Team 34 of 55 (from 36): the same within luck, 2015-16 and 2016-17 unchanged at 11 of 20. Kept because it is what
# voters reward (the hard assignment) and it stops gambling for steals from passing as defense: Doncic 2026-27 10.7%,
# 18th -> 6.4%, 26th (he guards the 141st-hardest assignment). With steals per 36 kept: 77 spots, 33 First Team, 9.0%.
ALLDEF_MATCHUPS = ["MU_DIFFICULTY_PER_100", "MU_TOP_SHARE_PCT"]
ALLDEF_STATS = ([f"{c}_36" if c in ALLDEF_PER36 else c for c in DEFENSE_STATS if c not in ("STL", "DEFLECTIONS")]
                + ["DSCORE"] + ALLDEF_MATCHUPS)
DSCORE_CACHE = Path(__file__).resolve().parents[1] / "data" / "alldef_dscore.parquet"   # finished seasons: computed once
LABELS.update({"DSCORE": "our defensive score", "STL_36": "steals per 36", "BLK_36": "blocks per 36",
               "DEFLECTIONS_36": "deflections per 36", "CONTESTED_SHOTS_36": "shots contested per 36",
               "CHARGES_DRAWN_36": "charges drawn per 36", "DEFLECTIONS": "deflections", "CONTESTED_SHOTS": "shots contested", "CHARGES_DRAWN": "charges drawn",
               "DREB_PCT": "defensive rebounding", "PCT_PLUSMINUS": "opponents shooting below their norm",
               "D_FG_PCT": "opponent FG%", "DEF_RIM_FGA": "rim shots defended", "DEF_RIM_FG_PCT": "opponent FG% at the rim",
               "DEF_RATING": "team defense with him on", "ONOFF_DEF_RATING": "defense on vs off court",
               "BBR_DWS": "defensive win shares", "BBR_DBPM": "defensive BPM", "D_RATING": "defensive impact rating"})
# Most Improved is about change, so its inputs are this season against his best of the last MIP_PEAK_SEASONS real
# seasons (UP_PEAK_...), plus who voters pass over: established stars (PRIOR_NBA), older players, and second-year
# players, whose jump is expected.
MIP_STATS = ["UP_PEAK_PTS", "UP_PEAK_MIN", "UP_PEAK_AST", "UP_PEAK_REB", "UP_PEAK_TS_PCT", "UP_PEAK_USG_PCT", "UP_PEAK_PIE",
             "UP_PEAK_RATING", "UP_PEAK_WINS_PACE", "UP_PEAK_W_PCT",
             "OVER_BEST_PTS", "PTS", "MIN", "W_PCT", "GP_SHARE", "BBR_AGE", "SOPHOMORE", "PRIOR_NBA", "PRIOR", "UP_STATURE"]
# UP_STATURE (_peak_climbs): held out 2016-17 to 2025-26, top-five spots 31 -> 32 of 50, winner model mean log chance
# -1.39 -> -1.35, winners first / top three unchanged (6 / 8). Franz Wagner 2026-27: 17.4% -> 13.9% to win, 1st -> 2nd.
# UP_PEAK_ in place of UP_ (changes from last season): a tie on the votes (top-five spots 32 -> 30 of 50, winners
# first 6 -> 7, top three 8 / 8, mean log chance -1.348 -> -1.360; both kinds side by side 32, 7, -1.339). Taken because
# a bounce-back from a lost or down year isn't a new level, as deserving_mip measures it and the market prices it:
# Franz Wagner 2026-27 (34 games in 2025-26) 16.6% -> 4.6% to win, 1st -> 5th; Mitchell 15.5% and Jerome 8.3% lead.
_CHANGES = ["PTS", "MIN", "AST", "REB", "TS_PCT", "USG_PCT", "PIE", "RATING", "WINS_PACE", "W_PCT"]
LABELS.update({"UP_PTS": "scoring jump", "UP_MIN": "more minutes", "UP_AST": "more assists", "UP_REB": "more rebounds",
               "UP_TS_PCT": "better efficiency", "UP_USG_PCT": "bigger role", "UP_PIE": "more all-round production",
               "UP_RATING": "better impact rating", "UP_WINS_PACE": "more wins added", "UP_W_PCT": "team improved",
               **{f"UP_PEAK_{c[3:]}": f"{v} (over his recent best)" for c, v in [("UP_PTS", "scoring jump"), ("UP_MIN", "more minutes"),
                  ("UP_AST", "more assists"), ("UP_REB", "more rebounds"), ("UP_TS_PCT", "better efficiency"), ("UP_USG_PCT", "bigger role"),
                  ("UP_PIE", "more all-round production"), ("UP_RATING", "better impact rating"), ("UP_WINS_PACE", "more wins added"),
                  ("UP_W_PCT", "team improved")]},
               "OVER_BEST_PTS": "scoring above his previous best", "UP_STATURE": "climb above his recent best (stature)", "BBR_AGE": "age", "SOPHOMORE": "second-year player", "PRIOR_NBA": "already an All-NBA player"})
# a "real" previous season: 20+ games. Held-out top-five picks are the same at 10, 15 and 20 (31 of 50), the winner
# ranks a little better at 20; and at 15 a short injured stint becomes the baseline (Ty Jerome 2026-27: 15 games at
# 19.7 points in 2025-26 hid his jump from 12.5, putting him at 0.5% to win against 4.3% at 20)
MIP_POOL_MIN, MIP_PREV_GP = 20.0, 20
                                             # or 20; 15 is a judgment (Ty Jerome's 15 games in 2025-26 count as his leap)
POOL_MIN, POOL_GP_SHARE = 24.0, 0.45         # every All-NBA player since 2015-16 clears both
DEFENSE_POOL_MIN = 20.0                      # All-Defensive specialists play less
GAMES_RULE_FROM, GAMES_RULE, SEASON_GAMES = "2023-24", 65, 82
# The league's count is not always the stat sheet's: in 2025-26 three First Team players show 64 games here
# (two won "extraordinary circumstances" appeals). One game of slack keeps the filter from ruling out real picks.
GAMES_SLACK = 1
# A season in progress: games played are projected to the end of the schedule for every award (_project_season).
# For All-Defensive the stats are also weighed against this many games of last season. 25 is a judgment, not fitted.
EARLY_PRIOR_GAMES = 25
_PULL_TO_LAST_SEASON = {"defense", "defense_norep", "dpoy"}
# Games a player is known to be missing from today, for the season in progress: {"Stephen Curry": 12}.
# Set it in the notebook (KNOWN_ABSENCES["Stephen Curry"] = 12) and every award counts those games as missed, in
# the games projection and the 65-game rule. Weeks to games: about 3.5 games a week. Clear it when he is back.
KNOWN_ABSENCES = {}
GAMES_PER_WEEK = 3.5
INDEFINITE_GAMES = 10                        # "out" with no timeline: about three weeks. A judgment, not fitted
# All-Star: coaches and media mark down players who have missed a lot by the vote. Starters are picked about
# 40 games in, reserves about 50. Not a cut-off: 41 of 275 All-Stars since 2015-16 had missed more than 10 games
# by Jan 31 (Jimmy Butler 19 in 2021-22; Stephen Curry 11, 15 and 11). Fitted on those seasons, one held out at a
# time, the odds are untouched through ALLSTAR_MISSED_FREE games missed and multiplied by about 0.67 for each game
# past it (12 missed x1, 15 x0.29, 20 x0.04). The held-out fit beat both no term and the old hard limit of 10.
ALLSTAR_VOTE_AT = {"starter": 40, "reserve": 50}
ALLSTAR_MISSED_FREE = 12
ALLSTAR_MISSED_PENALTY = 0.41       # log-odds per game missed past ALLSTAR_MISSED_FREE
# Teammate tax: coaches rarely give a mediocre team two All-Stars. A player who isn't his team's best candidate is
# marked down by how far below third in the conference the team is at the vote: 0 through 3rd, a third of a step
# per spot from 4th, TAX_MAX_STEPS at 9th and below. The size of a step is fitted (fit_allstar_model).
TAX_FREE_RANK, TAX_SPOTS_PER_STEP, TAX_MAX_STEPS = 3, 3, 2
EARLY_PRIOR_MIN_GP = 20                      # a "last season" shorter than this is skipped for the one before
_TEAM_STATS = ["W_PCT", "DEF_RATING", "ONOFF_DEF_RATING"]         # say little about him once he has changed teams
_NOT_PROJECTED = ["PRIOR", "PRIOR_NBA", "SOPHOMORE", "BBR_AGE"]   # facts about him, not this season's play
PENALTIES = (0.01, 0.03, 0.1, 0.3, 1.0)
TEAM_NAMES = {3: "1st", 2: "2nd", 1: "3rd"}
DEFENSE_TEAM_NAMES = {2: "1st", 1: "2nd"}
EAST = {"ATL", "BOS", "BKN", "CHA", "CHI", "CLE", "DET", "IND", "MIA", "MIL", "NYK", "ORL", "PHI", "TOR", "WAS"}


def _conf_now(names, teams):
    """East/West for this season's award tables, by the team a player is on now: a traded player who hasn't played for
    his new team yet (team_projection.KNOWN_MOVES) is voted on in his new conference. Dec 29, 2026: Anthony Davis, traded
    to Golden State, was still counted in the East."""
    try:
        from team_projection import KNOWN_MOVES
        moves = {norm_name(n): t for n, t in KNOWN_MOVES.items()}
    except Exception:
        moves = {}
    now = [moves.get(norm_name(n), t) if isinstance(n, str) else t for n, t in zip(names, teams)]
    return np.where(pd.Series(now).isin(EAST), "East", "West")

__all__ = ["KNOWN_ABSENCES", "AWARD_ABSENCES", "use_injury_report", "add_absences", "load_overrides", "fit_allstar_model", "save_award_snapshot", "award_movers", "AllNBAModel", "fit_roy_model", "predict_roy", "fit_mip_winner_model", "fit_smoy_model", "predict_smoy", "fit_allnba_model", "predict_allnba", "predict_allstars", "deserving_allstars", "deserving_allnba", "picked_vs_deserving", "deserving_mvp", "mvp_history", "fit_dpoy_model", "predict_dpoy", "deserving_dpoy", "dpoy_history", "deserving_roy", "deserving_smoy", "deserving_mip", "deserving_alldefense", "award_history", "defense_categories", "fit_alldefense_model", "pick_all_defense",
           "fit_mip_model", "predict_mip", "fit_mvp_model", "predict_mvp",
           "fit_allrookie_model", "predict_allrookie", "deserving_allrookie", "fit_clutch_model", "predict_clutch", "deserving_clutch"]


@dataclass
class AllNBAModel:
    weights: pd.Series               # per stat, in standard deviations; largest first
    intercept: float
    penalty: float
    seasons: list
    check: pd.DataFrame = field(default=None, repr=False)      # leave-one-season-out results
    missed: pd.DataFrame = field(default=None, repr=False)     # every wrong call in those runs
    award: str = "nba"                                         # "nba", "defense", "mip" or "mvp"
    tax: tuple = None                                          # All-Star only: (intercept, weight on the score, teammate tax)
    temperature: float = 1.0                                   # MVP only: sharpens vote shares into a chance of winning


def _alldefense_selections(refresh=False):
    """All-Defensive teams from Basketball-Reference, one row per selection: name_key, yr, weight (1st = 2, 2nd = 1)."""
    cache = DATA_DIR / "alldefense_raw.parquet"
    if cache.exists() and not refresh:
        raw = pd.read_parquet(cache)
    else:
        from io import StringIO
        html = _get("https://www.basketball-reference.com/awards/all_defense.html")
        start = html.find('<table', html.find('id="div_awards_all_defense"'))
        raw = pd.read_html(StringIO(html[start:html.find("</table>", start) + 8]))[0]
        raw.columns = [str(c) for c in raw.columns]
        raw = raw.astype(object).where(raw.notna(), None).astype("string")
        raw.to_parquet(cache)
    raw = raw[raw["Lg"] == "NBA"]
    long = raw.melt(id_vars=["Season", "Tm"], value_vars=[c for c in raw.columns if c.startswith("Unnamed")],
                    value_name="player").dropna(subset=["player"])
    long["name_key"] = long["player"].str.replace(r"\s*\(T\)$", "", regex=True).map(norm_name)
    long = long[long["Season"].isin(SEASONS)]
    long["yr"] = long["Season"].str[:4].astype(int)
    long["weight"] = long["Tm"].map({"1st": 2, "2nd": 1})
    return long[["name_key", "yr", "weight"]]


def _allrookie_selections(refresh=False):
    """All-Rookie teams from Basketball-Reference, one row per selection: name_key, yr, weight (1st = 2, 2nd = 1)."""
    cache = DATA_DIR / "allrookie_raw.parquet"
    if cache.exists() and not refresh:
        raw = pd.read_parquet(cache)
    else:
        from io import StringIO
        html = _get("https://www.basketball-reference.com/awards/all_rookie.html")
        start = html.find('<table', html.find('id="div_awards_all_rookie"'))
        raw = pd.read_html(StringIO(html[start:html.find("</table>", start) + 8]))[0]
        raw.columns = [str(c) for c in raw.columns]
        raw = raw.astype(object).where(raw.notna(), None).astype("string")
        raw.to_parquet(cache)
    raw = raw[raw["Lg"] == "NBA"]
    long = raw.melt(id_vars=["Season", "Tm"], value_vars=[c for c in raw.columns if c.startswith("Unnamed")],
                    value_name="player").dropna(subset=["player"])
    long["name_key"] = long["player"].str.replace(r"\s*\(T\)$", "", regex=True).map(norm_name)
    long["name_key"] = long["name_key"].replace({"gregory jackson": "gg jackson"})       # NBA.com's name for him
    long["yr"] = long["Season"].str[:4].astype(int)
    long["SEASON"] = long["Season"]
    long["weight"] = long["Tm"].map({"1st": 2, "2nd": 1})
    return long[["name_key", "yr", "SEASON", "weight"]]


def _mip_selections(refresh=False):
    """Top five in each season's Most Improved Player vote (Basketball-Reference): name_key, yr, weight, finish."""
    cache = DATA_DIR / "mip_voting.parquet"
    if cache.exists() and not refresh:
        raw = pd.read_parquet(cache)
    else:
        from io import StringIO
        frames = []
        for year in range(2017, int(max(SEASONS)[:4]) + 1):
            html = _get(f"https://www.basketball-reference.com/awards/awards_{year}.html")
            at = html.find('id="mip"')
            if at < 0:
                continue                                                    # not voted on yet
            t = pd.read_html(StringIO(html[html.rfind("<table", 0, at):html.find("</table>", at) + 8]))[0]
            t.columns = [c[-1] if isinstance(c, tuple) else c for c in t.columns]
            t = t[["Rank", "Player", "Age", "Tm", "First", "Pts Won", "Pts Max", "Share"]].copy()
            t.insert(0, "SEASON", f"{year - 1}-{str(year)[2:]}")
            frames.append(t)
        raw = pd.concat(frames, ignore_index=True)
        raw = raw.astype(object).where(raw.notna(), None).astype("string")
        raw.to_parquet(cache)
    raw = raw.assign(finish=raw.groupby("SEASON").cumcount() + 1)           # the page lists most votes first
    top = raw[raw["finish"] <= 5]
    return pd.DataFrame({"name_key": top["Player"].map(norm_name), "yr": top["SEASON"].str[:4].astype(int),
                         "weight": 1, "finish": top["finish"]})


def _mvp_votes(refresh=False):
    """Every player who got an MVP vote (Basketball-Reference): name_key, yr, weight, finish, share.

    share is the page's Share column: points won over points possible, so the
    winner is near 1 and a season's shares add up to about 2.6. weight is the
    share in thousandths, an integer like the other awards' weights; PRIOR adds
    up the last three seasons of it ("past MVP votes").
    """
    cache = DATA_DIR / "mvp_voting.parquet"
    if cache.exists() and not refresh:
        raw = pd.read_parquet(cache)
    else:
        from io import StringIO
        frames = []
        for year in range(int(min(SEASONS)[:4]) + 1, int(max(SEASONS)[:4]) + 1):
            html = _get(f"https://www.basketball-reference.com/awards/awards_{year}.html")
            at = html.find('id="mvp"')
            if at < 0:
                continue                                                    # not voted on yet
            t = pd.read_html(StringIO(html[html.rfind("<table", 0, at):html.find("</table>", at) + 8]))[0]
            t.columns = [c[-1] if isinstance(c, tuple) else c for c in t.columns]
            t = t[["Rank", "Player", "Age", "Tm", "First", "Pts Won", "Pts Max", "Share"]].copy()
            t.insert(0, "SEASON", f"{year - 1}-{str(year)[2:]}")
            frames.append(t)
        raw = pd.concat(frames, ignore_index=True)
        raw = raw.astype(object).where(raw.notna(), None).astype("string")
        raw.to_parquet(cache)
    share = pd.to_numeric(raw["Share"], errors="coerce").fillna(0.0)
    return pd.DataFrame({"name_key": raw["Player"].map(norm_name), "yr": raw["SEASON"].str[:4].astype(int),
                         "weight": (share * 1000).round().astype(int), "finish": raw.groupby("SEASON").cumcount() + 1,
                         "share": share})


def _dpoy_votes(refresh=False):
    """Every player who got a Defensive Player of the Year vote (Basketball-Reference): name_key, yr, weight, finish, share.

    Built like _mvp_votes: weight is the share in thousandths; PRIOR adds up the last three seasons of it."""
    cache = DATA_DIR / "dpoy_voting.parquet"
    if cache.exists() and not refresh:
        raw = pd.read_parquet(cache)
    else:
        from io import StringIO
        frames = []
        for year in range(int(min(SEASONS)[:4]) + 1, int(max(SEASONS)[:4]) + 1):
            html = _get(f"https://www.basketball-reference.com/awards/awards_{year}.html")
            at = html.find('id="dpoy"')
            if at < 0:
                continue                                                    # not voted on yet
            tb = pd.read_html(StringIO(html[html.rfind("<table", 0, at):html.find("</table>", at) + 8]))[0]
            tb.columns = [c[-1] if isinstance(c, tuple) else c for c in tb.columns]
            tb = tb[["Rank", "Player", "Age", "Tm", "First", "Pts Won", "Pts Max", "Share"]].copy()
            tb.insert(0, "SEASON", f"{year - 1}-{str(year)[2:]}")
            frames.append(tb)
        raw = pd.concat(frames, ignore_index=True)
        raw = raw.astype(object).where(raw.notna(), None).astype("string")
        raw.to_parquet(cache)
    share = pd.to_numeric(raw["Share"], errors="coerce").fillna(0.0)
    return pd.DataFrame({"name_key": raw["Player"].map(norm_name), "yr": raw["SEASON"].str[:4].astype(int),
                         "weight": (share * 1000).round().astype(int), "finish": raw.groupby("SEASON").cumcount() + 1,
                         "share": share})


RISING_STARS_TEAMS = {"Team Candace"}       # 2025's tournament included a rookie/sophomore team; not All-Stars


def _allstar_marked(refresh=False):
    """Players marked All-Star ("AS") in each season's Basketball-Reference per-game table: name_key, yr.

    Catches selections the game pages miss (players who sat out for protocols
    or anything else); it includes replacements, which _allstar_selections
    takes back out using the game notes.
    """
    cache = DATA_DIR / "allstar_awards.parquet"
    if cache.exists() and not refresh:
        return pd.read_parquet(cache)
    from io import StringIO
    rows = []
    for year in range(int(min(SEASONS)[:4]) + 1, int(max(SEASONS)[:4]) + 1):
        html = _get(f"https://www.basketball-reference.com/leagues/NBA_{year}_per_game.html")
        at = html.find('id="per_game_stats"')
        if at < 0:
            continue
        t = pd.read_html(StringIO(html[html.rfind("<table", 0, at):html.find("</table>", at) + 8]))[0]
        if "Awards" not in t.columns:
            continue
        names = t.loc[t["Awards"].astype(str).str.contains(r"\bAS\b", na=False), "Player"].unique()
        rows += [{"name_key": norm_name(n), "yr": year - 1} for n in names]
    out = pd.DataFrame(rows).drop_duplicates()
    out.to_parquet(cache)
    return out


def _allstar_selections(refresh=False):
    """Every All-Star selection since 2015-16 (Basketball-Reference box scores): name_key, yr, weight.

    The box scores list who played; the notes add players selected who didn't
    play (injury, health and safety protocols, coach's decision) and name their replacements, who are taken
    out: a replacement is the commissioner's pick, not the vote's. From 2025
    the game is a tournament over several pages, and the Rising Stars team is
    left out (RISING_STARS_TEAMS).
    """
    cache = DATA_DIR / "allstar_rosters.parquet"
    if cache.exists() and not refresh:
        raw = pd.read_parquet(cache)
    else:
        from io import StringIO
        rows = []
        for year in range(int(min(SEASONS)[:4]) + 1, int(max(SEASONS)[:4]) + 1):
            main = _get(f"https://www.basketball-reference.com/allstar/NBA_{year}.html")
            games = sorted(set(re.findall(rf'href="/allstar/({year}02\d+NBA)\.html"', main)))
            pages = [main] + [_get(f"https://www.basketball-reference.com/allstar/{g}.html") for g in games]
            for html in pages:
                if "line_score" not in html:
                    continue
                for tid in re.findall(r'<table[^>]*id="([^"]+)"', html):
                    if tid == "line_score":
                        continue
                    at = html.find(f'id="{tid}"')
                    t = pd.read_html(StringIO(html[html.rfind("<table", 0, at):html.find("</table>", at) + 8]))[0]
                    for p in t.iloc[:, 0]:
                        if isinstance(p, str) and p not in ("Reserves", "Starters", "Team Totals"):
                            rows.append({"yr": year - 1, "player": p, "team": tid, "kind": "played"})
                text = re.sub(r"<[^>]+>", "", html)
                # any "did not play" note: hurt, health and safety protocols, coach's decision; all were selected
                for who, team, rest in re.findall(r"([A-Z][\w.'\- ]{2,40}?) \(([^()]+)\): Did not play[^;\n]*;?([^\n]{0,120})", text):
                    rows.append({"yr": year - 1, "player": who.strip(), "team": team, "kind": "injured"})
                    for sub in re.findall(r"Replaced by ([A-Z][\w.'\- ]+?)(?:$| and|\s{2})", rest) + \
                               re.findall(r"([A-Z][\w.'\- ]+?) named as replacement", rest):
                        rows.append({"yr": year - 1, "player": sub.strip(), "team": team, "kind": "replacement"})
        raw = pd.DataFrame(rows).drop_duplicates()
        raw.to_parquet(cache)
    raw = raw[~raw["team"].isin(RISING_STARS_TEAMS)].assign(name_key=lambda r: r["player"].map(norm_name))
    marked = _allstar_marked(refresh)                       # every All-Star by Basketball-Reference's awards column
    out = pd.concat([raw.loc[raw["kind"].isin(["played", "injured"]), ["name_key", "yr"]], marked]).drop_duplicates()
    subs = raw.loc[raw["kind"] == "replacement", ["name_key", "yr"]].drop_duplicates()
    out = out.merge(subs, how="left", indicator=True).query("_merge == 'left_only'").drop(columns="_merge")
    return out.assign(weight=1)


_AWARDS = {   # award -> (selections, stats, minimum minutes, team labels)
    "nba": (_allnba_selections, VOTER_STATS, POOL_MIN, TEAM_NAMES),
    "defense": (_alldefense_selections, ALLDEF_STATS, DEFENSE_POOL_MIN, DEFENSE_TEAM_NAMES),
    "defense_norep": (_alldefense_selections, [s for s in DEFENSE_STATS if s != "PRIOR"], DEFENSE_POOL_MIN, DEFENSE_TEAM_NAMES),
    "mip": (_mip_selections, MIP_STATS, MIP_POOL_MIN, {1: "top 5"}),
    "mvp": (_mvp_votes, VOTER_STATS, POOL_MIN, {1: "MVP"}),
    "dpoy": (_dpoy_votes, DEFENSE_STATS, DEFENSE_POOL_MIN, {1: "DPOY"}),
    # no impact rating: it overlaps wins added (0.95 correlation), so it took a negative weight and cancelled it out
    "star": (_allstar_selections, [s for s in VOTER_STATS if s != "RATING"], POOL_MIN, {1: "All-Star"}),
}
MVP_PENALTIES = (0.003, 0.01, 0.03, 0.1, 0.3)


_PEAK_CLIMBS = {}


def _peak_climbs(df_master, rating_model, min_minutes_before=1000):
    """{(PLAYER_ID, yr): stature climb}, every season: log(his best stature rank in the last MIP_PEAK_SEASONS seasons with
    min_minutes_before) - log(his rank that season), as deserving_mip measures it. For the Most Improved voter model."""
    from player_ranking import fit_rating_model
    key = (id(df_master), id(rating_model), min_minutes_before, MIP_PEAK_SEASONS)
    if key not in _PEAK_CLIMBS:
        bpm = fit_rating_model(df_master, target="bpm", verbose=False)
        rows = []
        for season in sorted(_regular_season(df_master)["SEASON"].unique()):
            w = _wins_added(df_master, rating_model, bpm, season, min_min=10)
            rows.append(pd.DataFrame({"PID": w.index.astype("int64"), "yr": int(season[:4]), "RANK": _stature_rank(w).reindex(w.index).to_numpy(),
                                      "FULL": (w["MIN"] * w["GP"] >= min_minutes_before).to_numpy()}))
        r = pd.concat(rows, ignore_index=True).dropna(subset=["RANK"])
        best = r[r["FULL"]]
        before = pd.concat([best.assign(yr=best["yr"] + b) for b in range(1, MIP_PEAK_SEASONS + 1)]).groupby(["PID", "yr"])["RANK"].min()
        now = r.set_index(["PID", "yr"])["RANK"]
        _PEAK_CLIMBS[key] = (np.log(before.reindex(now.index)) - np.log(now)).dropna().to_dict()
    return _PEAK_CLIMBS[key]


def _dscores(df_master, rating_model, table):
    """DSCORE (deserving_alldefense's defensive score) for every row of a voter table, keyed by name and season.
    Finished seasons come from DSCORE_CACHE, computed once; the season in progress is computed fresh. Players outside
    the deserving pool get their season's lowest score."""
    seasons = sorted(table["SEASON"].unique())
    now = _regular_season(df_master)["SEASON"].max()
    cache = pd.read_parquet(DSCORE_CACHE) if DSCORE_CACHE.exists() else pd.DataFrame(columns=["SEASON", "name_key", "DSCORE"])
    todo = [x for x in seasons if x == now or x not in set(cache["SEASON"])]
    if todo:
        from player_ranking import fit_rating_model
        bpm = fit_rating_model(df_master, target="bpm", verbose=False)
        fresh = []
        for x in todo:
            d = deserving_alldefense(df_master, rating_model, bpm, x, next_up=1000)
            fresh.append(pd.DataFrame({"SEASON": x, "name_key": d["Player"].map(norm_name), "DSCORE": d["DSCORE"].astype(float)}))
        fresh = pd.concat(fresh, ignore_index=True)
        done = fresh[fresh["SEASON"] != now]
        if len(done):
            pd.concat([cache[~cache["SEASON"].isin(set(done["SEASON"]))], done], ignore_index=True).to_parquet(DSCORE_CACHE, index=False)
        cache = pd.concat([cache[~cache["SEASON"].isin(todo)], fresh], ignore_index=True)
    look = cache.drop_duplicates(["SEASON", "name_key"]).set_index(["SEASON", "name_key"])["DSCORE"]
    out = pd.Series([look.get((x, k), np.nan) for x, k in zip(table["SEASON"], table["name_key"])], index=table.index, dtype=float)
    return out.groupby(table["SEASON"]).transform(lambda v: v.fillna(v.min()))


def _voter_table(df_master, rating_model, award="nba"):
    """One row per rotation player per season with the stats voters see, and what the voters did."""
    selections, stats, pool_min, _ = _AWARDS[award]
    df = _regular_season(df_master)
    parts, in_progress = [], None
    for season in sorted(df["SEASON"].unique()):
        rated = rank_players(rating_model, df_master, season, min_min=0, min_gp=0).set_index("PLAYER_ID")
        one = df[df["SEASON"] == season].set_index("PLAYER_ID")
        one = one.join(rated[["RATING", "D_RATING", "WINS_82"]].rename(columns={"WINS_82": "WINS_PACE"}), how="inner")
        team_games = one.groupby("TEAM_ABBREVIATION")["GP"].transform("max").clip(lower=1)
        # a team's busiest player can have missed a game (Orlando, Dec 2026: most 25 of 26), so this season's team
        # games come from NBA.com's team table when it's there
        tf = Path(__file__).resolve().parents[1] / "data" / f"team_teams_{season.replace('-', '_')}_regular_season.parquet"
        if tf.exists():
            real = pd.read_parquet(tf).set_index("TEAM")["GP"]
            team_games = pd.concat([team_games, one["TEAM_ABBREVIATION"].map(real)], axis=1).max(axis=1)
        most = min(one["GP"].max(), SEASON_GAMES)             # a traded player can appear in 83 or 84
        # a finished season is judged against the league's schedule; one in progress against his own team's
        played = team_games if most < 0.9 * SEASON_GAMES and season == df["SEASON"].max() else most
        in_progress = season if isinstance(played, pd.Series) else in_progress
        one["TEAM_GAMES"] = team_games if isinstance(played, pd.Series) else most
        one["GP_SHARE"] = (one["GP"] / played).clip(upper=1.0)
        parts.append(one.reset_index())
    table = pd.concat(parts, ignore_index=True)
    out = table["PLAYER_NAME"].map(KNOWN_ABSENCES) if KNOWN_ABSENCES else pd.Series(np.nan, index=table.index)
    table["OUT"] = out.where(table["SEASON"] == in_progress).fillna(0).astype(float)
    from team_projection import RETURNING
    unknown = set(KNOWN_ABSENCES) - set(df.loc[df["SEASON"] == in_progress, "PLAYER_NAME"]) - set(RETURNING)
    unknown = {n for n in unknown if _contract_team(n) is None}          # yet to play but under contract: fine
    if unknown:
        print(f"⚠️ KNOWN_ABSENCES names not found this season: {sorted(unknown)}")
    table = table.sort_values("GP").drop_duplicates(["PLAYER_ID", "SEASON"], keep="last").sort_index().reset_index(drop=True)
    table["name_key"] = table["PLAYER_NAME"].map(norm_name)
    table["yr"] = table["SEASON"].str[:4].astype(int)
    for c in ALLDEF_PER36:
        if f"{c}_36" in stats:
            table[f"{c}_36"] = table[c] * 36 / table["MIN"].clip(lower=8)
    if "DSCORE" in stats:
        table["DSCORE"] = _dscores(df_master, rating_model, table)

    # this season against his last real season (20+ games): last season, or the one before if he barely played
    # (Ty Jerome 2026-27: 15 games in 2025-26, so 2024-25 is the baseline). UP_PTS and so on.
    # every season in the master, not only the rated ones: a short season can be missing from rank_players
    every = df.sort_values("GP").drop_duplicates(["PLAYER_ID", "SEASON"], keep="last")
    every = every.assign(yr=every["SEASON"].str[:4].astype(int))[["PLAYER_ID", "yr", "GP"] + [c for c in _CHANGES if c in df.columns]]
    every = every.merge(table[["PLAYER_ID", "yr"] + [c for c in _CHANGES if c not in df.columns]], on=["PLAYER_ID", "yr"], how="left")
    seasons = every[["PLAYER_ID", "yr", "GP"] + _CHANGES].apply(lambda c: pd.to_numeric(c, errors="coerce") if c.name != "PLAYER_ID" else c)
    seasons = seasons[seasons["GP"] >= MIP_PREV_GP].rename(columns={c: f"PREV_{c}" for c in ["GP"] + _CHANGES})
    last = None
    for back in (1, 2):
        b = seasons.assign(yr=seasons["yr"] + back).set_index(["PLAYER_ID", "yr"])
        last = b if last is None else last.combine_first(b)
    table = table.merge(last.reset_index(), on=["PLAYER_ID", "yr"], how="left")
    for c in _CHANGES:
        table[f"UP_{c}"] = pd.to_numeric(table[c], errors="coerce") - table[f"PREV_{c}"]
    # scoring against his best earlier season, not just last season: voters reward a new level, not a bounce-back
    # (49 of 50 top-five finishers were above their previous best; none of 86 three-point bounce-backs made it)
    real = every.loc[every["GP"] >= MIP_PREV_GP, ["PLAYER_ID", "yr", "PTS"]].assign(PTS=lambda t: pd.to_numeric(t["PTS"], errors="coerce"))
    then = table[["PLAYER_ID", "yr"]].reset_index().merge(real, on="PLAYER_ID", suffixes=("", "_then"))
    table["BEST_PTS"] = then[then["yr_then"] < then["yr"]].groupby("index")["PTS"].max().reindex(table.index)
    table["OVER_BEST_PTS"] = (pd.to_numeric(table["PTS"], errors="coerce") - table["BEST_PTS"]).fillna(table["UP_PTS"])
    # UP_PEAK_...: each change against his best of the last MIP_PEAK_SEASONS real seasons, not last season's
    peak = pd.concat([seasons.assign(yr=seasons["yr"] + b) for b in range(1, MIP_PEAK_SEASONS + 1)]).groupby(["PLAYER_ID", "yr"]).max()
    peak = peak.reindex(pd.MultiIndex.from_frame(table[["PLAYER_ID", "yr"]]))
    for c in _CHANGES:
        table[f"UP_PEAK_{c}"] = pd.to_numeric(table[c], errors="coerce").to_numpy() - peak[f"PREV_{c}"].to_numpy()
    debut = table.groupby("PLAYER_ID")["yr"].transform("min")
    first_data_year = table["yr"].min()                    # everyone "debuts" in the first season of the data
    table["SOPHOMORE"] = ((debut == table["yr"] - 1) & (debut > first_data_year)).astype(float)

    picks = selections()
    made = picks.set_index(["name_key", "yr"])["weight"]
    table["VOTES"] = [made.get(k, 0) for k in zip(table["name_key"], table["yr"])]
    table["VOTES"] = table["VOTES"].fillna(0).astype(int)
    table["DECIDED"] = table["yr"].isin(picks["yr"].unique())
    by_player = {k: g for k, g in picks.groupby("name_key")}
    prior = []
    for key, year in zip(table["name_key"], table["yr"]):
        g = by_player.get(key)
        prior.append(0 if g is None else g.loc[(g["yr"] < year) & (g["yr"] >= year - 3), "weight"].sum())
    table["PRIOR"] = prior
    if award == "mip":
        stars = {k: g for k, g in _allnba_selections().groupby("name_key")}
        table["PRIOR_NBA"] = [0 if stars.get(k) is None else stars[k].loc[stars[k]["yr"] < y, "weight"].sum()
                              for k, y in zip(table["name_key"], table["yr"])]
        if "finish" in picks.columns:
            table["FINISH"] = [picks.set_index(["name_key", "yr"])["finish"].get(k, np.nan) for k in zip(table["name_key"], table["yr"])]
        table = table[table["PREV_GP"] >= MIP_PREV_GP]
        if "UP_STATURE" in stats:
            climb = _peak_climbs(df_master, rating_model)
            table["UP_STATURE"] = [climb.get(k, np.nan) for k in zip(table["PLAYER_ID"].astype("int64"), table["yr"])]

    pool = table[(table["MIN"] >= pool_min) & (table["GP_SHARE"] >= POOL_GP_SHARE)].copy()
    pool["REACH_65"] = _reach_chance(pool, in_progress)
    for spot, at in ALLSTAR_VOTE_AT.items():
        pool[f"ALLSTAR_OK_{spot.upper()}"] = _allstar_chance(pool, in_progress, at)
    left_out = table[(table["VOTES"] > 0) & ~table.index.isin(pool.index)]
    if len(left_out):
        print(f"⚠️ {len(left_out)} selected players fall outside the pool: "
              f"{left_out[['PLAYER_NAME', 'SEASON']].values.tolist()[:5]}")
    pool["STOCKS"] = pd.to_numeric(pool["STL"], errors="coerce") + pd.to_numeric(pool["BLK"], errors="coerce")
    X = pool[stats].apply(pd.to_numeric, errors="coerce").astype(float)
    by_season = X.groupby(pool["SEASON"])
    Z = ((X - by_season.transform("mean")) / by_season.transform("std").replace(0, np.nan)).clip(-5, 5).fillna(0)
    if in_progress and (pool["SEASON"] == in_progress).any():
        # Games are projected for every award. Stats are pulled toward last season only for All-Defensive:
        # defensive numbers are the noisiest after a dozen games, and that vote leans on reputation. Scoring and
        # role settle fast and a real leap (a second-year player) should count, so All-NBA, All-Star and
        # Most Improved are scored on this season as it stands.
        Z = _project_season(table, pool, X, Z, in_progress, stats_too=award in _PULL_TO_LAST_SEASON)
    return pool, Z


def _project_season(table, pool, X, Z, season, stats_too=True):
    """Score a season in progress on where each player is headed, not on the games so far.

    Twelve games are noisy, and the vote is on 82. Each stat is pulled toward
    the player's own last season (the one before, if he barely played), by how
    much of the season is left: about 40% this season's numbers after 12 games,
    80% at the halfway mark, all of it by the end. A player with no last season
    is pulled toward the average rotation player. Team stats are pulled toward
    average if he has changed teams. The UP_ changes are pulled toward "no change".

    Games played is projected too: the games he has, plus the rest of the
    schedule at the usual rate for a rotation player (about 82%), the same for
    everyone. So the games he has already missed count for what they are, and
    four missed games in November no longer look like missing a third of a season.

    Only the scoring changes. The stats shown in the tables stay the real ones.
    stats_too=False projects the games and leaves the stats as they are.
    """
    here = (pool["SEASON"] == season).to_numpy()
    cur, stats, year = pool[here], list(Z.columns), int(season[:4])
    by_season = X.groupby(pool["SEASON"])
    mean, spread = by_season.mean(), by_season.std().replace(0, np.nan)
    ups = [c for c in stats if c.startswith("UP_")]
    levels = [c for c in stats if c in table.columns and c not in ups + _NOT_PROJECTED + ["GP_SHARE"]]

    prior = None                                           # each player's last real season, in that season's z-scores
    for back in (1, 2):
        then = table[(table["yr"] == year - back) & (table["GP"] >= EARLY_PRIOR_MIN_GP)].set_index("PLAYER_ID")
        if then.empty or then["SEASON"].iloc[0] not in mean.index:
            continue
        s = then["SEASON"].iloc[0]
        z = ((then[levels].apply(pd.to_numeric, errors="coerce") - mean.loc[s, levels]) / spread.loc[s, levels]).clip(-5, 5)
        z = z.assign(_TEAM=then["TEAM_ABBREVIATION"])
        prior = z if prior is None else prior.combine_first(z)
    if prior is None:
        return Z
    prior = prior.reindex(cur["PLAYER_ID"].to_numpy())
    prior.index = cur.index

    target = pd.DataFrame(0.0, index=cur.index, columns=stats)
    target[levels] = prior[levels].astype(float).fillna(0.0)
    moved = (prior["_TEAM"] != cur["TEAM_ABBREVIATION"]).to_numpy()
    target.loc[moved, [c for c in _TEAM_STATS if c in levels]] = 0.0
    for c in ups:
        target[c] = -mean.loc[season, c] / spread.loc[season, c]             # "no change from last season"

    games = cur["GP"].astype(float)
    left = (SEASON_GAMES - cur["TEAM_GAMES"]).clip(lower=0).astype(float)
    rest = games / (games + EARLY_PRIOR_GAMES)             # how far to trust his numbers for the games still to come
    now = ((games + left * rest) / (games + left)).to_numpy()[:, None] if stats_too else 1.0
    projected = Z[here] * now + target.fillna(0.0) * (1 - now)
    fixed = [c for c in _NOT_PROJECTED if c in stats]
    projected[fixed] = Z.loc[cur.index, fixed]

    if "GP_SHARE" in stats:
        past = pool.loc[~here].groupby("SEASON")["GP_SHARE"]
        usual, usual_spread = past.mean().mean(), past.std().mean()
        # the rest of the schedule at the usual rate for everyone: last season's injuries are not held against him
        out = cur["OUT"].clip(upper=left) if "OUT" in cur.columns else 0.0            # KNOWN_ABSENCES
        share = ((games + (left - out) * usual) / (cur["TEAM_GAMES"] + left)).clip(upper=1.0)
        projected["GP_SHARE"] = ((share - usual) / usual_spread).clip(-5, 5)

    Z = Z.copy()
    Z.loc[cur.index] = projected[stats]
    return Z


def _availability(pool, in_progress):
    """Beta parameters for the share of games a rotation player plays, from finished seasons."""
    done = pool.loc[(pool["SEASON"] < in_progress), "GP_SHARE"].clip(0.005, 0.995)
    m, v = done.mean(), done.var()
    k = m * (1 - m) / v - 1
    return m * k, (1 - m) * k


def _chance_to_play(need, can_play, a, b):
    """Chance of playing at least `need` of `can_play` games: beta-binomial, so missed games come in clumps."""
    from scipy.stats import betabinom
    return np.array([1.0 if g <= 0 else 0.0 if g > n else float(betabinom.sf(g - 1, n, a, b))
                     for g, n in zip(np.asarray(need, int), np.asarray(can_play, int))])


def _allstar_chance(pool, in_progress, at):
    """How much games missed by the time the All-Star vote is `at` games in mark him down, as a multiplier on his
    odds (1.0 = not at all): exp(-ALLSTAR_MISSED_PENALTY x games past ALLSTAR_MISSED_FREE), averaged over how
    many of the games left before the vote he plays."""
    from scipy.stats import betabinom
    out = pd.Series(1.0, index=pool.index)
    now = pool["SEASON"] == in_progress
    if in_progress is None or not now.any():
        return out
    a, b = _availability(pool, in_progress)
    cur = pool[now]
    window = (at - cur["TEAM_GAMES"]).clip(lower=0)
    out_then = cur.get("OUT", 0)
    out_then = np.minimum(out_then, window) if np.ndim(out_then) else 0
    missed = (cur["TEAM_GAMES"] - cur["GP"] + out_then).to_numpy(float)
    can_play = np.asarray((window - out_then).clip(lower=0), int)
    mult = []
    for m, n in zip(missed, can_play):
        played = np.arange(n + 1)
        prob = betabinom.pmf(played, n, a, b) if n > 0 else np.ones(1)
        total = m + (n - played)                                   # missed by the vote
        mult.append(float(prob @ np.exp(-ALLSTAR_MISSED_PENALTY * np.maximum(0, total - ALLSTAR_MISSED_FREE))))
    out.loc[cur.index] = mult
    return out


# Which games count toward 65: the 2023 CBA counts a game when he plays 20 minutes or more, and up to two games of
# 15 to 20 minutes. Raw games played overcounted short nights (Stephen Curry's 6 minutes on Nov 11, 2026, when he
# was hurt). Per-game minutes come from the league's player game logs (exact, fractional minutes).
RULE_MINUTES, RULE_NEAR_MINUTES, RULE_NEAR_MAX = 20, 15, 2
RULE_SHARE_PRIOR = 3          # pseudo-games at 100% when guessing what share of his future games will count
RULE_REGULAR_MIN = 24         # a player averaging this many minutes is taken to clear 20 in every future game he plays:
                              # his short nights are injury exits or blowouts, and missed time is already in the
                              # availability model. Counting them again cut Curry's All-NBA odds from 48% to 19% for
                              # one 6-minute night (Dec 11, 2026). Below it the share comes from his own games.


def _game_minutes(season):
    """{PLAYER_ID: minutes in each game, in date order} for a season from GAMES_RULE_FROM on; {} if it can't be fetched.
    The season in progress is fetched once a day."""
    from nba_viz_utils import cached_fetch
    from nba_api.stats.endpoints import playergamelogs
    key = f"player_game_minutes_{season}" + (f"_{pd.Timestamp.today():%Y%m%d}" if season == max(SEASONS) else "")
    try:
        g = cached_fetch(key, lambda: playergamelogs.PlayerGameLogs(season_nullable=season, season_type_nullable="Regular Season",
                                                                    timeout=90).get_data_frames()[0])
    except Exception as e:
        print(f"⚠️ game minutes for {season} not read; counting every game ({type(e).__name__}: {e})")
        return {}
    g = g.sort_values(["GAME_DATE", "GAME_ID"])
    return {int(k): v.to_numpy(float) for k, v in g.groupby("PLAYER_ID")["MIN"]}


_MINUTES = {}


def _rule_games(pool):
    """(games that count toward 65 so far, the share of his games that count) per row. The games are his first GP in
    date order, so a master from an earlier day lines up with the logs fetched today. Without PLAYER_ID, or before
    the rule, every game counts."""
    gp = pool["GP"].astype(float)
    counted, share = gp.copy(), pd.Series(1.0, index=pool.index)
    if "PLAYER_ID" not in pool:
        return counted, share
    for season, idx in pool.groupby("SEASON").groups.items():
        if season < GAMES_RULE_FROM:
            continue
        if season not in _MINUTES:
            _MINUTES[season] = _game_minutes(season)
        logs = _MINUTES[season]
        if not logs:
            continue
        for i in idx:
            m = logs.get(int(pool.at[i, "PLAYER_ID"]))
            if m is None:
                continue
            m = m[:int(gp[i])]
            c = (m >= RULE_MINUTES).sum() + min(RULE_NEAR_MAX, ((m >= RULE_NEAR_MINUTES) & (m < RULE_MINUTES)).sum())
            counted[i] = c
            if len(m) and m.mean() < RULE_REGULAR_MIN:
                share[i] = (c + RULE_SHARE_PRIOR) / (len(m) + RULE_SHARE_PRIOR)
    return counted, share


def _reach_chance(pool, in_progress):
    """Chance he finishes with 65 games (less one of slack), 1.0 before the rule.

    Finished seasons: 1 or 0. The season in progress: the games he still needs
    against a beta-binomial for how many of the rest he plays, fitted to the
    share of games rotation players played in finished seasons (missed games
    come in clumps, so it is wider than a plain coin-flip per game). Games in
    KNOWN_ABSENCES are taken off the games he can still play.
    """
    out = _can_reach(pool).astype(float)
    now = (pool["SEASON"] == in_progress) & (pool["SEASON"] >= GAMES_RULE_FROM)
    if in_progress is None or not now.any():
        return out
    a, b = _availability(pool, in_progress)
    cur = pool[now]
    can_play = ((SEASON_GAMES - cur["TEAM_GAMES"]).clip(lower=0) - cur.get("OUT", 0)).clip(lower=0)
    counted, share = _rule_games(cur)
    need = np.ceil((GAMES_RULE - GAMES_SLACK - counted).clip(lower=0) / share)     # games he must play, at his share that count
    out.loc[cur.index] = _chance_to_play(need, can_play, a, b)
    out.loc[cur.index[_injury_route(cur, counted).to_numpy()]] = 1.0        # qualified through the injury route
    return out


# All-NBA / All-Defensive chances come from simulating the vote, so the spots always get filled: each run adds noise
# to every voter score (TEAM_NOISE x a Gumbel draw), decides who reaches 65 games (REACH_65), ranks the eligible and
# fills five a team. CHANCE is the share of runs he makes any team, CHANCE_1ST etc. each team; they add up, and each
# team's add up to 5. The plain logistic x REACH_65 didn't refill: in December 2026 it summed to 9.9 All-NBA players,
# not 15, and understated the bubble (Bam Adebayo 18% against 42% simulated). Checked on past seasons, each scored by
# a model that never saw it: who is picked, held-out log-lik All-NBA -0.0651 (simulated) vs -0.0651 (logistic),
# All-Defensive -0.0699 vs -0.0707; which team, given picked, -0.77 vs -1.10 for a guess (likeliest team right 104 of
# 165) and -0.59 vs -0.69 (73 of 110). 1.25 suits both questions for both awards (who: best near 1.0; which team: 1.5
# All-NBA, 1.25 All-Defensive).
TEAM_NOISE = 1.25
TEAM_SIMS = 20_000


def _simulate_teams(pool, score, names, beta=TEAM_NOISE, sims=TEAM_SIMS, seed=0):
    """Chance of each team per player (columns 1st, 2nd(, 3rd)) from simulated votes; see TEAM_NOISE."""
    order = [names[k] for k in sorted(names, reverse=True)]
    n_teams = len(order)
    s = np.asarray(score, float)
    reach = pool["REACH_65"].to_numpy(float) if "REACH_65" in pool else np.ones(len(s))
    rng = np.random.default_rng(seed)
    counts = np.zeros((len(s), n_teams))
    runs = max(1, sims // 500)
    for _ in range(runs):
        z = s + beta * rng.gumbel(size=(500, len(s)))
        z[rng.random((500, len(s))) >= reach] = -np.inf               # didn't reach 65 games this run
        top = np.argsort(-z, axis=1)[:, :5 * n_teams]
        for k in range(n_teams):
            np.add.at(counts, (top[:, 5 * k:5 * k + 5].ravel(), k), 1)
    return pd.DataFrame(counts / (runs * 500), index=pool.index, columns=order)


def _project_teams(teams, eligible, names):
    """Projected teams from simulated chances: the 5n eligible players most likely to make any team, each placed on
    the team he is most likely to make (an assignment that maximizes the summed chance of the exact team). So the team
    a chart shows is the five likeliest for that team. Ranking every spot by any-team chance put Cooper Flagg (25%
    First Team) on the First Team over Giannis Antetokounmpo (73%); ranking by expected placement put Stephen Curry
    on the Third Team at 9% for it, over Bam Adebayo at 30%.
    Also returns expected placement points (First 3, Second 2, Third 1), used to order players within a team."""
    from scipy.optimize import linear_sum_assignment
    n = len(teams.columns)
    points = sum((n - k) * teams[c] for k, c in enumerate(teams.columns))
    pick = teams.sum(axis=1)[eligible].sort_values(ascending=False).index[:5 * n]
    out = pd.Series("", index=teams.index)
    if len(pick):
        rows, cols = linear_sum_assignment(-np.repeat(teams.loc[pick].to_numpy(float), 5, axis=1))
        for r_, c_ in zip(rows, cols):
            out[pick[r_]] = teams.columns[c_ // 5]
    return out, points


# The season-ending injury route: eligible with 62 counted games if he then suffers a season-ending injury, provided
# those games were at least 85% of his team's games before it. "Season-ending" here is an absence (KNOWN_ABSENCES,
# the injury report plus your overrides) that covers every game left. The team's games before the injury are taken
# as its games so far, which errs strict for a player hurt a while ago. Finished seasons (the models' training) don't
# use it: there's no record of past season-ending injuries, and players who got votes are kept anyway.
INJURY_RULE_GAMES, INJURY_RULE_SHARE = 62, 0.85


def _injury_route(pool, counted=None):
    """True where he's out for the season and already qualifies through the 62-game injury route."""
    if "OUT" not in pool:
        return pd.Series(False, index=pool.index)
    counted = _rule_games(pool)[0] if counted is None else counted
    left = (SEASON_GAMES - pool["TEAM_GAMES"]).clip(lower=0)
    return ((pool["SEASON"] >= GAMES_RULE_FROM) & (left > 0) & (pool["OUT"] >= left)
            & (counted >= INJURY_RULE_GAMES - GAMES_SLACK) & (counted >= INJURY_RULE_SHARE * pool["TEAM_GAMES"]))


def _can_reach(pool):
    """From 2023-24: could he still finish with 65 games (less one of slack), or has he qualified through the 62-game
    season-ending injury route? Earlier seasons had no minimum."""
    left = (SEASON_GAMES - pool["TEAM_GAMES"]).clip(lower=0) - pool.get("OUT", 0)
    counted = _rule_games(pool)[0]
    return (pool["SEASON"] < GAMES_RULE_FROM) | (counted + left >= GAMES_RULE - GAMES_SLACK) | _injury_route(pool, counted)


def _teams(chance, eligible, names=TEAM_NAMES):
    """The highest chances among eligible players, five to a team."""
    order = chance[eligible].sort_values(ascending=False).index[:5 * len(names)]
    out = pd.Series("", index=chance.index)
    for i, idx in enumerate(order):
        out[idx] = names[len(names) - i // 5]
    return out


def fit_allnba_model(df_master, rating_model, penalty=None, verbose=True):
    """Train the voting model. Returns an AllNBAModel; .check is the season-by-season test.

    rating_model: from fit_rating_model — its rating and wins are two of the
    inputs, so the voting model can learn how much voters follow impact.
    penalty=None picks the regularisation by leaving out one season at a time.
    """
    return _fit_votes(df_master, rating_model, "nba", penalty, verbose, "All-NBA",
                      {"BY_WINS": "WINS_PACE", "BY_BPM": "BBR_BPM", "BY_POINTS": "PTS"},
                      "the top 15 by wins added gets {BY_WINS}, by BPM {BY_BPM}, by points per game {BY_POINTS}")


def fit_alldefense_model(df_master, rating_model, penalty=None, verbose=True, reputation=True):
    """Train the All-Defensive voting model, the same way as fit_allnba_model but on that vote and defensive stats.

    Ten spots a season instead of fifteen, so there is less to learn from and
    it is the less accurate of the two; .check has the season-by-season test.
    PRIOR here is All-Defensive selections in the previous three seasons.
    reputation=False drops PRIOR: the vote as if judged on this season's defense alone.
    """
    return _fit_votes(df_master, rating_model, "defense" if reputation else "defense_norep", penalty, verbose,
                      "All-Defensive" if reputation else "All-Defensive (no reputation)",
                      {"BY_D_RATING": "D_RATING", "BY_DBPM": "BBR_DBPM", "BY_STOCKS": "STOCKS"},
                      "the top 10 by defensive impact rating gets {BY_D_RATING}, by defensive BPM {BY_DBPM}, "
                      "by steals plus blocks {BY_STOCKS}")


def fit_mip_model(df_master, rating_model, penalty=None, verbose=True):
    """Train the Most Improved Player model on who finished in the top five of that vote, 2016-17 on.

    Its inputs are changes from the previous season (scoring, minutes, role,
    efficiency, impact) plus the things that make voters look elsewhere: age,
    being in a second season, and having already made an All-NBA team, and his stature climb above his recent best
    (UP_STATURE, as deserving_mip measures it: a rebound from a down year counts little). Players
    without 20 games the season before are left out, which removes rookies.
    Five spots a season is very little to learn from — read .check.
    """
    return _fit_votes(df_master, rating_model, "mip", penalty, verbose, "Most Improved Player",
                      {"BY_SCORING_JUMP": "UP_PTS", "BY_RATING_JUMP": "UP_RATING", "BY_MINUTES_JUMP": "UP_MIN"},
                      "the five biggest scoring jumps get {BY_SCORING_JUMP}, impact-rating jumps {BY_RATING_JUMP}, "
                      "minutes jumps {BY_MINUTES_JUMP}")


def _fit_votes(df_master, rating_model, award, penalty, verbose, title, yardsticks, yardstick_text):
    stats, names = _AWARDS[award][1], _AWARDS[award][3]
    spots = 5 * len(names)
    pool, Z = _voter_table(df_master, rating_model, award)
    known = pool["DECIDED"].to_numpy()
    y = (pool["VOTES"] > 0).to_numpy()
    seasons = sorted(pool.loc[known, "SEASON"].unique())

    def held_out(C):
        chance = pd.Series(np.nan, index=pool.index)
        for s in seasons:
            test = known & (pool["SEASON"] == s).to_numpy()
            train = known & ~test
            fit = LogisticRegression(C=C, max_iter=5000).fit(Z[train], y[train])
            chance[test] = fit.predict_proba(Z[test])[:, 1]
        return chance

    if penalty is None:
        loss = {}
        for C in PENALTIES:
            p = held_out(C)[known].clip(1e-6, 1 - 1e-6)
            loss[C] = float(-(np.where(y[known], np.log(p), np.log(1 - p))).mean())
        penalty = min(loss, key=loss.get)

    chance = held_out(penalty)
    eligible = _can_reach(pool)
    rows, missed = [], []
    for s in seasons:
        here = (pool["SEASON"] == s).to_numpy()
        team = _teams(chance[here], eligible[here], names)
        real = pool.loc[here, "VOTES"].map(names).fillna("")
        hit = (team != "") & (real != "")
        by = lambda col: set(pool.loc[here].nlargest(spots, col).index)         # simple yardsticks
        actual = set(real[real != ""].index)
        rows.append({"SEASON": s, f"RIGHT_OF_{spots}": int(hit.sum()), "FIRST_TEAM_OF_5": int(((team == "1st") & (real == "1st")).sum()),
                     "SAME_TEAM": int(((team == real) & hit).sum()),
                     **{name: len(by(col) & actual) for name, col in yardsticks.items()}})
        wrong = (team != "") ^ (real != "")
        for idx in wrong[wrong].index:
            missed.append({"SEASON": s, "Player": pool.at[idx, "PLAYER_NAME"], "PROJECTED": team[idx], "ACTUAL": real[idx],
                           "CHANCE": chance[idx], "GP": int(pool.at[idx, "GP"])})
    check = pd.DataFrame(rows)

    fit = LogisticRegression(C=penalty, max_iter=5000).fit(Z[known], y[known])
    weights = pd.Series(fit.coef_[0], index=stats).sort_values(key=np.abs, ascending=False)
    if verbose:
        n, right = len(seasons) * spots, check[f"RIGHT_OF_{spots}"]
        print(f"\n{title} voting model: {int(y[known].sum())} selections over {len(seasons)} seasons, "
              f"{int(known.sum())} player-seasons, penalty C={penalty:g}")
        first = f", first team {check['FIRST_TEAM_OF_5'].sum()} of {len(seasons) * 5}" if "1st" in names.values() else ""
        print(f"Each season predicted without seeing it: {right.sum()} of {n} spots right "
              f"({right.mean():.1f} of {spots} a season){first}")
        print("  for comparison, " + yardstick_text.format(**{k: check[k].sum() for k in yardsticks}))
        print("What voters reward most: " + ", ".join(f"{LABELS[k]} ({v:+.2f})" for k, v in weights.head(6).items()))
    return AllNBAModel(weights, float(fit.intercept_[0]), penalty, seasons, check, pd.DataFrame(missed), award)


def _voter_scores(voters, df_master, rating_model, season, games_rule=True):
    """One season's rotation players, each stat's pull on the vote, and the chance of an All-NBA spot.

    With games_rule the chance is multiplied by REACH_65, the chance he gets to
    65 games; All-Star has no such rule and passes False.
    """
    pool, Z = _voter_table(df_master, rating_model, voters.award)
    here = (pool["SEASON"] == season).to_numpy()
    if not here.any():
        raise ValueError(f"no rotation players for {season}")
    pool, Z = pool[here], Z[here]
    pull = Z * voters.weights.reindex(Z.columns)
    chance = pd.Series(1 / (1 + np.exp(-(pull.sum(axis=1) + voters.intercept))), index=pool.index)
    if games_rule:
        chance = chance * pool["REACH_65"]
    return pool, pull, chance


def _reasons(row, sign):
    picked = (row * sign).nlargest(2)
    return ", ".join(LABELS[k] for k, v in picked.items() if v > 0.15)


_BOX = ["PTS", "REB", "AST", "STL", "BLK", "FG3_PCT", "EFG_PCT"]          # shown next to the chances; not all are model inputs


def _box(pool):
    return {c: pd.to_numeric(pool[c], errors="coerce") if c in pool.columns else np.nan for c in _BOX}


def predict_allnba(voters, df_master, rating_model, season="2026-27", top=30, sort_by="TEAM"):
    """Each player's chance of an All-NBA spot for a season, best first, with the projected teams.

    CHANCE      probability of making any of the three teams, from simulated votes that always fill 15 spots (TEAM_NOISE)
    CHANCE_1ST, CHANCE_2ND, CHANCE_3RD   the same for each team; they add up to CHANCE, and each team's to 5
    CHANCE_IF_ELIGIBLE  the voter model's chance if he reaches 65 games: the voters' view of him alone.
                Near the top everyone is close to 1, so CHANCE's order there is mostly who is likelier to stay eligible
    PROJECTED   1st / 2nd / 3rd: the likeliest 15, each on the team he is likeliest to make (_project_teams)
    sort_by     "TEAM" (default): the projected First Team, then Second, then Third, each in the voters' order (the
                voter model's score, as CHANCE_IF_ELIGIBLE: who they back most if he plays enough), then everyone else by
                CHANCE. The 65-game odds decide which team he's on, not his place within it.
                "PLACEMENT": the same teams, each by expected placement (3 x First + 2 x Second + 1 x Third chance), which
                mixes in the games risk (Curry 2026-27, at 47% to reach 65 games, last on the Second Team).
                "CHANCE" or "CHANCE_IF_ELIGIBLE": one column for everyone
    ACTUAL      what happened, for seasons already voted on
    CAN_REACH_65  False once he has missed too many games to qualify (2023-24 on)
    REACH_65    chance he gets there; CHANCE is already multiplied by it
    WHY / WHY_NOT  the stats pushing his chance up and down the most
    RATING_RANK   where the impact model has him in the same pool, for contrast

    During a season the inputs are this season's per-game numbers and his
    team's record so far: "if the vote were today on today's pace". Only his
    games are projected to the end of the schedule (_project_season). It can't
    know about injuries still to come.
    """
    pool, pull, _ = _voter_scores(voters, df_master, rating_model, season)
    eligible = _can_reach(pool)
    reasons = _reasons
    teams = _simulate_teams(pool, pull.sum(axis=1) + voters.intercept, TEAM_NAMES)
    chance = teams.sum(axis=1)
    projected, points = _project_teams(teams, eligible, TEAM_NAMES)

    out = pd.DataFrame({
        "Player": pool["PLAYER_NAME"], "TEAM": pool["TEAM_ABBREVIATION"], "GP": pool["GP"].astype(int),
        "TEAM_GAMES": pool["TEAM_GAMES"].astype(int), **_box(pool), "W_PCT": pool["W_PCT"],
        "CHANCE": chance, "CHANCE_IF_ELIGIBLE": 1 / (1 + np.exp(-(pull.sum(axis=1) + voters.intercept))),
        "PROJECTED": projected, "_POINTS": points, "_VOTE": pull.sum(axis=1),
        **{f"CHANCE_{t.upper()}": p for t, p in teams.items()},
        "CAN_REACH_65": eligible, "REACH_65": pool["REACH_65"], "RATING_RANK": pool["RATING"].rank(ascending=False).astype(int),
        "WHY": [reasons(r, 1) for _, r in pull.iterrows()], "WHY_NOT": [reasons(r, -1) for _, r in pull.iterrows()],
    })
    if pool["DECIDED"].any():
        out.insert(out.columns.get_loc("CAN_REACH_65"), "ACTUAL", pool["VOTES"].map(TEAM_NAMES).fillna(""))
    if sort_by in ("TEAM", "PLACEMENT"):
        team = out["PROJECTED"].map({TEAM_NAMES[k]: 4 - k for k in (1, 2, 3)}).fillna(4)    # 1st -> 1
        within = out["_VOTE" if sort_by == "TEAM" else "_POINTS"].where(team < 4, out["CHANCE"])
        out = out.assign(_T=team, _W=within).sort_values(["_T", "_W"], ascending=[True, False]).drop(columns=["_T", "_W"])
        out = out.reset_index(drop=True)
    elif sort_by in ("CHANCE", "CHANCE_IF_ELIGIBLE"):
        out = out.sort_values([sort_by, "CHANCE"], ascending=False).reset_index(drop=True)
    else:
        raise ValueError('sort_by must be "TEAM", "PLACEMENT", "CHANCE" or "CHANCE_IF_ELIGIBLE"')
    out = out.drop(columns=["_POINTS", "_VOTE"])
    out.insert(0, "RANK", np.arange(1, len(out) + 1))
    out.attrs.update(season=season, n=len(out))
    return out.head(top) if top else out


def _vote_standings(df_master, rating_model, season, proj=None):
    """team_projection.vote_standings, with the saved projection fit when one is needed and none is given."""
    import contextlib, io
    from team_projection import CURRENT, load_or_fit_projection, vote_standings
    with contextlib.redirect_stdout(io.StringIO()):                                       # no line per cached file
        if season == CURRENT and proj is None:
            proj = load_or_fit_projection(df_master, rating_model, max_age_days=400)      # any saved fit will do
        return vote_standings(season, proj, df_master, dict(KNOWN_ABSENCES))


def predict_allstars(voters, df_master, rating_model, season="2026-27", spots=12, next_up=12, proj=None, tax=True):
    """All-Stars by conference: the `spots` players voters would rate highest, then the next few in line.

    SPOT     "starter" for a conference's top five, "reserve" for the rest of the 12, "next" for the next 12 in line (24 per conference)
    SCORE    the voting model's score (higher is better); it keeps separating players after CHANCE has hit zero
    AVAILABLE  how much games missed by the vote mark him down: a multiplier on his odds, 1.0 = not at all
    PICK_CHANCE  his chance of being picked with that markdown (at the reserve vote); CHANCE leaves it out
    CHANCE   his chance of being picked, from the All-Star voting model
    VOTE_SEED    his team's average conference rank at the vote (about 47 games in): simulated until then, real after
    TAX          what his score loses for a better-rated teammate on a team below third (0 for most)
    RATING_RANK  where the impact model has him in his conference, for contrast

    The tax uses the expected standings on the day coaches vote, not today's:
    averaged over simulated seasons, so it moves smoothly. proj: from
    load_or_fit_projection (the saved fit if not given). tax=False leaves it
    out; the award history does before INJURIES_FROM, because those days were saved without it.

    Uses the All-Star voting model (fit_allstar_model), trained on real
    All-Star selections; pass any voters, it fits that model once if needed.
    All-Star starters are half fan vote, and popularity is only seen through
    past selections. Positions are ignored, and there is no
    65-game rule: the vote happens in January. Coaches and media do pass over
    players who have missed a lot, though: past ALLSTAR_MISSED_FREE games missed
    by the vote (game 40 for starters, 50 for the rest), each game cuts his odds
    by about a third (AVAILABLE). KNOWN_ABSENCES count as missed.
    """
    if voters is None or voters.award != "star":
        key = (id(df_master), id(rating_model))
        if key not in _allstar_cache:
            _allstar_cache.clear()
            _allstar_cache[key] = fit_allstar_model(df_master, rating_model, verbose=False)
        voters = _allstar_cache[key]
    pool, pull, chance = _voter_scores(voters, df_master, rating_model, season, games_rule=False)
    score = pull.sum(axis=1) + voters.intercept
    seed, cost = pd.Series(np.nan, index=pool.index), pd.Series(0.0, index=pool.index)
    if tax and voters.tax is not None:
        ranks, teams = _vote_standings(df_master, rating_model, season, proj)
        seed = pool["TEAM_ABBREVIATION"].map(dict(zip(teams, ranks.mean(axis=0))))
        step = pool["TEAM_ABBREVIATION"].map(dict(zip(teams, _tax_steps(ranks).mean(axis=0)))).fillna(0)
        base, weight, per_step = voters.tax
        cost = per_step * step * _not_first(pool, score)
        score = base + weight * score + cost
        chance = 1 / (1 + np.exp(-score))
    with np.errstate(divide="ignore"):                       # odds times the games-missed markdown (AVAILABLE)
        as_starter = score + np.log(pool["ALLSTAR_OK_STARTER"])
        as_reserve = score + np.log(pool["ALLSTAR_OK_RESERVE"])
    out = pd.DataFrame({
        "CONF": _conf_now(pool["PLAYER_NAME"], pool["TEAM_ABBREVIATION"]),
        "Player": pool["PLAYER_NAME"], "TEAM": pool["TEAM_ABBREVIATION"], "GP": pool["GP"].astype(int),
        **_box(pool), "W_PCT": pool["W_PCT"], "SCORE": score, "CHANCE": chance, "VOTE_SEED": seed.round(1), "TAX": cost.round(2) + 0.0,
        "RATING": pool["RATING"], "WHY": [_reasons(r, 1) for _, r in pull.iterrows()],
        "PICK_CHANCE": 1 / (1 + np.exp(-as_reserve)),           # with the games-missed markdown at the reserve vote
        "_STARTER": as_starter, "_RESERVE": as_reserve,
        "OK_STARTER": pool["ALLSTAR_OK_STARTER"], "OK_RESERVE": pool["ALLSTAR_OK_RESERVE"],
    })
    out["RATING_RANK"] = out.groupby("CONF")["RATING"].rank(ascending=False).astype(int)
    parts = []
    for conf, g in out.groupby("CONF"):
        starters = g.nlargest(5, "_STARTER")
        rest = g.drop(starters.index).sort_values("_RESERVE", ascending=False)
        g = pd.concat([starters, rest.head(spots + next_up - 5)])
        g["RANK"] = np.arange(1, len(g) + 1)
        g["AVAILABLE"] = np.where(g["RANK"] <= 5, g["OK_STARTER"], g["OK_RESERVE"])
        parts.append(g)
    out = pd.concat(parts)
    out["SPOT"] = np.select([out["RANK"] <= 5, out["RANK"] <= spots], ["starter", "reserve"], default="next")
    cols = ["CONF", "SPOT", "RANK", "Player", "TEAM", "GP", *_BOX, "W_PCT", "SCORE", "CHANCE", "PICK_CHANCE", "AVAILABLE", "VOTE_SEED", "TAX", "RATING_RANK", "WHY"]
    out = out[cols].reset_index(drop=True)
    out.attrs.update(season=season)
    return out


_defense_cache = {}


def _wins_added(df_master, rating_model, bpm_model, season, min_min=None):
    """Rotation players' wins so far by the two ratings: LEBRON_W, BPM_W and VALUE, their average.
    min_min: minutes a game to be included (default POOL_MIN, the All-NBA floor; rookies and bench players need less)."""
    from player_ranking import fit_rating_model
    if bpm_model is None:
        bpm_model = fit_rating_model(df_master, target="bpm", verbose=False)
    wins = {}
    for name, m in (("LEBRON", rating_model), ("BPM", bpm_model)):
        wins[name] = rank_players(m, df_master, season, min_min=0, min_gp=0).drop_duplicates("PLAYER_ID").set_index("PLAYER_ID")
    d = _regular_season(df_master)
    d = d[d["SEASON"] == season].sort_values("GP").drop_duplicates("PLAYER_ID", keep="last").set_index("PLAYER_ID")
    d = d[d["MIN"] >= (POOL_MIN if min_min is None else min_min)].copy()
    for name, w in wins.items():
        d[f"{name}_W"] = w["WINS"].reindex(d.index)
        d[f"{name}_R"] = w["RATING"].reindex(d.index)                   # per 100 possessions, for per-possession rankings
    d = d.dropna(subset=["LEBRON_W", "BPM_W"])
    d["VALUE"] = (d["LEBRON_W"] + d["BPM_W"]) / 2
    d["PER_POSS"] = (d["LEBRON_R"] + d["BPM_R"]) / 2
    return d


def deserving_allstars(df_master, rating_model, bpm_model=None, season="2026-27", spots=12, next_up=12, voters=None):
    """Who has earned an All-Star spot: the 12 in each conference who have added the most wins so far, then the next
    `next_up` in line (24 per conference shown, as predict_allstars does).

    Nothing here is learned from voters: no reputation, usage, team record or scoring for its own sake. A player's wins
    are his rating over a replacement player x the minutes he has played, so missed games cost him (no absences to come).

    VALUE        wins added so far, the average of two ratings: ours built on LEBRON and the same one built on BPM
    LEBRON_RANK, BPM_RANK, WS_RANK   conference rank by each of those two and by Basketball-Reference's win shares
    AGREE        how many of the three have him in the conference's top 12: 3 is solid, 1 is arguable
    FROM_12      VALUE minus the last spot's: near 0 is a coin flip
    VOTE         where predict_allstars (who will be picked) has him: "starter", "reserve", or blank

    "Deserves" is a choice, not something past seasons can test: this one is total value so far. bpm_model:
    fit_rating_model(df_master, target="bpm"), fitted here if not given. The ratings share many inputs, so agreement
    between them is weaker evidence than it looks. Early in a season all of it is noisy.
    """
    d = _wins_added(df_master, rating_model, bpm_model, season)
    d["CONF"] = _conf_now(d["PLAYER_NAME"], d["TEAM_ABBREVIATION"])
    by = {"LEBRON_RANK": "LEBRON_W", "BPM_RANK": "BPM_W", "WS_RANK": "BBR_WS"}
    for rank, col in by.items():
        d[rank] = d.groupby("CONF")[col].rank(ascending=False, method="min")
    d["AGREE"] = (d[list(by)] <= spots).sum(axis=1)
    d["RANK"] = d.groupby("CONF")["VALUE"].rank(ascending=False, method="first").astype(int)
    last = d[d["RANK"] == spots].set_index("CONF")["VALUE"]
    d["FROM_12"] = d["VALUE"] - d["CONF"].map(last)
    if voters is not None:
        picks = predict_allstars(voters, df_master, rating_model, season, spots=spots, next_up=0)
        d["VOTE"] = d["PLAYER_NAME"].map(picks.set_index("Player")["SPOT"]).fillna("")
    out = pd.DataFrame({"CONF": d["CONF"], "RANK": d["RANK"], "Player": d["PLAYER_NAME"], "TEAM": d["TEAM_ABBREVIATION"],
                        "GP": d["GP"].astype(int), "MIN": d["MIN"], **_box(d), "TS_PCT": d["TS_PCT"], "VALUE": d["VALUE"].round(2),
                        "FROM_12": d["FROM_12"].round(2), **{c: d[c] for c in by}, "AGREE": d["AGREE"]})
    if voters is not None:
        out["VOTE"] = d["VOTE"]
    out = out[out["RANK"] <= spots + next_up].sort_values(["CONF", "RANK"]).reset_index(drop=True)
    for c in by:
        out[c] = out[c].astype("Int64")
    out.attrs.update(season=season)
    return out


def deserving_allnba(df_master, rating_model, bpm_model=None, season="2026-27", spots=15, next_up=10, voters=None):
    """Who has earned an All-NBA spot: the 15 who have added the most wins so far and can still reach 65 games.

    Built like deserving_allstars (same VALUE, AGREE and caveats), league-wide. DESERVES is the team, five at a time.
    REACH_65 is the chance he gets there (shown, not used in the ranking); players who no longer can are left out, from 2023-24 on.
    VOTE is the team predict_allnba (who will be picked) projects, if voters is given.
    """
    d = _wins_added(df_master, rating_model, bpm_model, season)
    games = SEASON_GAMES if season != _regular_season(df_master)["SEASON"].max() else d.groupby("TEAM_ABBREVIATION")["GP"].transform("max")
    d["TEAM_GAMES"] = games
    d["SEASON"], d["OUT"] = season, 0.0
    if not isinstance(games, int):
        d["OUT"] = d["PLAYER_NAME"].map(KNOWN_ABSENCES).fillna(0).astype(float)
    d = d[_can_reach(d)].copy()
    by = {"LEBRON_RANK": "LEBRON_W", "BPM_RANK": "BPM_W", "WS_RANK": "BBR_WS"}
    for rank, col in by.items():
        d[rank] = d[col].rank(ascending=False, method="min").astype("Int64")
    d["AGREE"] = (d[list(by)] <= spots).fillna(False).sum(axis=1)
    d["RANK"] = d["VALUE"].rank(ascending=False, method="first").astype(int)
    d["FROM_15"] = d["VALUE"] - d.loc[d["RANK"] == spots, "VALUE"].iloc[0]
    names = np.array([TEAM_NAMES[k] for k in (3, 2, 1)] + [""])
    out = pd.DataFrame({"RANK": d["RANK"], "DESERVES": names[np.minimum((d["RANK"] - 1) // 5, 3)], "Player": d["PLAYER_NAME"],
                        "TEAM": d["TEAM_ABBREVIATION"], "GP": d["GP"].astype(int), "MIN": d["MIN"], **_box(d), "TS_PCT": d["TS_PCT"],
                        "VALUE": d["VALUE"].round(2), "FROM_15": d["FROM_15"].round(2), **{c: d[c] for c in by}, "AGREE": d["AGREE"]})
    if voters is not None:
        p = predict_allnba(voters, df_master, rating_model, season, top=None).set_index("Player")
        out["REACH_65"] = out["Player"].map(p["REACH_65"])
        out["VOTE"] = out["Player"].map(p["PROJECTED"]).fillna("")
    out = out[out["RANK"] <= spots + next_up].sort_values("RANK").reset_index(drop=True)
    out.attrs.update(season=season)
    return out


MVP_MIN_SHARE = 0.4                            # by="per_possession": share of his team's minutes he must have played (1,574 of 82 x 48,
                                               # about 65 games at 24; 0.5 left out 2025-26 Wembanyama at 1,869)


MARKET_NOTE_TOP = 5            # _market: name the market's top this-many that the table doesn't show


def _market(full, shown, award, use):
    """Add the betting market's view (award_markets: Polymarket) to a deserving_* table for the season in progress.

    MARKET       the market's chance he wins (a prediction of the vote, where RANK is our view of who deserves it)
    MARKET_RANK  his place in the market (blank: not listed)
    A wide gap between RANK and MARKET_RANK is a disagreement. The market's top MARKET_NOTE_TOP who aren't in the
    table are printed with our rank, if we rank them at all. full: every ranked player; shown: the rows returned.
    Thin markets (DPOY, sixth man, MIP) are flagged: read their small numbers loosely."""
    if not use:
        return shown
    try:
        from award_markets import award_market
        m = award_market(award)
    except Exception as e:
        print(f"⚠️ {award} market not available ({type(e).__name__}: {e})")
        return shown
    m = m.assign(name_key=m["Player"].map(norm_name)).drop_duplicates("name_key").set_index("name_key")
    k = shown["Player"].map(norm_name)
    shown = shown.assign(MARKET=k.map(m["MARKET"]).fillna(0.0).round(3), MARKET_RANK=k.map(m["MARKET_RANK"]).astype("Int64"))
    ours = full.assign(name_key=full["Player"].map(norm_name)).drop_duplicates("name_key").set_index("name_key")["RANK"]
    missing = [f"{m.at[n, 'Player']} ({m.at[n, 'MARKET']:.0%}, our #{int(ours[n])})" if n in ours.index
               else f"{m.at[n, 'Player']} ({m.at[n, 'MARKET']:.0%}, not in our pool)"
               for n in m.index[:MARKET_NOTE_TOP] if n not in set(k)]
    thin = " (thin market)" if m.attrs.get("THIN") else ""
    if missing:
        print(f"Market's top {MARKET_NOTE_TOP}{thin} missing here: " + "; ".join(missing))
    shown.attrs.update(market_missing=missing, market_thin=bool(thin))
    return shown


def deserving_mvp(df_master, rating_model, bpm_model=None, season="2026-27", top=10, voters=None, by="value", market=True):
    """Who has earned the MVP: the most wins added so far, among players who can still reach 65 games.

    Built like deserving_allnba (same VALUE and caveats): no team record, scoring, narrative or past votes
    for their own sake. A great player on a great team gets no extra credit for the team; his rating already
    counts what he does on the floor. Missed games cost him the wins he didn't add.

    VALUE        wins added so far, the average of the LEBRON- and BPM-based ratings
    FROM_1       VALUE minus the leader's: how far behind he is
    LEBRON_RANK, BPM_RANK, WS_RANK   league rank by each of the two ratings and Basketball-Reference's win shares
    AGREE        how many of the three have him first: 3 is clear, 0-1 for the leader means it's close
    RATING       per-possession rating (the LEBRON one), for how good he is when on the floor
    For a finished season, VOTE_FINISH and VOTE_SHARE are the real voting; for this one, with voters
    (fit_mvp_model), WIN_CHANCE is what predict_mvp gives him. "Deserves" is a choice, not something
    past seasons can test.

    by="value" (default): the most valuable season, wins added in total. by="per_possession": the best
    player when on the floor, PER_POSS (the two ratings averaged, per 100 possessions), among players who
    have played MVP_MIN_SHARE of their team's minutes (in total, not per game: missed games count) and can
    reach 65 games. It doesn't punish a star for sitting out blowouts, and does punish missed games
    only through the floor. AGREE then counts LEBRON, BPM and Basketball-Reference's own BPM.
    """
    if by not in ("value", "per_possession"):
        raise ValueError('by must be "value" or "per_possession"')
    d = _wins_added(df_master, rating_model, bpm_model, season)
    current = season == _regular_season(df_master)["SEASON"].max()
    d["TEAM_GAMES"] = d.groupby("TEAM_ABBREVIATION")["GP"].transform("max")      # games so far; the real count in short seasons
    d["SEASON"] = season
    d["OUT"] = d["PLAYER_NAME"].map(KNOWN_ABSENCES).fillna(0).astype(float) if current else 0.0
    d = d[_can_reach(d)].copy()
    if by == "value":
        key, ranks = "VALUE", {"LEBRON_RANK": "LEBRON_W", "BPM_RANK": "BPM_W", "WS_RANK": "BBR_WS"}
    else:
        d = d[d["MIN"] * d["GP"] >= MVP_MIN_SHARE * 48 * d["TEAM_GAMES"]].copy()
        key, ranks = "PER_POSS", {"LEBRON_RANK": "LEBRON_R", "BPM_RANK": "BPM_R", "BBR_BPM_RANK": "BBR_BPM"}
    for rank, col in ranks.items():
        d[rank] = d[col].rank(ascending=False, method="min").astype("Int64")
    d["AGREE"] = (d[list(ranks)] == 1).fillna(False).sum(axis=1)
    d["RANK"] = d[key].rank(ascending=False, method="first").astype(int)
    d["FROM_1"] = d[key] - d[key].max()
    by = ranks
    rating = rank_players(rating_model, df_master, season, min_min=0, min_gp=0).drop_duplicates("PLAYER_ID").set_index("PLAYER_ID")["RATING"]
    out = pd.DataFrame({"RANK": d["RANK"], "Player": d["PLAYER_NAME"], "TEAM": d["TEAM_ABBREVIATION"], "GP": d["GP"].astype(int),
                        "MIN": d["MIN"], **_box(d), "TS_PCT": d["TS_PCT"], "W_PCT": d["W_PCT"], "VALUE": d["VALUE"].round(2),
                        "PER_POSS": d["PER_POSS"].round(2), "FROM_1": d["FROM_1"].round(2), **{c: d[c] for c in by},
                        "AGREE": d["AGREE"], "RATING": d.index.map(rating).to_numpy().round(2)})
    if not current:
        votes = _mvp_votes()
        votes = votes[votes["yr"] == int(season[:4])].set_index("name_key")       # yr is the season's first year
        key = out["Player"].map(norm_name)
        out["VOTE_FINISH"] = key.map(votes["finish"]).astype("Int64")
        out["VOTE_SHARE"] = key.map(votes["share"]).fillna(0.0).round(3)
    elif voters is not None:
        p = predict_mvp(voters, df_master, rating_model, season, top=None, tracker=False).set_index("Player")
        out["WIN_CHANCE"] = out["Player"].map(p["WIN_CHANCE"]).fillna(0.0).round(3)
    full, out = out, out[out["RANK"] <= top].sort_values("RANK").reset_index(drop=True)
    out = _market(full, out, "mvp", current and market)
    out.attrs.update(season=season)
    return out


def mvp_history(df_master, rating_model, bpm_model=None, seasons=None, by="value"):
    """Every finished season: who won the MVP next to who deserved it by deserving_mvp.

    DESERVED      the most wins added (among players eligible that season)
    WINNER_RANK   where the winner ranks by that; 1 = he deserved it
    MARGIN        the deserving player's VALUE minus the winner's: how big a miss it was, in wins
                  (by="per_possession": PER_POSS, points per 100 possessions; see deserving_mvp)
    AGREE         how many of the three yardsticks (LEBRON, BPM, win shares) had the deserving player first
    RUNNER_UP     the second-most deserving and his gap to first, for how close it was
    """
    from player_ranking import fit_rating_model
    if bpm_model is None:
        bpm_model = fit_rating_model(df_master, target="bpm", verbose=False)
    every = sorted(_regular_season(df_master)["SEASON"].unique())
    seasons = seasons or every[:-1]
    rows = []
    for s in seasons:
        d = deserving_mvp(df_master, rating_model, bpm_model, s, top=1000, by=by)
        if "VOTE_FINISH" not in d:
            continue
        col = "VALUE" if by == "value" else "PER_POSS"
        votes = _mvp_votes()
        winner = votes[(votes["yr"] == int(s[:4])) & (votes["finish"] == 1)]
        if winner.empty:
            continue
        win = d[d["VOTE_FINISH"] == 1]
        best, second = d.iloc[0], d.iloc[1]
        rows.append({"SEASON": s, "WINNER": win["Player"].iloc[0] if len(win) else winner["name_key"].iloc[0] + " (below the floor)",
                     "DESERVED": best["Player"], "WINNER_RANK": int(win["RANK"].iloc[0]) if len(win) else None,
                     "MARGIN": round(float(best[col] - win[col].iloc[0]), 2) if len(win) else None, "AGREE": int(best["AGREE"]),
                     "RUNNER_UP": second["Player"], "RUNNER_UP_GAP": round(float(best[col] - second[col]), 2)})
    return pd.DataFrame(rows)


def picked_vs_deserving(award, voters, df_master, rating_model, bpm_model=None, season="2026-27"):
    """Who will be picked next to who deserves it, for "All-Star" or "All-NBA": everyone in either group.

    GROUP      "both", "picked only" (voters like him more than his value does) or "deserves only" (the snubs)
    PICK_RANK, DESERVE_RANK   his place in each list (by conference for All-Star; blank = outside the rotation pool or out of reach)
    GAP        DESERVE_RANK - PICK_RANK: positive means voters rate him higher than his value does
    AVAILABLE (All-Star) or REACH_65 (All-NBA)   near 0 means injury is why he isn't picked, not the voters' taste
    CHANCE, VALUE, AGREE      as in predict_allstars / predict_allnba and deserving_allstars / deserving_allnba

    Side by side, not blended: one answers what voters will do and the other what he has been worth, so an average would
    answer neither.
    """
    if award == "All-Star":
        p = predict_allstars(voters, df_master, rating_model, season, next_up=1000)
        d = deserving_allstars(df_master, rating_model, bpm_model, season, next_up=1000)
        spots = 12
    elif award == "All-NBA":
        p = predict_allnba(voters, df_master, rating_model, season, top=None)
        p = p[p["CAN_REACH_65"]].assign(RANK=lambda t: np.arange(1, len(t) + 1))
        d = deserving_allnba(df_master, rating_model, bpm_model, season, next_up=1000)
        spots = 15
    else:
        raise ValueError('award must be "All-Star" or "All-NBA"')
    key = ["Player", "TEAM"]
    ready = "AVAILABLE" if award == "All-Star" else "REACH_65"
    t = p[key + ["RANK", "CHANCE", ready]].rename(columns={"RANK": "PICK_RANK"}).merge(
        d[key + ["RANK", "VALUE", "AGREE"]].rename(columns={"RANK": "DESERVE_RANK"}), on=key, how="outer")
    picked, earned = t["PICK_RANK"] <= spots, t["DESERVE_RANK"] <= spots
    t["GROUP"] = np.select([picked & earned, picked, earned], ["both", "picked only", "deserves only"], default="")
    t = t[t["GROUP"] != ""].copy()
    t["GAP"] = t["DESERVE_RANK"] - t["PICK_RANK"]
    for c in ("PICK_RANK", "DESERVE_RANK", "GAP", "AGREE"):
        t[c] = t[c].astype("Int64")
    order = ["GROUP"]
    if award == "All-Star":
        t.insert(0, "CONF", _conf_now(t["Player"] if "Player" in t.columns else t["PLAYER_NAME"], t["TEAM"]))
        order = ["CONF", "GROUP"]
    t["GROUP"] = pd.Categorical(t["GROUP"], ["both", "picked only", "deserves only"], ordered=True)
    t = t.sort_values(order + ["PICK_RANK"]).reset_index(drop=True)
    cols = order + key + ["PICK_RANK", "DESERVE_RANK", "GAP", "CHANCE", ready, "VALUE", "AGREE"]
    out = t[cols].assign(GROUP=t["GROUP"].astype(str))
    out.attrs.update(season=season, award=award)
    return out


def pick_all_defense(rating_model, df_master, season="2026-27", top=20, voters=None, reputation=True):
    """All-Defensive teams: each player's chance of a spot, best first, with the two projected teams.

    CHANCE     probability of making either team, from simulated votes on the All-Defensive model (TEAM_NOISE)
    CHANCE_1ST, CHANCE_2ND   the same for each team; they add up to CHANCE, and each team's to 5
    PROJECTED  1st / 2nd for the ten most likely eligible players
    ACTUAL     what happened, for seasons already voted on
    WHY        what is pushing his chance up the most
    The rest are context: this model's D_RATING, defensive BPM, steals, blocks
    and deflections per game, how far below their usual percentage opponents
    shoot against him (OPP_FG_DIFF, negative is good) and what they shoot at
    the rim.

    voters: a model from fit_alldefense_model; fitted here (once per master)
    when not given. Same 65-game rule as All-NBA. Reputation counts for a lot
    in this vote, so a first-time candidate is rated lower than his numbers;
    reputation=False uses a model fitted without past selections (PRIOR).
    """
    if voters is None:
        key = (id(df_master), id(rating_model), reputation)
        if key not in _defense_cache:
            for old in [k for k in _defense_cache if k[:2] != key[:2]]:   # a new master or rating model: drop the old fits
                del _defense_cache[old]
            _defense_cache[key] = fit_alldefense_model(df_master, rating_model, verbose=False, reputation=reputation)
        voters = _defense_cache[key]
    pool, pull, _ = _voter_scores(voters, df_master, rating_model, season)
    eligible = _can_reach(pool)
    teams = _simulate_teams(pool, pull.sum(axis=1) + voters.intercept, DEFENSE_TEAM_NAMES)
    chance = teams.sum(axis=1)
    projected, _ = _project_teams(teams, eligible, DEFENSE_TEAM_NAMES)
    get = lambda c: pd.to_numeric(pool[c], errors="coerce") if c in pool.columns else np.nan
    out = pd.DataFrame({
        "Player": pool["PLAYER_NAME"], "TEAM": pool["TEAM_ABBREVIATION"], "GP": pool["GP"].astype(int), "MIN": pool["MIN"],
        "CHANCE": chance, "PROJECTED": projected,
        **{f"CHANCE_{t.upper()}": p for t, p in teams.items()},
        "CAN_REACH_65": eligible,
        "REACH_65": pool["REACH_65"],
        "D_RATING": pool["D_RATING"], "DBPM": get("BBR_DBPM"), "STL": get("STL"), "BLK": get("BLK"),
        "DEFLECTIONS": get("DEFLECTIONS"), "OPP_FG_DIFF": get("PCT_PLUSMINUS"), "RIM_FG_PCT": get("DEF_RIM_FG_PCT"),
        "WHY": [_reasons(r, 1) for _, r in pull.iterrows()],
    })
    if pool["DECIDED"].any():
        out.insert(6, "ACTUAL", pool["VOTES"].map(DEFENSE_TEAM_NAMES).fillna(""))
    out = out.sort_values("CHANCE", ascending=False).reset_index(drop=True)
    out.insert(0, "RANK", np.arange(1, len(out) + 1))
    out.attrs.update(season=season, n=len(out))
    return out.head(top) if top else out


def predict_mip(voters, df_master, rating_model, season="2026-27", top=10, strict=True, winner=None):
    """Most Improved Player candidates for a season, most likely first.

    strict=True leaves out the players voters almost never choose however big
    the jump: second-year players (none of the ten winners since 2016-17, though
    9 of the 50 top-five finishers) and anyone who has already made an All-NBA
    team (1 of 50). The model already marks both down; strict removes them.
    strict=False shows everyone, with the reason in WHY_NOT.

    WIN_PCT    chance of winning, in percent, adding up to 100 over the candidates
               shown (only with winner= from fit_mip_winner_model; sorted by it then)
    CHANCE     probability of finishing in the top five of the vote (TOP5_PCT: the same in percent;
               these add up to about 500 over everyone, since five players finish top five)
    PTS_WAS / MIN_WAS / RATING_WAS   last season's numbers next to this season's
    GP_WAS     games in that baseline season. Under ~40 it was likely cut short, and the jump can be a return to
               health (Franz Wagner 2026-27: 34 games in 2025-26, scoring flat against his 60 games in 2024-25). A
               40-game baseline was tried, 2016-17 to 2025-26: no top-five finisher's baseline changed, and held-out
               winner chances got worse (mean log -1.39 to -1.59), so the model keeps 20 and this column flags the case.
    PTS_BEST   his best scoring season before this one; a return to an old level rarely gets votes
    SOPHOMORE  True for second-year players, who rarely win
    FINISH     where he actually finished, for seasons already voted on
    WHY / WHY_NOT  what is pushing his chance up and down the most

    Only players with 20+ games last season are candidates, so no rookies, and
    the 65-game rule applies. Early in a season the changes are this season's
    first weeks against all of last season, so hot starts are overrated.
    """
    pool, pull, chance = _voter_scores(voters, df_master, rating_model, season)
    out = pd.DataFrame({
        "Player": pool["PLAYER_NAME"], "TEAM": pool["TEAM_ABBREVIATION"], "AGE": pool["BBR_AGE"], "GP": pool["GP"].astype(int),
        "CHANCE": chance, "PTS": pool["PTS"], "PTS_WAS": pool["PREV_PTS"], "PTS_BEST": pool["BEST_PTS"], "MIN": pool["MIN"], "MIN_WAS": pool["PREV_MIN"],
        "GP_WAS": pool["PREV_GP"].astype(int), "RATING": pool["RATING"], "RATING_WAS": pool["PREV_RATING"], "SOPHOMORE": pool["SOPHOMORE"] == 1,
        "ALL_NBA_BEFORE": pool["PRIOR_NBA"] > 0, "CAN_REACH_65": _can_reach(pool), "REACH_65": pool["REACH_65"],
        "WHY": [_reasons(r, 1) for _, r in pull.iterrows()], "WHY_NOT": [_reasons(r, -1) for _, r in pull.iterrows()],
    })
    if pool["DECIDED"].any() and "FINISH" in pool.columns:
        out.insert(5, "FINISH", pool["FINISH"])
    out = out[out["CAN_REACH_65"]]
    if strict:
        out = out[~out["SOPHOMORE"] & ~out["ALL_NBA_BEFORE"]]
    out.insert(out.columns.get_loc("CHANCE") + 1, "TOP5_PCT", (out["CHANCE"] * 100).round(1))
    order = "CHANCE"
    if winner is not None:                    # chance of winning, over the candidates shown; adds up to 100
        _, wz = _voter_table(df_master, rating_model, "mip")
        score = wz.loc[out.index] @ winner.weights.reindex(wz.columns).fillna(0)
        early = 1.0 if pool["DECIDED"].any() else _early("mip", pool["TEAM_GAMES"].median())
        out["_WIN"] = _win_chances(early * winner.temperature * score.to_numpy(), out["REACH_65"].to_numpy(float)) * 100
        out.insert(out.columns.get_loc("CHANCE"), "WIN_PCT", out["_WIN"].round(1))
        order = "_WIN"                        # unrounded: sorting on WIN_PCT leaves everyone at 0.0 in no order
    out = out.sort_values(order, ascending=False).drop(columns="_WIN", errors="ignore").reset_index(drop=True)
    out.insert(0, "RANK", np.arange(1, len(out) + 1))
    out.attrs.update(season=season, n=len(out), strict=strict)
    return out.head(top) if top else out


def fit_mip_winner_model(df_master, rating_model, penalty=None, verbose=True):
    """Most Improved winner model, built like MVP: a softmax over each season's candidates fitted to vote shares.

    Same inputs and pool as fit_mip_model (changes from last season, age, second
    year, past All-NBA). Pass it to predict_mip(..., winner=) for WIN_PCT, each
    candidate's chance of winning, adding up to 100.
    """
    from scipy.optimize import minimize_scalar
    _mip_selections()                                                     # makes sure the vote cache exists
    raw = pd.read_parquet(DATA_DIR / "mip_voting.parquet")
    share = pd.Series(pd.to_numeric(raw["Share"], errors="coerce").fillna(0).to_numpy(),
                      index=pd.MultiIndex.from_arrays([raw["Player"].map(norm_name), raw["SEASON"].str[:4].astype(int)]))
    share = share.groupby(level=[0, 1]).max()
    pool, Z = _voter_table(df_master, rating_model, "mip")
    pool = pool.assign(SHARE=[share.get(k, 0.0) for k in zip(pool["name_key"], pool["yr"])])
    X = Z.to_numpy()
    seasons = sorted(s for s in pool.loc[pool["DECIDED"], "SEASON"].unique() if pool.loc[pool["SEASON"] == s, "SHARE"].sum() > 0)
    rows = {s: np.flatnonzero((pool["SEASON"] == s).to_numpy()) for s in seasons}
    sh = pool["SHARE"].to_numpy()
    target = {s: sh[rows[s]] / sh[rows[s]].sum() for s in seasons}

    def held_out(lam):
        out = {}
        for s in seasons:
            train = [x for x in seasons if x != s]
            out[s] = X[rows[s]] @ _fit_shares(X, [rows[x] for x in train], [target[x] for x in train], lam)
        return out

    if penalty is None:
        penalty = min(MVP_PENALTIES, key=lambda l: -np.mean([target[s] @ np.log(_softmax(sc) + 1e-12) for s, sc in held_out(l).items()]))
    scores = held_out(penalty)
    win = {s: int(np.argmax(sh[rows[s]])) for s in seasons}
    temperature = float(minimize_scalar(lambda t: -sum(np.log(_softmax(t * scores[s])[win[s]] + 1e-12) for s in seasons),
                                        bounds=(0.5, 4.0), method="bounded").x)
    rank = {s: int(np.flatnonzero(np.argsort(-scores[s]) == win[s])[0]) + 1 for s in seasons}
    jump = pd.to_numeric(pool["UP_PTS"], errors="coerce").to_numpy() if "UP_PTS" in pool.columns else None
    by_jump = {s: int(np.flatnonzero(np.argsort(-np.nan_to_num(jump[rows[s]], nan=-99)) == win[s])[0]) + 1 for s in seasons} if jump is not None else {}
    check = pd.DataFrame({"SEASON": seasons, "WINNER_RANK": [rank[s] for s in seasons],
                          "WINNER_CHANCE": [float(_softmax(temperature * scores[s])[win[s]]) for s in seasons],
                          **({"BIGGEST_SCORING_JUMP_RANK": [by_jump[s] for s in seasons]} if by_jump else {})})
    w = _fit_shares(X, list(rows.values()), list(target.values()), penalty)
    weights = pd.Series(w, index=Z.columns).sort_values(key=np.abs, ascending=False)
    if verbose:
        n = len(seasons)
        print(f"\nMost Improved winner model: {n} seasons of vote shares, penalty {penalty:g}, temperature {temperature:.2f}")
        print(f"Each season predicted without seeing it: winner first {sum(r == 1 for r in rank.values())} of {n}, "
              f"top three {sum(r <= 3 for r in rank.values())} of {n}"
              + (f"; the biggest scoring jump was the winner {sum(r == 1 for r in by_jump.values())} of {n}" if by_jump else ""))
        print("What voters reward: " + ", ".join(f"{LABELS.get(k, k)} ({v:+.2f})" for k, v in weights.head(6).items()))
    return AllNBAModel(weights, 0.0, penalty, seasons, check, None, "mip", temperature=temperature)


# ---------------------------------------------------------------- MVP
# One winner a season is too few to learn from (11 since 2015-16), so the MVP model learns from every player's
# share of the vote: a softmax over each season's pool, fitted to the shares. Its scores, sharpened by one
# temperature fitted on held-out seasons, give each player's chance of winning; the chances add up to 1.

def _softmax(s):
    e = np.exp(s - s.max())
    return e / e.sum()


def _win_chances(s, reach, sims=20_000, seed=0):
    """Chance each player wins when he must first qualify (reach = his chance of getting to 65 games).

    Draws who qualifies `sims` times (independently), takes the softmax among
    those who did, and averages. So nobody's chance can exceed his reach, and
    when a favorite misses out his chance goes to the others. (Scaling the
    softmax by reach instead, as this did before, let a big lead cancel the risk.)
    """
    reach = np.nan_to_num(np.asarray(reach, float))
    e = np.exp(s - s.max())
    if np.isin(reach, (0.0, 1.0)).all():                 # a finished season, or before the rule: nothing to draw
        w = e * reach
        return w / w.sum()
    w = (np.random.default_rng(seed).random((sims, len(e))) < reach) * e
    total = w.sum(axis=1, keepdims=True)
    return np.divide(w, total, out=np.zeros_like(w), where=total > 0)[total[:, 0] > 0].mean(axis=0)


# How much early numbers overstate a lead. Past seasons frozen at 16, 30, 45 and 60 games (stand-in models without BPM
# or the impact rating, 10-11 seasons, each season held out): Sixth Man leaders at 16 games were claimed at 80% and won
# 2 of 10, Most Improved 57% and 2 of 10, and flattening helped both. It did not help MVP or Rookie of the Year
# reliably, so they are left alone. The exponents: temperature x (games / 82) ** k.
# Checked again Dec 16 with the real models, 2016-17 to 2025-26 rebuilt at about 16, 25, 36 and 48 games (stats to that
# date from NBA.com; impact rating and BPM estimated from the box score, r 0.95). Mean log loss on the winner at ~25 games:
# Sixth Man 1.67 (3.06 without the fitted temperature, which a misplaced argument had dropped from Nov 24 to Dec 16),
# Most Improved 2.17 (2.46), Rookie 1.27 (1.39). These exponents were near the best for all three.
EARLY_FLATTEN = {"smoy": 1.0, "mip": 0.4,
                 # All-Rookie: past rookie pools rebuilt from their first months (monthly splits, 2016-17 on) wanted the
                 # score times 0.40 of its full-season value at ~22 games, 0.47 at ~36, 0.61 at ~51: about (games/82)^0.75
                 "rookie": 0.75,
                 # Rookie of the Year, the same check on vote shares: 0.69 of full strength at ~6 games, 0.91 at ~22, 0.90
                 # at ~36 and ~51, about (games/82)^0.1. The winner usually stands out early; the All-Rookie bubble doesn't
                 "roy": 0.1}
# MVP and Defensive Player: full temperature is too sure early (leaders at ~25 games: claimed 68% and 62%, won 4 of 10
# each), no sharpening at all is about right (34% and 33%). So a total of 1.0 until about 27 games, then up to the full
# value by game 82. MVP wanted somewhat more from midseason on, which this gives it.
LATE_SHARPEN = {"mvp": 0.88, "dpoy": 0.35}


def _early(award, games):
    """Temperature multiplier for a season in progress, after `games` games (1.0 at the end of a season)."""
    return (min(max(float(games), 1.0), SEASON_GAMES) / SEASON_GAMES) ** EARLY_FLATTEN.get(award, 0.0)


def _sharpness(voters, pool):
    """MVP's and Defensive Player's total temperature (LATE_SHARPEN): the fitted one for a finished season."""
    if pool["DECIDED"].any():
        return voters.temperature
    share = min(max(float(pool["TEAM_GAMES"].median()), 1.0), SEASON_GAMES) / SEASON_GAMES
    return max(voters.temperature * share ** LATE_SHARPEN[voters.award], min(voters.temperature, 1.0))


def _fit_shares(X, groups, targets, lam):
    """Weights that make each season's softmax of X @ w match its vote shares, with an L2 penalty."""
    from scipy.optimize import minimize

    def loss(w):
        s, total, grad = X @ w, lam * w @ w, 2 * lam * w
        for ix, q in zip(groups, targets):
            p = _softmax(s[ix])
            total -= q @ np.log(p + 1e-12) / len(groups)
            grad -= X[ix].T @ (q - p) / len(groups)
        return total, grad
    return minimize(loss, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B").x


def _mvp_frame(df_master, rating_model):
    pool, Z = _voter_table(df_master, rating_model, "mvp")
    votes = _mvp_votes().set_index(["name_key", "yr"])
    pool["SHARE"] = [votes["share"].get(k, 0.0) for k in zip(pool["name_key"], pool["yr"])]
    pool["FINISH"] = [votes["finish"].get(k, np.nan) for k in zip(pool["name_key"], pool["yr"])]
    pool["ELIGIBLE"] = _can_reach(pool)
    team_record = pool.sort_values("GP").groupby(["SEASON", "TEAM_ABBREVIATION"])["W_PCT"].last()
    pool["TEAM_RANK"] = [team_record[s].rank(ascending=False, method="min")[t]
                         for s, t in zip(pool["SEASON"], pool["TEAM_ABBREVIATION"])]
    return pool, Z


def fit_mvp_model(df_master, rating_model, penalty=None, verbose=True):
    """MVP voting model, trained on every vote-getter's share since 2015-16, tested one season at a time.

    Accuracy is the winner picked, the winner's rank, and how many of the real
    top three are in the predicted top three, every season predicted without
    seeing it. Yardsticks: the best impact rating on a top-three team, the best
    impact rating anywhere, and the top scorer.
    """
    pool, Z = _mvp_frame(df_master, rating_model)
    stats = list(Z.columns)
    known = pool["DECIDED"].to_numpy() & pool["ELIGIBLE"].to_numpy()
    seasons = sorted(pool.loc[pool["DECIDED"], "SEASON"].unique())
    rows_of = {s: np.flatnonzero(known & (pool["SEASON"] == s).to_numpy()) for s in seasons}
    X, share = Z.to_numpy(float), pool["SHARE"].to_numpy(float)
    target = {s: share[ix] / share[ix].sum() for s, ix in rows_of.items()}

    def held_out(lam):
        scores = {}
        for s in seasons:
            train = [x for x in seasons if x != s]
            w = _fit_shares(X, [rows_of[x] for x in train], [target[x] for x in train], lam)
            scores[s] = X[rows_of[s]] @ w
        return scores

    if penalty is None:
        loss = {lam: -np.mean([target[s] @ np.log(_softmax(sc) + 1e-12) for s, sc in held_out(lam).items()])
                for lam in MVP_PENALTIES}
        penalty = min(loss, key=loss.get)
    scores = held_out(penalty)

    def winner_loglik(t):
        return -sum(np.log(_softmax(t * scores[s])[np.argmax(share[rows_of[s]])] + 1e-12) for s in seasons)
    from scipy.optimize import minimize_scalar
    temperature = float(minimize_scalar(winner_loglik, bounds=(0.5, 4.0), method="bounded").x)

    rows = []
    for s in seasons:
        ix = rows_of[s]
        here, sc = pool.iloc[ix], scores[s]
        order = np.argsort(-sc)
        real = np.argsort(-share[ix])
        win = real[0]
        yard = lambda m: here["PLAYER_NAME"].iloc[np.argmax(np.where(m, here["RATING"].to_numpy(float), -np.inf))]
        rows.append({"SEASON": s, "WINNER": here["PLAYER_NAME"].iloc[win], "PICKED": here["PLAYER_NAME"].iloc[order[0]],
                     "WINNER_RANK": int(np.flatnonzero(order == win)[0]) + 1,
                     "WIN_CHANCE": float(_softmax(temperature * sc)[win]),
                     "TOP3_OF_3": len(set(order[:3]) & set(real[:3])),
                     "TOP_TEAM_RATING": yard(here["TEAM_RANK"].to_numpy() <= 3),
                     "BEST_RATING": yard(np.ones(len(ix), bool)),
                     "TOP_SCORER": here["PLAYER_NAME"].iloc[np.argmax(here["PTS"].to_numpy(float))]})
    check = pd.DataFrame(rows)

    w = _fit_shares(X, list(rows_of.values()), list(target.values()), penalty)
    weights = pd.Series(w, index=stats).sort_values(key=np.abs, ascending=False)
    if verbose:
        n = len(seasons)
        hits = lambda c: int((check[c] == check["WINNER"]).sum())
        print(f"\nMVP voting model: {int((share[known] > 0).sum())} vote-getters over {n} seasons, "
              f"{int(known.sum())} player-seasons, penalty {penalty:g}, temperature {temperature:.2f}")
        print(f"Each season predicted without seeing it: winner picked {hits('PICKED')} of {n}, "
              f"winner in the top three {int((check['WINNER_RANK'] <= 3).sum())} of {n}, "
              f"real top three found {check['TOP3_OF_3'].sum()} of {3 * n}")
        print(f"  for comparison, the best impact rating on a top-three team picks the winner {hits('TOP_TEAM_RATING')}, "
              f"the best impact rating anywhere {hits('BEST_RATING')}, the top scorer {hits('TOP_SCORER')}")
        print("What voters reward most: " + ", ".join(f"{_mvp_label(k)} ({v:+.2f})" for k, v in weights.head(6).items()))
    return AllNBAModel(weights, 0.0, penalty, seasons, check, None, "mvp", temperature=temperature)


def _mvp_label(k):
    return "past MVP votes" if k == "PRIOR" else LABELS[k]


def _tracker(season):
    """Basketball-Reference's MVP tracker by name_key, or None (past season, or the fetch failed)."""
    if season != max(SEASONS):
        return None
    try:
        t = fetch_mvp_tracker()
    except Exception as e:
        print(f"⚠️ Basketball-Reference MVP tracker not available ({type(e).__name__}: {e})")
        return None
    return t.assign(name_key=t["Player"].map(norm_name)).set_index("name_key")["TRACKER_PROB"]


def predict_mvp(voters, df_master, rating_model, season="2026-27", top=15, tracker=True):
    """Each eligible player's chance of winning MVP for a season, and his expected share of the vote.

    WIN_CHANCE   chance he wins; adds up to 1, and can't exceed his chance of reaching 65 games (REACH_65)
    SHARE_OF_POINTS  his expected share of all the voting points cast; adds up to 1 over the players
    ACTUAL_SHARE / FINISH   what happened, for seasons already voted on
    TEAM_RANK    his team's record among all teams
    WHY / WHY_NOT  the stats pushing him up and down the most
    RATING_RANK  where the impact model has him, for contrast
    TRACKER_PROB Basketball-Reference's MVP tracker (their own model), this season
                 only: a second opinion to compare against, not an input

    Players who can no longer reach 65 games are left out (from 2023-24).
    Early in a season this is "if the vote were today", on per-game numbers
    and records so far, with games projected to the end of the schedule. The
    chances don't know how much a season can still change: in November they
    are far too sure of themselves.
    """
    pool, Z = _mvp_frame(df_master, rating_model)
    here = (pool["SEASON"] == season).to_numpy()
    if not here.any():
        raise ValueError(f"no rotation players for {season}")
    rank_all = pool.loc[here, "RATING"].rank(ascending=False).astype(int)
    keep = here & pool["ELIGIBLE"].to_numpy()
    pool, Z = pool[keep], Z[keep]
    pull = Z * voters.weights.reindex(Z.columns)
    score = pull.sum(axis=1).to_numpy()
    reach = pool["REACH_65"].to_numpy(float)
    reasons = lambda row, sign: ", ".join(_mvp_label(k) for k, v in (row * sign).nlargest(2).items() if v > 0.15)
    out = pd.DataFrame({
        "Player": pool["PLAYER_NAME"], "TEAM": pool["TEAM_ABBREVIATION"], "GP": pool["GP"].astype(int),
        "PTS": pool["PTS"], "REB": pool["REB"], "AST": pool["AST"], "STL": pool["STL"], "BLK": pool["BLK"], "W_PCT": pool["W_PCT"],
        "TEAM_RANK": pool["TEAM_RANK"].astype(int),
        "WIN_CHANCE": _win_chances(_sharpness(voters, pool) * score, reach), "SHARE_OF_POINTS": _softmax(score),
        "REACH_65": reach,
        "RATING_RANK": rank_all.reindex(pool.index),
        "WHY": [reasons(r, 1) for _, r in pull.iterrows()], "WHY_NOT": [reasons(r, -1) for _, r in pull.iterrows()],
    }, index=pool.index)
    if pool["DECIDED"].any():
        out.insert(out.columns.get_loc("REACH_65"), "ACTUAL_SHARE", pool["SHARE"])
        out.insert(out.columns.get_loc("REACH_65"), "FINISH", pool["FINISH"])
    tr = _tracker(season) if tracker else None
    if tr is not None:
        out.insert(out.columns.get_loc("SHARE_OF_POINTS") + 1, "TRACKER_PROB",
                   out["Player"].map(norm_name).map(tr).fillna(0.0).to_numpy())
    out = out.sort_values("WIN_CHANCE", ascending=False).reset_index(drop=True)
    out.insert(0, "RANK", np.arange(1, len(out) + 1))
    out.insert(out.columns.get_loc("WIN_CHANCE") + 1, "WIN_PCT", (out["WIN_CHANCE"] * 100).round(1))   # the same chance as a percent
    out.attrs.update(season=season, n=len(out))
    return out.head(top) if top else out


# ---------------------------------------------------------------- injuries
_NUMBERS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
            "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "a few": 2, "a couple of": 2, "several": 3}
_UNIT_DAYS = {"day": 1, "week": 7, "month": 30}
_DURATION = re.compile(r"(\d+|" + "|".join(sorted(_NUMBERS, key=len, reverse=True)) + r")"
                       r"(?:\s*(?:-|to|or)\s*(?:\d+|" + "|".join(_NUMBERS) + r"))?\s+(?:more\s+|additional\s+)?(day|week|month)s?", re.I)


def _games_out(row, today, left):
    """Games still to miss from one injury-report line: (games, how it was read)."""
    text = str(row["Description"])
    if text.lower().startswith("out for season") or re.search(
            r"(?:end|rest|remainder) of the (?:regular )?season|season-ending|miss the (?:20\d\d-\d\d )?season", text, re.I):
        return left, "out for season"
    if not text.lower().startswith("out"):
        return 0.0, "day to day"
    m = _DURATION.search(text)
    if m:
        n = m.group(1).lower()
        days = (int(n) if n.isdigit() else _NUMBERS[n]) * _UNIT_DAYS[m.group(2).lower()]
        since = (today - row["Update"]).days if pd.notna(row["Update"]) else 0
        return round(max(days - since, 0) / 7 * GAMES_PER_WEEK), f"{m.group(0)} from {row['Update']:%b %d}"
    # one named game with no timeline: "out for Tuesday's (Dec. 8) game", "will not return to Tuesday's (Dec. 8) game"
    if (re.search(r"(?:out|OUT|Out) (?:for|on) \w+'?s? \(", text) or re.search(r"did not play (?:on|in) \w+", text, re.I)
            or re.search(r"\w+day's \([A-Z][a-z]+\.? \d+\) game", text)):
        return 1.0, "out for one game"
    return float(INDEFINITE_GAMES), "out indefinitely"


def use_injury_report(df_master, season="2026-27", today=None, refresh=False):
    """Fill KNOWN_ABSENCES from Basketball-Reference's injury report and return what it read.

    Timelines are read from the text ("re-evaluated in approximately six weeks",
    "at least four to six weeks", "3-4 months"), always the shorter end and
    counted from the update date, at GAMES_PER_WEEK. "Re-evaluated in" is a
    checkup, not a return, so these lean short. A line naming one game ("out for
    Tuesday's (Dec. 8) game", "will not return to ...") counts as one game; "out" with no timeline as INDEFINITE_GAMES; day-to-day as none. Set your own numbers after calling this:
    KNOWN_ABSENCES["Stephen Curry"] = 12 overrides the report.
    """
    rep = fetch_injuries(force=refresh)
    today = pd.Timestamp(today or pd.Timestamp.today().normalize())
    cur = _regular_season(df_master)
    cur = cur[cur["SEASON"] == season]
    names = dict(zip(cur["PLAYER_NAME"].map(norm_name), cur["PLAYER_NAME"]))
    left = SEASON_GAMES - cur.groupby("TEAM_ABBREVIATION")["GP"].max().max()
    rows = []
    for _, r in rep.iterrows():
        games, why = _games_out(r, today, left)
        rows.append({"Player": names.get(norm_name(r["Player"]), r["Player"]), "IN_DATA": norm_name(r["Player"]) in names,
                     "TEAM": r["Team"], "GAMES": games, "READ_AS": why, "Description": r["Description"]})
    out = pd.DataFrame(rows).sort_values("GAMES", ascending=False).reset_index(drop=True)
    KNOWN_ABSENCES.clear()
    KNOWN_ABSENCES.update({p: g for p, g, ok in zip(out["Player"], out["GAMES"], out["IN_DATA"]) if ok and g > 0})
    return out



# ---------------------------------------------------------------- All-Star
def _tax_steps(rank):
    return np.clip((np.asarray(rank, float) - TAX_FREE_RANK) / TAX_SPOTS_PER_STEP, 0, TAX_MAX_STEPS)


def _not_first(pool, score):
    """Is a teammate rated higher? (his team's best All-Star candidate pays no tax)"""
    return score.groupby([pool["SEASON"], pool["TEAM_ABBREVIATION"]]).rank(ascending=False, method="first") > 1


def fit_allstar_model(df_master, rating_model, penalty=None, verbose=True):
    """All-Star voting model, trained on every All-Star selection since 2015-16.

    A logistic regression like All-NBA, but on All-Star selections (injured
    selections in, their replacements out), so it learns what All-Star voters
    and coaches reward rather than borrowing the All-NBA vote. PRIOR is past
    All-Star selections. Checked one season at a time: each conference's 12
    most likely against who was really picked.

    A second stage then fits the teammate tax (see TAX_FREE_RANK) on the first
    stage's held-out scores and the standings when coaches voted. NO_TAX in
    .check is the same test without it.

    Caveat: the stats are full-season numbers, but the vote happens about 50
    games in, so the training sees a little of what came after the vote.
    """
    pool, Z = _voter_table(df_master, rating_model, "star")
    known = pool["DECIDED"].to_numpy()
    y = (pool["VOTES"] > 0).to_numpy()
    conf = np.where(pool["TEAM_ABBREVIATION"].isin(EAST), "East", "West")
    seasons = sorted(pool.loc[known, "SEASON"].unique())

    def held_out(C):
        chance = pd.Series(np.nan, index=pool.index)
        for s in seasons:
            test = known & (pool["SEASON"] == s).to_numpy()
            fit = LogisticRegression(C=C, max_iter=5000).fit(Z[known & ~test], y[known & ~test])
            chance[test] = fit.predict_proba(Z[test])[:, 1]
        return chance

    if penalty is None:
        loss = {}
        for C in PENALTIES:
            p = held_out(C)[known].clip(1e-6, 1 - 1e-6)
            loss[C] = float(-(np.where(y[known], np.log(p), np.log(1 - p))).mean())
        penalty = min(loss, key=loss.get)
    plain = held_out(penalty)

    # teammate tax, fitted on held-out scores and checked one season at a time
    score = np.log(plain.clip(1e-9, 1 - 1e-9) / (1 - plain.clip(1e-9, 1 - 1e-9)))
    steps = {}
    for s in seasons:
        ranks, teams = _vote_standings(df_master, rating_model, s)
        steps.update({(s, t): x for t, x in zip(teams, _tax_steps(ranks).mean(axis=0))})
    step = pd.Series([steps.get(k, 0.0) for k in zip(pool["SEASON"], pool["TEAM_ABBREVIATION"])], index=pool.index)
    S = pd.DataFrame({"SCORE": score.fillna(0), "TAX": step * _not_first(pool, score)})
    second = lambda rows: LogisticRegression(C=1000, max_iter=5000).fit(S[rows], y[rows])
    chance = pd.Series(np.nan, index=pool.index)
    for s in seasons:
        test = known & (pool["SEASON"] == s).to_numpy()
        chance[test] = second(known & ~test).predict_proba(S[test])[:, 1]
    two = second(known)
    tax = (float(two.intercept_[0]), float(two.coef_[0][0]), float(two.coef_[0][1]))

    rows = []
    for s in seasons:
        for c in ("East", "West"):
            here = (pool["SEASON"] == s).to_numpy() & (conf == c)
            g = pool[here]
            real = set(g.index[y[here]])
            top = lambda col: set(g[col].nlargest(12).index) if isinstance(col, str) else set(col[here].nlargest(12).index)
            rows.append({"SEASON": s, "CONF": c, "PICKED": len(real), "RIGHT_OF_12": len(top(chance) & real), "NO_TAX": len(top(plain) & real),
                         "TOP_SCORERS": len(top("PTS") & real), "TOP_RATING": len(top("RATING") & real)})
    check = pd.DataFrame(rows)
    fit = LogisticRegression(C=penalty, max_iter=5000).fit(Z[known], y[known])
    weights = pd.Series(fit.coef_[0], index=Z.columns).sort_values(key=np.abs, ascending=False)
    if verbose:
        n = 24 * len(seasons)
        print(f"\nAll-Star voting model: {int(y[known].sum())} selections over {len(seasons)} seasons, "
              f"{int(known.sum())} player-seasons, penalty C={penalty:g}")
        print(f"Each season predicted without seeing it: {check['RIGHT_OF_12'].sum()} of {n} spots right "
              f"({check['RIGHT_OF_12'].sum() / len(seasons):.1f} of 24 a season)")
        print(f"  for comparison, each conference's 12 top scorers get {check['TOP_SCORERS'].sum()}, "
              f"its 12 best impact ratings {check['TOP_RATING'].sum()}")
        lab = lambda k: "past All-Star selections" if k == "PRIOR" else LABELS[k]
        print(f"  without the teammate tax, {check['NO_TAX'].sum()}; the tax is {tax[2]:+.2f} per step "
              f"(three conference spots below 3rd) for anyone who isn't his team's best candidate")
        print("What voters reward most: " + ", ".join(f"{lab(k)} ({v:+.2f})" for k, v in weights.head(6).items()))
    return AllNBAModel(weights, float(fit.intercept_[0]), penalty, seasons, check, None, "star", tax=tax)


_allstar_cache = {}


# ---------------------------------------------------------------- history
AWARD_HISTORY = DATA_DIR / "award_history.parquet"
AWARD_ORDER = ["MVP", "MVP (B-Ref tracker)", "All-NBA", "All-NBA (1st)", "All-NBA (2nd)", "All-NBA (3rd)", "All-Star",
               "All-Defensive", "All-Defensive (1st)", "All-Defensive (2nd)", "Most Improved", "Most Improved (win)", "Defensive Player of the Year",
               "Rookie of the Year", "All-Rookie", "All-Rookie (1st)", "All-Rookie (2nd)", "Sixth Man of the Year", "Coach of the Year", "Clutch Player of the Year"]


def _for_history(df_master, season):
    """The master as the history measures it: this season's Basketball-Reference stats left out (they were only
    joined from Nov 13, 2026, so earlier days can't have them), ages kept. Every day is then measured the same way."""
    df = df_master.copy()
    now = df.index.get_level_values("SEASON") == season
    drop = [c for c in df.columns if c.startswith("BBR_") and c != "BBR_AGE"]
    df.loc[now, drop] = np.nan
    return df


def _group_snapshot(dm, rating_model, season, pen):
    """Rookie of the Year and Sixth Man chances in the history's long format, and the penalties used."""
    out, used = [], {}
    for award, title in (("roy", "Rookie of the Year"), ("smoy", "Sixth Man of the Year")):
        voters = _fit_group_model(award, dm, rating_model, pen.get(title), False, title)
        t = _predict_group(voters, dm, rating_model, season, None, title)
        out.append(pd.DataFrame({"AWARD": title, "Player": t["Player"], "TEAM": t["TEAM"], "GP": t["GP"],
                                 "CHANCE": t["WIN_PCT"].astype(float) / 100, "RANK": t["RANK"]}))
        used[title] = voters.penalty
    return pd.concat(out, ignore_index=True), used


def coy_snapshot(df_master, rating_model, season="2026-27", day=None, penalty=None, data=None):
    """Coach of the Year chances in the history's format (Player holds the coach), with records as they stood before
    `day` (default today: games through yesterday) from the game log, so a backfilled day and today are measured
    alike. data: (coaches, votes, stats, expectations) to reuse. Returns (rows, penalty)."""
    import coaches as C
    if data is None:
        data = (C.fetch_coaches(), C.fetch_coy_votes(), C.team_coaching_stats(current=True),
                C.fetch_win_totals())                                   # the betting lines: what voters judge against
    co, votes, stats, exp = data
    v = C.fit_coy_model(stats, co, votes, penalty=penalty, verbose=False, expectations=exp)
    day = pd.Timestamp(day if day is not None else pd.Timestamp.today()).normalize()
    st = C.stats_asof(stats, season, day)
    t = C.predict_coy(v, st, co, votes, season, top=100)
    gp = st[st["SEASON"] == season].set_index("TEAM")["GP"]
    rows = pd.DataFrame({"AWARD": "Coach of the Year", "Player": t["COACH"], "TEAM": t["TEAM"], "GP": t["TEAM"].map(gp).astype(float),
                         "CHANCE": t["WIN_CHANCE"].astype(float), "RANK": np.arange(1, len(t) + 1)})
    return rows, v.penalty


# ---------------------------------------------------------------- Clutch Player of the Year

# NBA.com's clutch time: the last five minutes, score within five. The award started in 2023-24, so the model has three
# voted seasons and stays small: clutch points (volume) and clutch points above what league-average clutch shooting
# would score on the same shots (efficiency), standardized within each season's pool. With each season held out it
# named all three winners (Curry, Brunson, Gilgeous-Alexander) and 4, 5 and 3 of the real top five. Of the other pairs
# and triples tried (plus-minus, clutch wins, makes, scoring average), none did better and several missed a winner;
# plus-minus barely moves voters.
CLUTCH_FEATURES = {"PTS": "clutch points", "PTS_ADDED": "clutch points above average shooting"}
CLUTCH_FROM = "2023-24"
CLUTCH_POOL_MIN = 50.0            # clutch minutes over a full season to be in the pool; scaled by games so far
CLUTCH_PENALTY = 0.01
# A season in progress: rebuilt as of 10, 22, 35 and 50 games into 2023-24 to 2025-26 (date_to on the clutch split),
# the vote shares wanted 0.53, 0.63, 0.83 and 0.87 of full strength: about (games/82)^0.3. Clutch leads are noisier
# than they look, but the eventual winner led at each checkpoint in 2 of 3 seasons.
EARLY_FLATTEN["clutch"] = 0.3


def _clutch_votes(refresh=False):
    """Clutch Player of the Year voting (Basketball-Reference): SEASON, key, SHARE, FINISH. Cached."""
    cache = DATA_DIR / "clutch_voting.parquet"
    if cache.exists() and not refresh:
        return pd.read_parquet(cache)
    from io import StringIO
    frames = []
    for year in range(int(CLUTCH_FROM[:4]) + 1, int(max(SEASONS)[:4]) + 1):
        html = _get(f"https://www.basketball-reference.com/awards/awards_{year}.html")
        at = html.find('id="clutch_poy"')
        if at < 0:
            continue                                                        # not voted on yet
        tb = pd.read_html(StringIO(html[html.rfind("<table", 0, at):html.find("</table>", at) + 8]))[0]
        tb.columns = [c[-1] if isinstance(c, tuple) else c for c in tb.columns]
        frames.append(pd.DataFrame({"SEASON": f"{year - 1}-{str(year)[2:]}", "key": tb["Player"].map(norm_name),
                                    "SHARE": pd.to_numeric(tb["Share"], errors="coerce").fillna(0.0),
                                    "FINISH": np.arange(1, len(tb) + 1)}))
    out = pd.concat(frames, ignore_index=True)
    out.to_parquet(cache, index=False)
    return out


def clutch_stats(season, day=None, refresh=None):
    """Every player's clutch totals (NBA.com) through the day before `day` (None: the whole season so far), with
    PTS_ADDED: points minus what the league's clutch true shooting would score on his shots and free throws."""
    import time
    from nba_api.stats.endpoints import LeagueDashPlayerClutch
    from nba_viz_utils import cached_fetch
    last = None if day is None else pd.Timestamp(day).normalize() - pd.Timedelta(days=1)
    tag = f"player_clutch_{season}" + ("" if last is None else f"_to_{last:%Y%m%d}")
    fresh = (season == max(SEASONS) and last is None) if refresh is None else refresh
    d = cached_fetch(tag, lambda: LeagueDashPlayerClutch(
        season=season, per_mode_detailed="Totals", clutch_time="Last 5 Minutes", ahead_behind="Ahead or Behind",
        point_diff=5, timeout=60, date_to_nullable="" if last is None else last.strftime("%m/%d/%Y")).get_data_frames()[0],
        force_refresh=fresh).copy()
    time.sleep(0.3)
    d["PLAYER_ID"] = d["PLAYER_ID"].astype(int)
    d["key"] = d["PLAYER_NAME"].map(norm_name)
    league_ts = d["PTS"].sum() / (2 * (d["FGA"].sum() + 0.44 * d["FTA"].sum()))
    d["PTS_ADDED"] = d["PTS"] - 2 * league_ts * (d["FGA"] + 0.44 * d["FTA"])
    d["SEASON"] = season
    return d


def _clutch_pool(d, games):
    d = d[d["MIN"] >= CLUTCH_POOL_MIN * min(games, SEASON_GAMES) / SEASON_GAMES].copy()
    X = d[list(CLUTCH_FEATURES)].astype(float)
    return d, ((X - X.mean()) / X.std()).fillna(0).to_numpy()


@dataclass
class ClutchModel:
    weights: pd.Series
    penalty: float
    check: pd.DataFrame = field(default_factory=pd.DataFrame)
    avail: tuple = (None, None)        # beta parameters for the share of games a clutch-pool player plays


def _season_games(season, day=None):
    """Each player's games played (all teams) through the day before `day` (None: the whole season), by PLAYER_ID."""
    from team_projection import _asof_minutes
    last = (pd.Timestamp(day).normalize() if day is not None
            else pd.Timestamp.today().normalize() if season == max(SEASONS)
            else pd.Timestamp(f"{int(season[:4]) + 1}-06-30")) - pd.Timedelta(days=1)
    return _asof_minutes(season, last).groupby("PLAYER_ID")["GP"].sum()


def _clutch_reach(d, season, day, avail):
    """Kept for its other outputs (season games, games out): Clutch Player has no 65-game rule, so reach is always 1. Returns (reach, season games, games out)."""
    from team_projection import load_games
    g = load_games(season)
    if day is not None:
        g = g[pd.to_datetime(g["DATE"]) < pd.Timestamp(day).normalize()]
    team_games = pd.concat([g["HOME"], g["AWAY"]]).value_counts()
    pool = pd.DataFrame({"SEASON": season, "PLAYER_ID": d["PLAYER_ID"].to_numpy(),
                         "GP": d["PLAYER_ID"].map(_season_games(season, day)).fillna(d["GP"]).to_numpy(),
                         "TEAM_GAMES": d["TEAM_ABBREVIATION"].map(team_games).fillna(0).to_numpy()}, index=d.index)
    pool["OUT"] = 0.0
    if day is None and season == max(SEASONS) and KNOWN_ABSENCES:
        out = {norm_name(k): v for k, v in KNOWN_ABSENCES.items()}
        pool["OUT"] = d["key"].map(out).fillna(0).astype(float).to_numpy()
    reach = pd.Series(1.0, index=pool.index)                 # Clutch Player has no 65-game rule
    return reach.to_numpy(), pool["GP"].to_numpy(), pool["OUT"].to_numpy()


def fit_clutch_model(penalty=CLUTCH_PENALTY, verbose=True):
    """Clutch Player of the Year vote shares as a softmax over each season's pool, every voted season held out once.
    check: SEASON, WINNER, PICKED, WINNER_RANK, WIN_CHANCE, TOP5_HITS."""
    votes = _clutch_votes()
    seasons = sorted(votes["SEASON"].unique())
    pools = {}
    shares = []
    for s in seasons:
        d = clutch_stats(s, refresh=False)
        d = d[d["MIN"] >= CLUTCH_POOL_MIN].copy()
        d["SEASON_GP"] = d["PLAYER_ID"].map(_season_games(s)).fillna(d["GP"]).to_numpy()
        d["SHARE"] = d["key"].map(votes[votes["SEASON"] == s].set_index("key")["SHARE"]).fillna(0.0).to_numpy()
        shares.append((d["SEASON_GP"] / SEASON_GAMES).clip(0.005, 0.995))
        X = d[list(CLUTCH_FEATURES)].astype(float)
        pools[s] = (d, ((X - X.mean()) / X.std()).fillna(0).to_numpy())
    share = pd.concat(shares)
    k = share.mean() * (1 - share.mean()) / share.var() - 1
    avail = (share.mean() * k, (1 - share.mean()) * k)

    def fit(use):
        Z = np.vstack([pools[s][1] for s in use])
        sizes = np.cumsum([0] + [len(pools[s][0]) for s in use])
        groups = [np.arange(a, b) for a, b in zip(sizes[:-1], sizes[1:])]
        q = [pools[s][0]["SHARE"].to_numpy() / pools[s][0]["SHARE"].sum() for s in use]
        return _fit_shares(Z, groups, q, penalty)
    rows = []
    for s in seasons:
        w = fit([x for x in seasons if x != s])
        d, Z = pools[s]
        p = _softmax(Z @ w)
        win = int(d["SHARE"].to_numpy().argmax())
        real5 = set(np.argsort(-d["SHARE"].to_numpy())[:5])
        rows.append({"SEASON": s, "WINNER": d["PLAYER_NAME"].iloc[win], "PICKED": d["PLAYER_NAME"].iloc[int(p.argmax())],
                     "WINNER_RANK": int((p > p[win]).sum()) + 1, "WIN_CHANCE": float(p[win]),
                     "TOP5_HITS": len(set(np.argsort(-p)[:5]) & real5),
                     "TOP_SCORER_RANK": int(d["PTS"].rank(ascending=False, method="min").iloc[win]),
                     "MOST_ADDED_RANK": int(d["PTS_ADDED"].rank(ascending=False, method="min").iloc[win])})
    check = pd.DataFrame(rows)
    model = ClutchModel(pd.Series(fit(seasons), index=list(CLUTCH_FEATURES)), penalty, check, avail)
    if verbose:
        print(f"Clutch Player: picked the winner in {int((check.WINNER_RANK == 1).sum())} of {len(check)} held-out seasons; "
              f"weights {model.weights.round(2).to_dict()}")
        print(check.to_string(index=False))
    return model


def predict_clutch(model, season="2026-27", day=None, top=20):
    """This season's Clutch Player chances, with stats through the day before `day` (None: the latest). Softened early
    in the season by (games/82) ** EARLY_FLATTEN["clutch"], games from the game log. The 65-game rule applies: REACH_65
    is his chance of getting there (games so far against a beta-binomial for the rest, as the other awards do), and
    the chances come from drawing who qualifies (_win_chances), so nobody's can exceed his reach. GP is clutch games;
    SEASON_GP all games."""
    from team_projection import load_games
    g = load_games(season)
    if day is not None:
        g = g[pd.to_datetime(g["DATE"]) < pd.Timestamp(day).normalize()]
    games = pd.concat([g["HOME"], g["AWAY"]]).value_counts().max() if len(g) else 1
    d, Z = _clutch_pool(clutch_stats(season, day), games)
    reach, season_gp, out_games = _clutch_reach(d, season, day, model.avail)
    chance = _win_chances(_early("clutch", games) * (Z @ model.weights.to_numpy()), reach)
    tsa = d["FGA"] + 0.44 * d["FTA"]
    out = pd.DataFrame({"Player": d["PLAYER_NAME"].to_numpy(), "TEAM": d["TEAM_ABBREVIATION"].to_numpy(),
                        "GP": d["GP"].astype(int).to_numpy(), "SEASON_GP": season_gp.astype(int), "OUT": out_games.astype(int), "REACH_65": reach.round(3),
                        "W": d["W"].astype(int).to_numpy(), "L": d["L"].astype(int).to_numpy(),
                        "MIN": d["MIN"].round(1).to_numpy(), "PTS": d["PTS"].astype(int).to_numpy(),
                        "TS_PCT": (d["PTS"] / (2 * tsa)).where(tsa > 0).round(3).to_numpy(),
                        "PTS_ADDED": d["PTS_ADDED"].round(1).to_numpy(), "PLUS_MINUS": d["PLUS_MINUS"].astype(int).to_numpy(),
                        "CHANCE": chance})
    out = out.sort_values("CHANCE", ascending=False).reset_index(drop=True)
    out.insert(0, "RANK", np.arange(1, len(out) + 1))
    out.attrs.update(season=season, games=int(games))
    return out.head(top) if top else out


def clutch_snapshot(season="2026-27", day=None, model=None):
    """Clutch Player chances in the history's format: today's with KNOWN_ABSENCES, a past `day` with none (there are no
    old injury reports). Returns (rows, penalty)."""
    model = model or fit_clutch_model(verbose=False)
    t = predict_clutch(model, season, day, top=None)
    return (pd.DataFrame({"AWARD": "Clutch Player of the Year", "Player": t["Player"], "TEAM": t["TEAM"],
                          "GP": t["SEASON_GP"].astype(float), "CHANCE": t["CHANCE"].astype(float), "RANK": t["RANK"]}), model.penalty)


def deserving_clutch(season="2026-27", day=None, top=20):
    """Who has earned Clutch Player of the Year, ignoring voters: VALUE = clutch points above what average clutch shooting
    would score on his shots (PTS_ADDED) minus his turnovers at the league's clutch points per possession (a turnover
    throws away an average possession). Efficiency over volume; assists are left out (how much of the shot the pass
    deserves is a guess). Same pool as the voting model. Past seasons rank the winner 1st (Curry 2023-24), 8th (Brunson
    2024-25, the volume pick) and 1st (Gilgeous-Alexander 2025-26). VOTE_SHARE for seasons already voted on."""
    from team_projection import load_games
    g = load_games(season)
    if day is not None:
        g = g[pd.to_datetime(g["DATE"]) < pd.Timestamp(day).normalize()]
    games = pd.concat([g["HOME"], g["AWAY"]]).value_counts().max() if len(g) else 1
    d, _ = _clutch_pool(clutch_stats(season, day), games)
    ppp = d["PTS"].sum() / (d["FGA"] + 0.44 * d["FTA"] + d["TOV"]).sum()
    votes = _clutch_votes()
    out = pd.DataFrame({"Player": d["PLAYER_NAME"].to_numpy(), "TEAM": d["TEAM_ABBREVIATION"].to_numpy(), "GP": d["GP"].astype(int).to_numpy(),
                        "MIN": d["MIN"].round(1).to_numpy(), "PTS": d["PTS"].astype(int).to_numpy(), "TOV": d["TOV"].astype(int).to_numpy(),
                        "PTS_ADDED": d["PTS_ADDED"].round(1).to_numpy(), "VALUE": (d["PTS_ADDED"] - ppp * d["TOV"]).round(1).to_numpy(),
                        "VOTE_SHARE": d["key"].map(votes[votes["SEASON"] == season].set_index("key")["SHARE"]).fillna(0.0).to_numpy()})
    out = out.sort_values("VALUE", ascending=False).reset_index(drop=True)
    out.insert(0, "RANK", np.arange(1, len(out) + 1))
    out.attrs.update(season=season, ppp=float(ppp))
    return out.head(top) if top else out


AWARD_ABSENCES = DATA_DIR / "award_absences.parquet"
INJURIES_FROM = "2026-12-09"        # the first snapshot to count the injury report and keep this season's B-Ref stats; earlier days don't


def award_snapshot(df_master, rating_model, season="2026-27", penalties=None, injuries=True, bbref=True, date=None):
    """Every player's chance in every award race today, long format: AWARD, Player, TEAM, GP, CHANCE, RANK.

    Measured the way the history is (_for_history). injuries=True (from INJURIES_FROM on) counts today's injury
    absences: KNOWN_ABSENCES as you've set them (the injury cell, with your overrides), or, if it's empty, the injury
    report read fresh. Each day in the history is then what was known that day; days before INJURIES_FROM have none
    (there are no old injury reports to rebuild them from). The absences used are in attrs["absences"], and
    save_award_snapshot keeps them in data/award_absences.parquet so the site can use the same ones.
    injuries=False: none, as before. penalties: {award: penalty} to skip the penalty search.
    bbref=True (from INJURIES_FROM on) keeps this season's Basketball-Reference stats and the All-Star teammate penalty,
    so the saved chances match the live tables; bbref=False leaves both out (_for_history), as for the days before.
    """
    pen = penalties or {}
    saved = dict(KNOWN_ABSENCES)
    if not injuries:
        KNOWN_ABSENCES.clear()
    elif not KNOWN_ABSENCES:
        try:
            use_injury_report(df_master, season)
        except Exception as e:
            print(f"⚠️ injury report not read; no absences counted ({type(e).__name__}: {e})")
    used = dict(KNOWN_ABSENCES)
    try:
        dm = df_master if bbref else _for_history(df_master, season)
        nba = fit_allnba_model(dm, rating_model, penalty=pen.get("All-NBA"), verbose=False)
        star = fit_allstar_model(dm, rating_model, penalty=pen.get("All-Star"), verbose=False)
        dfn = fit_alldefense_model(dm, rating_model, penalty=pen.get("All-Defensive"), verbose=False)
        mip = fit_mip_model(dm, rating_model, penalty=pen.get("Most Improved"), verbose=False)
        mip_win = fit_mip_winner_model(dm, rating_model, penalty=pen.get("Most Improved (win)"), verbose=False)
        dpoy = fit_dpoy_model(dm, rating_model, penalty=pen.get("Defensive Player of the Year"), verbose=False)
        mvp = fit_mvp_model(dm, rating_model, penalty=pen.get("MVP"), verbose=False)
        rook = fit_allrookie_model(dm, rating_model, penalty=pen.get("All-Rookie"), verbose=False)
        parts = {
            "MVP": predict_mvp(mvp, dm, rating_model, season, top=None).rename(columns={"WIN_CHANCE": "CHANCE"}),
            "All-NBA": predict_allnba(nba, dm, rating_model, season, top=None, sort_by="PLACEMENT"),   # RANK as in the saved history
            "All-Star": predict_allstars(star, dm, rating_model, season, next_up=40, tax=bbref)   # teammate penalty from INJURIES_FROM, as the tables
                        .assign(CHANCE=lambda t: t["PICK_CHANCE"]),       # games missed by the vote count
            "All-Defensive": pick_all_defense(rating_model, dm, season, top=None, voters=dfn),
            "Most Improved": predict_mip(mip, dm, rating_model, season, top=None, winner=mip_win),
            "All-Rookie": predict_allrookie(rook, dm, rating_model, season, top=None),
        }
        parts["Most Improved (win)"] = parts["Most Improved"].assign(CHANCE=lambda t: t["WIN_PCT"] / 100)
        for award, teams in (("All-NBA", ("1st", "2nd", "3rd")), ("All-Defensive", ("1st", "2nd")), ("All-Rookie", ("1st", "2nd"))):
            for t in teams:
                parts[f"{award} ({t})"] = parts[award].assign(CHANCE=lambda x, c=f"CHANCE_{t.upper()}": x[c])
        parts["Defensive Player of the Year"] = predict_dpoy(dpoy, dm, rating_model, season, top=None).rename(columns={"WIN_CHANCE": "CHANCE"})
        groups, group_pens = _group_snapshot(dm, rating_model, season, pen)
        try:
            clutch = clutch_snapshot(season)[0]                 # its own data: never let it sink the rest
        except Exception as e:
            clutch = None
            print(f"⚠️ Clutch Player left out of the snapshot ({type(e).__name__}: {e})")
    finally:
        KNOWN_ABSENCES.clear()
        KNOWN_ABSENCES.update(saved)
    out = []
    for award, t in parts.items():
        t = t.sort_values("CHANCE", ascending=False).reset_index(drop=True)
        out.append(pd.DataFrame({"AWARD": award, "Player": t["Player"], "TEAM": t["TEAM"],
                                 "GP": t["GP"] if "GP" in t.columns else np.nan, "CHANCE": t["CHANCE"].astype(float),
                                 "RANK": np.arange(1, len(t) + 1)}))
    tr = _tracker(season)                                 # saved alongside, for the season-end comparison
    if tr is not None:
        m = parts["MVP"][["Player", "TEAM", "GP"]].assign(CHANCE=lambda t: t["Player"].map(norm_name).map(tr).fillna(0.0))
        m = m.sort_values("CHANCE", ascending=False).reset_index(drop=True)
        out.append(m.assign(AWARD="MVP (B-Ref tracker)", RANK=np.arange(1, len(m) + 1))[["AWARD", "Player", "TEAM", "GP", "CHANCE", "RANK"]])
    out.append(groups)
    coy_pen = None
    try:                                                  # team-level and its own data: never let it sink the rest
        # records through the night this snapshot covers: stats_asof counts games before its day (Dec 19: the 11:30pm
        # run passed no day, so "today" left that night's games out and records ran a game behind)
        thru = pd.Timestamp(date).normalize() + pd.Timedelta(days=1) if date is not None else None
        coy, coy_pen = coy_snapshot(df_master, rating_model, season, day=thru, penalty=pen.get("Coach of the Year"))
        out.append(coy)
    except Exception as e:
        print(f"⚠️ Coach of the Year left out of the snapshot ({type(e).__name__}: {e})")
    if clutch is not None:
        out.append(clutch)
    out = pd.concat(out, ignore_index=True)
    out.attrs["penalties"] = {**group_pens, "All-NBA": nba.penalty, "All-Star": star.penalty, "All-Defensive": dfn.penalty,
                              "Most Improved": mip.penalty, "Most Improved (win)": mip_win.penalty,
                              "Defensive Player of the Year": dpoy.penalty, "MVP": mvp.penalty, "All-Rookie": rook.penalty,
                              **({"Coach of the Year": coy_pen} if coy_pen is not None else {})}
    out.attrs["absences"] = used
    return out


def race_snapshot(race, df_master, rating_model, season="2026-27", penalty=None, injuries=True, bbref=True):
    """One race of award_snapshot, same rows and the same way, for recomputing the history after a change to that
    race's model alone (pipeline/recompute_history.py --race). Only "All-Defensive" so far (with its 1st and 2nd)."""
    if race != "All-Defensive":
        raise NotImplementedError(f"race_snapshot: {race!r} not supported yet; recompute every race instead")
    saved = dict(KNOWN_ABSENCES)
    if not injuries:
        KNOWN_ABSENCES.clear()
    try:
        dm = df_master if bbref else _for_history(df_master, season)
        dfn = fit_alldefense_model(dm, rating_model, penalty=penalty, verbose=False)
        t = pick_all_defense(rating_model, dm, season, top=None, voters=dfn)
    finally:
        KNOWN_ABSENCES.clear()
        KNOWN_ABSENCES.update(saved)
    out = []
    for award, col in (("All-Defensive", "CHANCE"), ("All-Defensive (1st)", "CHANCE_1ST"), ("All-Defensive (2nd)", "CHANCE_2ND")):
        x = t.assign(CHANCE=t[col]).sort_values("CHANCE", ascending=False).reset_index(drop=True)
        out.append(pd.DataFrame({"AWARD": award, "Player": x["Player"], "TEAM": x["TEAM"],
                                 "GP": x["GP"] if "GP" in x.columns else np.nan, "CHANCE": x["CHANCE"].astype(float),
                                 "RANK": np.arange(1, len(x) + 1)}))
    return pd.concat(out, ignore_index=True)


def save_award_snapshot(df_master, rating_model, date=None, season="2026-27", penalties=None, path=AWARD_HISTORY):
    """Add today's (or `date`'s) award chances to data/award_history.parquet, replacing that date if it's there."""
    date = pd.Timestamp(date or pd.Timestamp.today()).normalize()
    snap = award_snapshot(df_master, rating_model, season, penalties, date=date)
    used = snap.attrs.get("absences", {})
    snap = snap.assign(DATE=date)
    pens = snap.attrs.get("penalties")
    ab = pd.DataFrame({"DATE": date, "Player": list(used), "GAMES": [float(g) for g in used.values()]})
    if AWARD_ABSENCES.exists():
        old_ab = pd.read_parquet(AWARD_ABSENCES)
        ab = pd.concat([old_ab[old_ab["DATE"] != date], ab], ignore_index=True)
    ab.to_parquet(AWARD_ABSENCES, index=False)
    full = snap
    if path.exists():
        old = pd.read_parquet(path)
        full = pd.concat([old[old["DATE"] != date], snap], ignore_index=True)
    full.sort_values(["DATE", "AWARD", "RANK"]).to_parquet(path, index=False)
    snap.attrs["penalties"] = pens
    return snap


def award_movers(since=None, until=None, award=None, top=8, min_change=0.005, path=AWARD_HISTORY):
    """Who gained and lost the most in each award race between two saved days.

    since / until: dates (the nearest saved day on or after `since`, on or
    before `until`); default the first and last saved days. Returns a table per
    award with CHANCE_THEN, CHANCE_NOW, CHANGE and RANK_THEN -> RANK_NOW, the
    biggest gainers then the biggest losers. A player missing on one day (not
    yet in the pool, or dropped out of it: too few games, or hurt) counts as 0
    there. Changes under `min_change` are left out.
    """
    h = pd.read_parquet(path)
    days = sorted(h["DATE"].unique())
    d0 = min(d for d in days if since is None or d >= pd.Timestamp(since))
    d1 = max(d for d in days if until is None or d <= pd.Timestamp(until))
    out = []
    for a in ([award] if award else [x for x in AWARD_ORDER if x in set(h["AWARD"])]):
        then = h[(h["DATE"] == d0) & (h["AWARD"] == a)].set_index("Player")
        now = h[(h["DATE"] == d1) & (h["AWARD"] == a)].set_index("Player")
        j = now[["TEAM", "CHANCE", "RANK"]].join(then[["CHANCE", "RANK"]], rsuffix="_THEN", how="outer")
        j["TEAM"] = j["TEAM"].fillna(then["TEAM"].reindex(j.index))
        j = j.rename(columns={"CHANCE": "CHANCE_NOW", "RANK": "RANK_NOW"}).fillna({"CHANCE_NOW": 0.0, "CHANCE_THEN": 0.0})
        j["CHANGE"] = j["CHANCE_NOW"] - j["CHANCE_THEN"]
        up = j[j["CHANGE"] >= min_change].nlargest(top, "CHANGE").assign(DIRECTION="gained")
        down = j[j["CHANGE"] <= -min_change].nsmallest(top, "CHANGE").assign(DIRECTION="lost")
        part = pd.concat([up, down]).reset_index().assign(AWARD=a)
        out.append(part[["AWARD", "DIRECTION", "Player", "TEAM", "CHANCE_THEN", "CHANCE_NOW", "CHANGE", "RANK_THEN", "RANK_NOW"]])
    res = pd.concat(out, ignore_index=True)
    res.attrs.update(since=str(pd.Timestamp(d0).date()), until=str(pd.Timestamp(d1).date()))
    return res


def _contract_team(name):
    """The team a player is under contract with this season (Basketball-Reference), or None."""
    from bbref_stats import fetch_contract_years
    from trade_value import BBR_TEAM
    c = fetch_contract_years()
    c = c[(c["SEASON"] == max(c["SEASON"].min(), "2026-27")) & (c["Player"].map(norm_name) == norm_name(name))]
    return None if c.empty else c["Tm"].replace(BBR_TEAM).iloc[0]


OVERRIDES_FILE = Path(__file__).with_name("absence_overrides.py")


def load_overrides(path=OVERRIDES_FILE):
    """Your absence overrides ({player: (games, date set)}), read fresh from awards/absence_overrides.py each call."""
    import runpy
    return dict(runpy.run_path(str(path))["OVERRIDES"])


def load_past_overrides(path=OVERRIDES_FILE):
    """Estimates taken out since ({player: (games, date set, first day it no longer held)}), for recomputing past days only."""
    import runpy
    return dict(runpy.run_path(str(path)).get("PAST", {}))


# kept from NBA.com's player game log each build: the official line of every game (Ask's "last N games" reads it too)
LOG_COLS = ["PLAYER_ID", "PLAYER_NAME", "TEAM_ABBREVIATION", "GAME_ID", "GAME_DATE", "MATCHUP", "WL", "MIN", "PTS", "REB", "AST", "STL",
            "BLK", "TOV", "FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA"]


def player_log(season):
    """NBA.com's game log, read fresh: every player's line in every game this season (LOG_COLS), saved to the cache."""
    from nba_viz_utils import cached_fetch                      # (it also sets the headers NBA.com wants)
    from nba_api.stats.endpoints import PlayerGameLogs
    return cached_fetch(f"player_games_{season}_regular",
                        lambda: PlayerGameLogs(season_nullable=season, season_type_nullable="Regular Season", league_id_nullable="00",
                                               timeout=60).get_data_frames()[0][LOG_COLS], force_refresh=True)


def _last_played(season, since):
    """{player (norm_name): the date of his last game} for games on or after `since`, from the league's game logs, read fresh.
    Empty if they can't be read: then the estimates just count down."""
    try:
        g = player_log(season)
        g = g[g["MIN"] > 0].assign(DATE=lambda x: pd.to_datetime(x["GAME_DATE"]).dt.normalize())
        g = g[g["DATE"] >= pd.Timestamp(since)]
        return g.groupby(g["PLAYER_NAME"].map(norm_name))["DATE"].max().to_dict()
    except Exception as e:
        print(f"⚠️ game logs not read ({type(e).__name__}: {e}); players who are back may still count as out")
        return {}


def add_absences(df_master, overrides, season="2026-27", today=None):
    """Your own absence estimates, counted down as the team plays, so they expire on their own.

        add_absences(df_master, {"Duncan Robinson": (4, "2026-11-17")})   # 4 games from Nov 17

    An entry stops counting once he plays in a game after its date (the date itself can be the game he was hurt in).
    Each entry is (games he'll miss, the date you set it). Games still to miss =
    games minus his team's games played on or after that date; at 0 the entry
    has expired and is dropped. Remaining ones go into KNOWN_ABSENCES (after
    use_injury_report, so they win over it). Returns a table of every entry.
    A player in team_projection.RETURNING (yet to play this season) counts too, on that
    team's games, and his line wins over the date there, even at 0 games left. So does anyone else yet to play
    (out since before the season): on the team his contract is with.
    """
    from team_projection import RETURNING, load_games
    from player_ranking import _regular_season
    games = load_games(season)
    cur = _regular_season(df_master)
    cur = cur[cur["SEASON"] == season].sort_values("GP").drop_duplicates("PLAYER_ID", keep="last")
    team = dict(zip(cur["PLAYER_NAME"], cur["TEAM_ABBREVIATION"]))
    played_names = {norm_name(p): p for p in team}
    back = {norm_name(p): (p, v[0]) for p, v in RETURNING.items() if norm_name(p) not in played_names}
    seen = _last_played(season, min(v[1] for v in overrides.values())) if overrides else {}
    hurt, listed_out = {}, set()                          # when the injury report last wrote about each player; who it has Out
    if seen:
        try:
            rep = fetch_injuries()
            hurt = dict(zip(rep["Player"].map(norm_name), pd.to_datetime(rep["Update"])))
            listed_out = set(rep.loc[rep["Description"].str.match(r"\s*Out\b", case=False, na=False), "Player"].map(norm_name))
        except Exception as e:
            print(f"⚠️ injury report dates not read ({type(e).__name__}: {e})")
    rows = []
    for name, (n, since, *_) in overrides.items():       # an optional third date: when the length was public
        key = norm_name(name)
        returning = name not in team and key in back
        if name not in team and key in played_names and any(norm_name(p) == key for p in RETURNING):
            name = played_names[key]                  # back from RETURNING: now an ordinary entry
        if returning:
            name, t = back[key]
            team[name] = t
        t = team.get(name)
        if t is None:                                 # yet to play this season: the team his contract is with
            t = _contract_team(name)
            if t is not None:
                team[name] = t
                returning = True
        if t is None:
            rows.append({"Player": name, "TEAM": None, "SET": since, "GAMES": n, "PLAYED_SINCE": None, "LEFT": None,
                         "STATUS": "name not found this season"})
            continue
        day = pd.Timestamp(since)
        played = int((((games["HOME"] == t) | (games["AWAY"] == t)) & (games["DATE"] >= day)).sum())
        left = max(n - played, 0)
        if key in seen and seen[key] > day:               # he has played since: back
            rows.append({"Player": name, "TEAM": t, "SET": since, "GAMES": n, "PLAYED_SINCE": played, "LEFT": 0,
                         "STATUS": "back: delete this line"})
            if not (key in hurt and hurt[key] > seen[key]):      # unless the report has him hurt again after that game
                KNOWN_ABSENCES.pop(name, None)
            continue
        rows.append({"Player": name, "TEAM": t, "SET": since, "GAMES": n, "PLAYED_SINCE": played, "LEFT": left,
                     "STATUS": "out" if left else "yet to play: update this line" if returning
                     else "count used up, still listed out: update this line" if key in listed_out else "expired: delete this line"})
        if left or returning:
            KNOWN_ABSENCES[name] = left
        else:
            KNOWN_ABSENCES.pop(name, None)       # the report may still list him; your read says he's back
    out = pd.DataFrame(rows)
    if len(out):                                       # newest first, so this week's injuries are at the top
        out["SET"] = pd.to_datetime(out["SET"])
        out = out.sort_values("SET", ascending=False, kind="stable").reset_index(drop=True)
    done = out.loc[out["STATUS"] != "out", "Player"].tolist()
    late = out.loc[out["STATUS"].str.startswith("yet to play"), "Player"].tolist() if len(out) else []
    # used up, not played since, and the report still has him Out: the site would show him healthy (Banchero and Lillard,
    # Dec 2026). Only a warning: how long he's out stays your call. update_master sends it as a notification
    stale = out.loc[out["STATUS"].str.startswith("count used up"), "Player"].tolist() if len(out) else []
    done = [p for p in done if p not in late and p not in stale]
    out.attrs["stale"] = late + stale
    if stale:
        print(f"⚠️ games used up but still listed out, set a new number: {stale}")
    if late:
        print(f"⚠️ due back by your estimate but yet to play, update: {late}")
    if done:
        print(f"⚠️ back, expired or not found, delete the line: {done}")
    return out


# ---------------------------------------------------------------- Rookie of the Year and Sixth Man of the Year
# Same listwise approach as MVP: a softmax over each season's pool, weights fitted to vote shares, a temperature
# fitted on held-out seasons so the chances read as percentages. Pools: Rookie of the Year = first-year players;
# Sixth Man = bench players (not starters, by Basketball-Reference's games-started column).

def _vote_shares(name, years):
    """Basketball-Reference award vote shares for a season-end year range: name_key, SEASON, share."""
    from io import StringIO
    from nba_viz_utils import cached_fetch as _cf
    def fetch():
        frames = []
        for year in years:
            try:
                html = _get(f"https://www.basketball-reference.com/awards/awards_{year}.html")
            except Exception as e:                       # a season's page isn't up yet (in progress)
                print(f"   no {name} page for {year} yet ({type(e).__name__})")
                continue
            at = html.find(f'id="{name}"')
            if at < 0:
                continue
            t = pd.read_html(StringIO(html[html.rfind("<table", 0, at):html.find("</table>", at) + 8]))[0]
            t.columns = [c[-1] if isinstance(c, tuple) else c for c in t.columns]
            frames.append(t[["Player", "Share"]].assign(SEASON=f"{year - 1}-{str(year)[2:]}"))
        return pd.concat(frames, ignore_index=True).astype({"Player": str, "Share": str})
    raw = _cf(f"{name}_voting", fetch)
    raw["name_key"] = raw.Player.map(norm_name)
    raw["share"] = pd.to_numeric(raw.Share, errors="coerce").fillna(0.0)
    return raw[["name_key", "SEASON", "share"]]


def _starts_table():
    """Games and starts per player-season (G, GS) and a starter flag (started at least half his games), Basketball-Reference.

    Past seasons are cached for good; the season in progress is refetched when its cache is a day old.
    """
    from io import StringIO
    import time as _time
    from nba_viz_utils import CACHE_DIR, cached_fetch as _cf
    now_year = int(max(SEASONS)[:4]) + 1
    def fetch(years):
        frames = []
        for year in years:
            try:
                html = _get(f"https://www.basketball-reference.com/leagues/NBA_{year}_per_game.html")
            except Exception as e:
                print(f"   no per-game page for {year} yet ({type(e).__name__})")
                continue
            at = html.find('id="per_game_stats"')
            if at < 0:
                continue
            t = pd.read_html(StringIO(html[html.rfind("<table", 0, at):html.find("</table>", at) + 8]))[0]
            t = t[t["Player"].astype(str) != "Player"]
            frames.append(t[["Player", "Team", "G", "GS"]].assign(SEASON=f"{year - 1}-{str(year)[2:]}"))
        return pd.concat(frames, ignore_index=True)
    past = _cf("bbref_starts", lambda: fetch(range(2016, now_year)))
    past = past[past["SEASON"] != max(SEASONS)]                        # an old cache may hold a stale copy of this season
    path = CACHE_DIR / "bbref_starts_current.parquet"
    stale = not path.exists() or _time.time() - path.stat().st_mtime > 86400
    gs = pd.concat([past, _cf("bbref_starts_current", lambda: fetch([now_year]), force_refresh=stale)], ignore_index=True)
    gs["GS"] = pd.to_numeric(gs.GS, errors="coerce"); gs["G"] = pd.to_numeric(gs.G, errors="coerce")
    tot = gs[gs.Team == "TOT"].set_index(["Player", "SEASON"])
    one = gs[gs.Team != "TOT"].drop_duplicates(["Player", "SEASON"], keep="last").set_index(["Player", "SEASON"])
    s = pd.concat([tot, one[~one.index.isin(tot.index)]])[["G", "GS"]]
    s.index = pd.MultiIndex.from_tuples([(norm_name(p), se) for p, se in s.index])
    s = s[~s.index.duplicated(keep="first")]
    return s.assign(STARTER=s.GS >= s.G / 2)


def _bench_split(season):
    """Per-game stats in games he came off the bench (NBA stats' starter/bench split), by PLAYER_ID; cached a day."""
    import time as _time
    from nba_api.stats.endpoints import LeagueDashPlayerStats
    from nba_viz_utils import CACHE_DIR, cached_fetch as _cf
    name = f"bench_split_{season}"
    path = CACHE_DIR / f"{name}.parquet"
    stale = season == max(SEASONS) and (not path.exists() or _time.time() - path.stat().st_mtime > 86400)
    b = _cf(name, lambda: LeagueDashPlayerStats(season=season, starter_bench_nullable="Bench", per_mode_detailed="PerGame",
                                                timeout=60).get_data_frames()[0], force_refresh=stale)
    return b.set_index(b["PLAYER_ID"].astype(str))[["GP", "MIN", "PTS", "REB", "AST"]]


def _played_before(season):
    """Ids of everyone who played a regular-season NBA game in the 13 seasons before `season`, the first in the data:
    veterans who sat out that season, or were abroad, would otherwise look like rookies. Fetched once.
    (NBA.com's FROM_YEAR won't do: it counts years on a roster, so Embiid and Simmons would not be rookies.)"""
    def fetch():
        from nba_api.stats.endpoints import LeagueDashPlayerStats
        parts = []
        for y in range(int(season[:4]) - 13, int(season[:4])):
            part = cached_fetch(f"players_in_{y}", lambda: LeagueDashPlayerStats(
                season=f"{y}-{(y + 1) % 100:02d}", timeout=45).get_data_frames()[0][["PLAYER_ID"]], retries=6, backoff=6)
            parts.append(part)
        return pd.concat(parts).drop_duplicates()
    from nba_viz_utils import cached_fetch
    return set(cached_fetch(f"players_before_{season}", fetch)["PLAYER_ID"].astype(str))


def _award_pool(df_master, rating_model, award):
    """One row per candidate per season, with the vote share, the season's inputs and a 'pool' flag."""
    from player_ranking import rank_players as _rank
    import contextlib, io
    df = _regular_season(df_master)
    with contextlib.redirect_stdout(io.StringIO()):
        rated = {s: _rank(rating_model, df_master, s, min_min=0, min_gp=0).assign(PID=lambda t: t.PLAYER_ID.astype(str)).groupby("PID").RATING.mean()
                 for s in SEASONS}
    d = df.sort_values("GP").drop_duplicates(["PLAYER_ID", "SEASON"], keep="last").copy()
    d["PID"] = d["PLAYER_ID"].astype(str)
    d["key"] = d["PLAYER_NAME"].map(norm_name)
    d["RATING"] = [rated[s].get(p, np.nan) for s, p in zip(d["SEASON"], d["PID"])]
    d["MINUTES_PG"] = pd.to_numeric(d["MIN"], errors="coerce")
    d["GAMES"] = pd.to_numeric(d["GP"], errors="coerce")
    d["TEAM_RANK"] = d.groupby(["SEASON", "TEAM_ABBREVIATION"])["MINUTES_PG"].rank(ascending=False, method="first")
    # games needed, as a share of the season's games so far (league max GP): 82-game seasons give 30% / 24%
    season_games = d["SEASON"].map(d.groupby("SEASON")["GAMES"].max())
    if award == "roy":
        first = d.groupby("PID")["SEASON"].min()
        d = d[(d["PID"].map(first) == d["SEASON"]) & ~d["PID"].isin(_played_before(first.min()))]
        d = d[d["SEASON"] >= "2016-17"]
        d = d[(d["MINUTES_PG"] >= 12) & (d["GAMES"] >= 0.3 * season_games.loc[d.index])]
        votes = _vote_shares("roy", range(2016, int(max(SEASONS)[:4]) + 2)).set_index(["name_key", "SEASON"]).share
    else:
        starts = _starts_table()
        found = starts.reindex(pd.MultiIndex.from_arrays([d["key"], d["SEASON"]]))
        d["STARTS"] = found["GS"].to_numpy()
        d["STARTER"] = found["STARTER"].fillna(False).astype(bool).to_numpy()
        d = d[(~d["STARTER"]) & (d["MINUTES_PG"] >= 15) & (d["GAMES"] >= 0.244 * season_games.loc[d.index])]
        d["START_SHARE"] = (d["STARTS"].fillna(0) / d["GAMES"]).clip(0, 1)     # spot starts: voters favor a true reserve
        d = d[d["SEASON"] >= "2016-17"]
        votes = _vote_shares("smoy", range(2016, int(max(SEASONS)[:4]) + 2)).set_index(["name_key", "SEASON"]).share
    d["SHARE"] = [votes.get((k, s), 0.0) for k, s in zip(d["key"], d["SEASON"])]
    return d.reset_index(drop=True)


_VOTE_STATS = {
    "roy": ["PTS", "MINUTES_PG", "TS_PCT", "USG_PCT", "RATING", "AST", "REB", "W_PCT", "GAMES"],
    # START_SHARE (Dec 18, 2026): share of his games he started. Top-3 finishers who started a third of their games
    # (Gordon 2018, Ingles 2021, Quickley 2023) all came second. Held out over 10 seasons it lifts the winner's chance
    # from 62% to 69% (same 9 of 10 first; weight -0.35). Bench-only points and minutes instead did worse (7 of 10).
    "smoy": ["PTS", "MINUTES_PG", "TS_PCT", "USG_PCT", "RATING", "AST", "REB", "W_PCT", "GAMES", "START_SHARE"],
}


def _fit_group_model(award, df_master, rating_model, penalty=None, verbose=True, title=""):
    d = _award_pool(df_master, rating_model, award)
    stats = _VOTE_STATS[award]
    X = d[stats].apply(pd.to_numeric, errors="coerce")
    Z = ((X - X.groupby(d["SEASON"]).transform("mean")) / X.groupby(d["SEASON"]).transform("std")).clip(-5, 5).fillna(0).to_numpy()
    seasons = sorted(s for s in d["SEASON"].unique() if s < max(SEASONS))
    idx = {s: np.flatnonzero((d["SEASON"] == s).to_numpy()) for s in d["SEASON"].unique()}
    sh = d["SHARE"].to_numpy()
    tgt = {s: sh[idx[s]] / max(sh[idx[s]].sum(), 1e-9) for s in seasons}
    def held(lam):
        out = {}
        for s in seasons:
            tr = [x for x in seasons if x != s]
            w = _fit_shares(Z, [idx[x] for x in tr], [tgt[x] for x in tr], lam)
            out[s] = Z[idx[s]] @ w
        return out
    if penalty is None:
        penalty = min((0.003, 0.01, 0.03, 0.1, 0.3), key=lambda l: -np.mean([tgt[s] @ np.log(_softmax(sc) + 1e-12) for s, sc in held(l).items()]))
    scores = held(penalty)
    from scipy.optimize import minimize_scalar
    def winner_loglik(t):
        return -sum(np.log(_softmax(t * scores[s])[np.argmax(sh[idx[s]])] + 1e-12) for s in seasons)
    temperature = float(minimize_scalar(winner_loglik, bounds=(0.5, 4.0), method="bounded").x)
    ranks = {s: int(np.flatnonzero(np.argsort(-scores[s]) == np.argmax(sh[idx[s]]))[0]) + 1 for s in seasons}
    top_scorer = {s: int(np.flatnonzero(np.argsort(-d["PTS"].to_numpy(float)[idx[s]]) == np.argmax(sh[idx[s]]))[0]) + 1 for s in seasons}
    w = _fit_shares(Z, [idx[s] for s in seasons], [tgt[s] for s in seasons], penalty)
    weights = pd.Series(w, index=stats).sort_values(key=np.abs, ascending=False)
    check = pd.DataFrame({"SEASON": seasons, "WINNER_RANK": [ranks[s] for s in seasons], "TOP_SCORER_RANK": [top_scorer[s] for s in seasons]})
    if verbose:
        n = len(seasons)
        print(f"\n{title} voting model: {int((sh > 0).sum())} vote-getters over {n} seasons, penalty {penalty:g}, temperature {temperature:.2f}")
        print(f"Each season predicted without seeing it: winner first {sum(r == 1 for r in ranks.values())} of {n}; "
              f"top scorer first {sum(r == 1 for r in top_scorer.values())} of {n}")
        print("What voters reward: " + ", ".join(f"{k} ({v:+.2f})" for k, v in weights.head(6).items()))
    model = AllNBAModel(weights, 0.0, penalty, seasons, check, None, award, temperature=temperature)
    model.pool = d
    return model


# The fewest games, as a share of the season, for the pool (_award_pool): someone who can't get there is out of the race.
_POOL_GAMES = {"roy": 0.3, "smoy": 0.244}


def _absence_shift(d, cur, award):
    """Games still to miss (KNOWN_ABSENCES) for each of this season's candidates, the same in spreads of a full season's
    games played (the unit the GAMES weight was fitted in), and whether he can still play enough to be in the pool.

    Only the games still to come: the ones already missed are in GAMES. Games played are not otherwise projected:
    on ten past seasons frozen at 16, 30 and 45 games that did slightly worse than GAMES as it stands, for both awards.
    """
    left = max(SEASON_GAMES - float(cur["GAMES"].max()), 0.0)
    out = cur["PLAYER_NAME"].map(KNOWN_ABSENCES).fillna(0.0).astype(float).clip(0, left)
    past = d[d["SEASON"] < max(SEASONS)].groupby("SEASON")["GAMES"]
    spread = (past.std() / past.max()).mean()
    can = (cur["GAMES"] + left - out) >= _POOL_GAMES[award] * SEASON_GAMES
    return out.to_numpy(), (out / SEASON_GAMES / spread).to_numpy(), can.to_numpy()


def _smoy_stays_bench(cur, season, team_games=None):
    """Each candidate's chance of finishing the season with fewer starts than bench games (the NBA's Sixth Man rule).

    Dec 27, 2026: Cam Spencer started 9 of Memphis's last 10, but every one of his starts came with Ty Jerome out
    (the user's read, confirmed in the play-by-play), so a last-10 projection would wrongly drop him. For each regular
    starter (his team's five most-started others) we take how often he started when that player sat, and how often he
    started when all five played; the starter's games still to miss are KNOWN_ABSENCES (the user's overrides and the
    injury report) plus his miss rate outside his current absence. Normal approximation on the remaining starts."""
    import sys
    from math import erf, sqrt
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
    from starting_fives import game_fives
    G = game_fives(season)
    ix = pd.read_parquet(Path(__file__).resolve().parent.parent / "data" / f"player_index_{season}.parquet")
    name_of = {int(i): f"{a} {b}".strip() for i, a, b in zip(ix["PERSON_ID"], ix["PLAYER_FIRST_NAME"], ix["PLAYER_LAST_NAME"])}
    absent = {norm_name(k): v for k, v in KNOWN_ABSENCES.items()}
    # past availability (the user, Dec 27: "Jerome is also injury prone"): games played in the last three seasons,
    # Basketball-Reference, blended with this season's miss rate at the weight of half a season
    hist = {}
    try:
        bb = pd.read_parquet(Path(__file__).resolve().parent.parent / "cache" / "bbref_starts.parquet")
        bb = bb[~bb["Team"].astype(str).str.match(r"^(TOT|\dTM)$")]
        past = sorted(x for x in bb["SEASON"].unique() if x < season)[-3:]
        bb = bb[bb["SEASON"].isin(past)].assign(n=lambda t: t["Player"].map(norm_name))
        g = bb.groupby(["n", "SEASON"])["G"].sum().groupby("n").agg(["sum", "count"])
        hist = {k: (1 - r["sum"] / (SEASON_GAMES * r["count"])) for k, r in g.iterrows()}
    except Exception as e:
        print(f"⚠️ Sixth Man: past availability left out ({type(e).__name__})")
    out = []
    for pid, team, gp, gs in zip(cur["PID"], cur["TEAM_ABBREVIATION"], cur["GAMES"], cur["STARTS"].fillna(0)):
        try:
            pid = int(pid)
            T = G[G["team"] == team]
            if T.empty:
                out.append(1.0); continue
            n_team = len(T)
            starts = {}
            for f in T["five"]:
                for x in f:
                    starts[x] = starts.get(x, 0) + 1
            U = [x for x in sorted(starts, key=starts.get, reverse=True) if x != pid][:5]
            mine = T[[pid in set(pl) for pl in T["played"]]]
            if mine.empty:
                out.append(1.0); continue
            started = [pid in set(f) for f in mine["five"]]
            sat = [[u not in set(pl) for u in U] for pl in mine["played"]]
            healthy = [s for s, m in zip(started, sat) if not any(m)]
            h = (sum(healthy) + 0.5) / (len(healthy) + 1)
            left = max(SEASON_GAMES - n_team, 0)
            plays = gp / max(n_team, 1)                             # his share of team games
            mean = var = 0.0
            fill_games = 0.0
            for k, u in enumerate(U):
                # only the games where u was the one regular starter out, so overlapping absences aren't counted twice
                # (Boozer sat 12, but mostly alongside Jerome); a thin sample leans toward his healthy-five rate
                when = [s for s, m in zip(started, sat) if m[k] and sum(m) == 1]
                a = (sum(when) + 2 * h) / (len(when) + 2)
                # u's miss rate, leaving out the absence he's in now (an injury streak would otherwise count twice)
                played_u = [u in set(pl) for pl in T["played"]]
                tail = 0
                for x in reversed(played_u):
                    if x: break
                    tail += 1
                before = played_u[:len(played_u) - tail] or [True]
                miss = 1 - sum(before) / len(before)
                hp = hist.get(norm_name(name_of.get(u, "")))
                if hp is not None:
                    miss = (len(before) * miss + 41 * max(hp, 0)) / (len(before) + 41)
                known = min(absent.get(norm_name(name_of.get(u, "")), tail and 0), left)
                exp_out = known + (left - known) * miss
                m = exp_out * plays
                mean += m * (a - h); var += m * a * (1 - a)
                fill_games += m
            mean += left * plays * h; var += left * plays * h * (1 - h)
            final_g = gp + left * plays
            sd = sqrt(var) + 1.5                                    # lineup changes nobody can see coming
            z = (final_g / 2 - 0.5 - (gs + mean)) / sd              # fewer starts than bench games
            out.append(0.5 * (1 + erf(z / sqrt(2))))
        except Exception:
            out.append(1.0)
    return np.array(out)


def _predict_group(voters, df_master, rating_model, season, top, title):
    d = _award_pool(df_master, rating_model, voters.award)
    cur = d[d["SEASON"] == season].copy()
    if cur.empty:
        raise ValueError(f"no candidates for {season}")
    # standardize within each season's pool, the same way the fitted model did, then keep this season's rows
    X = d[_VOTE_STATS[voters.award]].apply(pd.to_numeric, errors="coerce")
    Z = ((X - X.groupby(d["SEASON"]).transform("mean")) / X.groupby(d["SEASON"]).transform("std")).clip(-5, 5).fillna(0).to_numpy()
    rows = np.flatnonzero((d["SEASON"] == season).to_numpy())
    games = cur["GAMES"].max()                   # league max; the season in progress only (a finished one is left as it is)
    in_progress = season == max(SEASONS) and cur["SHARE"].max() == 0
    Zc = Z[rows].copy()
    if in_progress and voters.award == "smoy":
        # five games missed of 27 isn't fifteen of 82: the gap in games played counts by the share of the season gone.
        # Ten past seasons, held out, mean log loss on the winner at ~16 / 27 / 38 / 50 games: 2.65 -> 2.46,
        # 1.79 -> 1.62, 1.59 -> 1.46, 1.34 -> 1.41
        Zc[:, _VOTE_STATS["smoy"].index("GAMES")] *= min(float(games), SEASON_GAMES) / SEASON_GAMES
    score = Zc @ voters.weights.reindex(_VOTE_STATS[voters.award]).to_numpy()
    early = _early(voters.award, games) if in_progress else 1.0
    missing = np.zeros(len(cur))
    if in_progress and KNOWN_ABSENCES:
        missing, shift, can = _absence_shift(d, cur, voters.award)
        score = np.where(can, score - voters.weights["GAMES"] * shift, -np.inf)
    chance = _softmax(early * voters.temperature * score)
    stay = np.ones(len(cur))
    if in_progress and voters.award == "smoy":
        try:                                       # a player who'll end up starting half his games can't win it
            stay = _smoy_stays_bench(cur, season)
            chance = chance * stay
            chance = chance / chance.sum()
        except Exception as e:
            print(f"⚠️ Sixth Man: starts projection left out ({type(e).__name__}: {e})")
    out = pd.DataFrame({"Player": cur["PLAYER_NAME"].to_numpy(), "TEAM": cur["TEAM_ABBREVIATION"].to_numpy(),
                        "GP": cur["GAMES"].astype(int).to_numpy(), "MIN": cur["MINUTES_PG"].round(1).to_numpy(),
                        "PTS": cur["PTS"].round(1).to_numpy(), "REB": cur["REB"].round(1).to_numpy(),
                        "AST": cur["AST"].round(1).to_numpy(), "STL": cur["STL"].round(1).to_numpy(),
                        "BLK": cur["BLK"].round(1).to_numpy(), "TS_PCT": cur["TS_PCT"].round(3).to_numpy(),
                        "RATING": cur["RATING"].round(2).to_numpy(), "TEAM_W_PCT": cur["W_PCT"].round(3).to_numpy(),
                        "WIN_PCT": (chance * 100).round(1), "_WIN": chance})
    if in_progress:                               # games still to miss
        out.insert(out.columns.get_loc("GP") + 1, "OUT", missing.astype(int))
    if voters.award == "smoy":                    # how much of his season came off the bench
        out.insert(out.columns.get_loc("GP") + 1, "STARTS", cur["STARTS"].fillna(0).astype(int).to_numpy())
        if in_progress:
            out["STAYS_BENCH"] = stay.round(3)
        try:
            bench = _bench_split(season).reindex(cur["PID"].to_numpy())
            out["BENCH_GP"] = bench["GP"].fillna(0).astype(int).to_numpy()
            out["BENCH_MIN"] = bench["MIN"].round(1).to_numpy()
            out["BENCH_PTS"] = bench["PTS"].round(1).to_numpy()
        except Exception as e:
            print(f"⚠️ bench split not available ({type(e).__name__})")
    if cur["SHARE"].max() > 0:
        out["ACTUAL_SHARE"] = cur["SHARE"].to_numpy()
    out = out.sort_values("_WIN", ascending=False).drop(columns="_WIN").reset_index(drop=True)    # unrounded
    out.insert(0, "RANK", np.arange(1, len(out) + 1))
    out.attrs.update(season=season, title=title)
    return out.head(top) if top else out


def fit_roy_model(df_master, rating_model, penalty=None, verbose=True):
    """Rookie of the Year voting model: the first-year players who got real minutes, trained on each season's vote shares."""
    return _fit_group_model("roy", df_master, rating_model, penalty, verbose, "Rookie of the Year")


def predict_roy(voters, df_master, rating_model, season="2026-27", top=10):
    """Each rookie's percentage chance of winning Rookie of the Year, for a season (WIN_PCT adds up to 100 over the pool). KNOWN_ABSENCES count as games missed (OUT)."""
    return _predict_group(voters, df_master, rating_model, season, top, "Rookie of the Year")


# ---------------------------------------------------------------- All-Rookie
# Voters: a logistic model of who makes either team, on the Rookie of the Year pool and inputs (_VOTE_STATS["roy"],
# standardized within each season), each season predicted without seeing it. Chances come from simulating the vote
# (_simulate_teams), like All-NBA, but with no 65-game rule: All-Rookie doesn't have one.
# Held out, 2016-17 to 2025-26: 86 of 99 picks right and 47 of 50 First Team, against 76 for the ten top scorers and
# 75 for the most minutes (TEAM_NOISE 1.25 was about the best noise here too).

ROOKIE_TEAM_NAMES = DEFENSE_TEAM_NAMES
ALLROOKIE_PENALTIES = (0.1, 0.3, 1.0, 3.0, 10.0)


def _allrookie_frame(df_master, rating_model):
    d = _award_pool(df_master, rating_model, "roy")
    picks = _allrookie_selections().set_index(["name_key", "SEASON"])["weight"]
    d["PICK"] = [int(picks.get((k, s), 0)) for k, s in zip(d["key"], d["SEASON"])]
    stats = _VOTE_STATS["roy"]
    X = d[stats].apply(pd.to_numeric, errors="coerce")
    Z = ((X - X.groupby(d["SEASON"]).transform("mean")) / X.groupby(d["SEASON"]).transform("std")).clip(-5, 5).fillna(0)
    return d, Z


def fit_allrookie_model(df_master, rating_model, penalty=None, verbose=True):
    """All-Rookie voting model: who makes either team, from the Rookie of the Year inputs. .check is the season-by-season
    test, with the projection made the way predict_allrookie makes it (simulated vote, _project_teams)."""
    d, Zf = _allrookie_frame(df_master, rating_model)
    stats, Z = list(Zf.columns), Zf.to_numpy(float)
    seasons = sorted(s for s in d["SEASON"].unique() if s < max(SEASONS))
    known = d["SEASON"].isin(seasons).to_numpy()
    y = (d["PICK"] > 0).to_numpy()

    def held_out(C):
        sc = np.full(len(d), np.nan)
        for s in seasons:
            t = (d["SEASON"] == s).to_numpy()
            sc[t] = LogisticRegression(C=C, max_iter=5000).fit(Z[known & ~t], y[known & ~t]).decision_function(Z[t])
        return sc

    if penalty is None:
        def loss(C):
            p = (1 / (1 + np.exp(-held_out(C)[known]))).clip(1e-6, 1 - 1e-6)
            return float(-(np.where(y[known], np.log(p), np.log(1 - p))).mean())
        penalty = min(ALLROOKIE_PENALTIES, key=loss)
    score = held_out(penalty)
    real_of = {2: "1st", 1: "2nd", 0: ""}
    rows, missed = [], []
    for s in seasons:
        here = d[d["SEASON"] == s]
        sc = score[(d["SEASON"] == s).to_numpy()]
        teams = _simulate_teams(here, sc, ROOKIE_TEAM_NAMES, sims=4000)
        team, _ = _project_teams(teams, pd.Series(True, index=here.index), ROOKIE_TEAM_NAMES)
        real = here["PICK"].map(real_of)
        hit = (team != "") & (real != "")
        actual = set(real[real != ""].index)
        rows.append({"SEASON": s, "RIGHT_OF_10": int(hit.sum()), "FIRST_TEAM_OF_5": int(((team == "1st") & (real == "1st")).sum()),
                     "SAME_TEAM": int(((team == real) & hit).sum()),
                     "BY_POINTS": len(set(here.nlargest(10, "PTS").index) & actual),
                     "BY_MINUTES": len(set(here.nlargest(10, "MINUTES_PG").index) & actual)})
        chance = teams.sum(axis=1)
        for idx in ((team != "") ^ (real != "")).pipe(lambda w: w[w]).index:
            missed.append({"SEASON": s, "Player": here.at[idx, "PLAYER_NAME"], "PROJECTED": team[idx], "ACTUAL": real[idx],
                           "CHANCE": float(chance[idx]), "GP": int(here.at[idx, "GAMES"])})
    check = pd.DataFrame(rows)
    fit = LogisticRegression(C=penalty, max_iter=5000).fit(Z[known], y[known])
    weights = pd.Series(fit.coef_[0], index=stats).sort_values(key=np.abs, ascending=False)
    if verbose:
        print(f"\nAll-Rookie voting model: {int(y[known].sum())} selections over {len(seasons)} seasons, penalty C={penalty:g}")
        print(f"Each season predicted without seeing it: {check['RIGHT_OF_10'].sum()} of {10 * len(seasons)} spots right, "
              f"first team {check['FIRST_TEAM_OF_5'].sum()} of {5 * len(seasons)}")
        print(f"  for comparison, the ten top scorers get {check['BY_POINTS'].sum()}, the most minutes {check['BY_MINUTES'].sum()}")
        print("What voters reward: " + ", ".join(f"{k} ({v:+.2f})" for k, v in weights.head(6).items()))
    return AllNBAModel(weights, float(fit.intercept_[0]), penalty, seasons, check, pd.DataFrame(missed), "rookie")


def predict_allrookie(voters, df_master, rating_model, season="2026-27", top=20):
    """Each rookie's chance of an All-Rookie team, best first, with the projected teams.

    CHANCE      probability of making either team, from simulated votes that always fill ten spots (TEAM_NOISE)
    CHANCE_1ST, CHANCE_2ND   the same for each team; they add up to CHANCE, and each team's to 5
    PROJECTED   1st / 2nd: the likeliest ten, each on the team he is likeliest to make (_project_teams)
    KNOWN_ABSENCES count as games missed, as in predict_roy. A season in progress is softened by _early("rookie")."""
    d, Zf = _allrookie_frame(df_master, rating_model)
    here = (d["SEASON"] == season).to_numpy()
    if not here.any():
        raise ValueError(f"no rookies for {season}")
    cur = d[here]
    score = Zf[here].to_numpy(float) @ voters.weights.reindex(Zf.columns).to_numpy() + voters.intercept
    in_progress = season == max(SEASONS) and cur["SHARE"].max() == 0
    if in_progress and KNOWN_ABSENCES:
        _, shift, can = _absence_shift(d, cur, "roy")
        score = np.where(can, score - voters.weights["GAMES"] * shift, -np.inf)
    if in_progress:                              # a rookie's first weeks say less about his season (EARLY_FLATTEN)
        score = score * _early("rookie", cur["GAMES"].max())
    teams = _simulate_teams(cur, score, ROOKIE_TEAM_NAMES)
    projected, points = _project_teams(teams, pd.Series(np.isfinite(score), index=cur.index), ROOKIE_TEAM_NAMES)
    out = pd.DataFrame({"Player": cur["PLAYER_NAME"], "TEAM": cur["TEAM_ABBREVIATION"], "GP": cur["GAMES"].astype(int),
                        "MIN": cur["MINUTES_PG"].round(1), "PTS": cur["PTS"].round(1), "REB": cur["REB"].round(1),
                        "AST": cur["AST"].round(1), "TS_PCT": cur["TS_PCT"].round(3), "RATING": cur["RATING"].round(2),
                        "CHANCE": teams.sum(axis=1), "CHANCE_1ST": teams["1st"], "CHANCE_2ND": teams["2nd"],
                        "PROJECTED": projected, "_POINTS": points})
    out = out.sort_values("CHANCE", ascending=False).drop(columns="_POINTS").reset_index(drop=True)
    out.insert(0, "RANK", np.arange(1, len(out) + 1))
    out.attrs.update(season=season, title="All-Rookie")
    return out.head(top) if top else out


def deserving_allrookie(df_master, rating_model, bpm_model=None, season="2026-27", spots=10):
    """Who has earned the All-Rookie teams: the Rookie of the Year deserving list (wins added), top five First Team,
    next five Second. DESERVES is "1st", "2nd" or ""."""
    d = deserving_roy(df_master, rating_model, bpm_model, season, top=1000, market=False).sort_values("RANK").reset_index(drop=True)
    d["DESERVES"] = np.where(d["RANK"] <= 5, "1st", np.where(d["RANK"] <= spots, "2nd", ""))
    return d


def fit_smoy_model(df_master, rating_model, penalty=None, verbose=True):
    """Sixth Man of the Year voting model: bench players (not starters), trained on each season's vote shares."""
    return _fit_group_model("smoy", df_master, rating_model, penalty, verbose, "Sixth Man of the Year")


def predict_smoy(voters, df_master, rating_model, season="2026-27", top=10):
    """Each bench player's percentage chance of winning Sixth Man of the Year, for a season (WIN_PCT adds up to 100). KNOWN_ABSENCES count as games missed (OUT)."""
    return _predict_group(voters, df_master, rating_model, season, top, "Sixth Man of the Year")


# ---------------------------------------------------------------- Defensive Player of the Year
# Voters, like MVP: each season's vote shares as a softmax over the pool, weights fitted on every other season.
# Inputs are the All-Defensive stats (DEFENSE_STATS, PRIOR = past DPOY votes) plus two facts about him:
# PRIOR_DEF (All-Defensive selections, last three seasons) and IS_BIG (Basketball-Reference lists him at center).

DPOY_EXTRA = {"PRIOR_DEF": "past All-Defensive teams", "IS_BIG": "a center"}
LABELS.update(DPOY_EXTRA, BBR_DWS="defensive win shares")


def _dpoy_label(k):
    return "past DPOY votes" if k == "PRIOR" else LABELS[k]


def _dpoy_frame(df_master, rating_model):
    pool, Z = _voter_table(df_master, rating_model, "dpoy")
    votes = _dpoy_votes().set_index(["name_key", "yr"])
    pool["SHARE"] = [votes["share"].get(k, 0.0) for k in zip(pool["name_key"], pool["yr"])]
    pool["FINISH"] = [votes["finish"].get(k, np.nan) for k in zip(pool["name_key"], pool["yr"])]
    pool["ELIGIBLE"] = _can_reach(pool)
    picks = {k: g for k, g in _alldefense_selections().groupby("name_key")}
    pool["PRIOR_DEF"] = [0 if picks.get(k) is None else picks[k].loc[(picks[k]["yr"] < y) & (picks[k]["yr"] >= y - 3), "weight"].sum()
                         for k, y in zip(pool["name_key"], pool["yr"])]
    pool["IS_BIG"] = pool["BBR_POS"].astype(str).str.contains("C").astype(float) if "BBR_POS" in pool else 0.0
    for c in DPOY_EXTRA:
        g = pool.groupby("SEASON")[c]
        Z[c] = ((pool[c] - g.transform("mean")) / g.transform("std").replace(0, np.nan)).clip(-5, 5).fillna(0)
    return pool, Z


def fit_dpoy_model(df_master, rating_model, penalty=None, verbose=True):
    """Defensive Player of the Year voting model, trained on every vote-getter's share since 2015-16, tested a season at a time.

    Yardsticks: the most blocks, the best defensive impact rating (D_RATING), the most defensive win shares."""
    from scipy.optimize import minimize_scalar
    pool, Z = _dpoy_frame(df_master, rating_model)
    stats = list(Z.columns)
    known = pool["DECIDED"].to_numpy() & pool["ELIGIBLE"].to_numpy()
    seasons = sorted(pool.loc[pool["DECIDED"], "SEASON"].unique())
    rows_of = {s: np.flatnonzero(known & (pool["SEASON"] == s).to_numpy()) for s in seasons}
    X, share = Z.to_numpy(float), pool["SHARE"].to_numpy(float)
    target = {s: share[ix] / share[ix].sum() for s, ix in rows_of.items()}

    def held_out(lam):
        return {s: X[rows_of[s]] @ _fit_shares(X, [rows_of[x] for x in seasons if x != s], [target[x] for x in seasons if x != s], lam)
                for s in seasons}
    if penalty is None:
        loss = {lam: -np.mean([target[s] @ np.log(_softmax(sc) + 1e-12) for s, sc in held_out(lam).items()]) for lam in MVP_PENALTIES}
        penalty = min(loss, key=loss.get)
    scores = held_out(penalty)
    temperature = float(minimize_scalar(lambda t: -sum(np.log(_softmax(t * scores[s])[np.argmax(share[rows_of[s]])] + 1e-12) for s in seasons),
                                        bounds=(0.5, 4.0), method="bounded").x)
    rows = []
    for s in seasons:
        ix = rows_of[s]
        here, sc = pool.iloc[ix], scores[s]
        order, win = np.argsort(-sc), int(np.argmax(share[ix]))
        def best(col):
            v = pd.to_numeric(here[col], errors="coerce").to_numpy(float)
            return "" if np.isnan(v).all() else here["PLAYER_NAME"].iloc[int(np.nanargmax(v))]   # a stat missing that season
        rows.append({"SEASON": s, "WINNER": here["PLAYER_NAME"].iloc[win], "PICKED": here["PLAYER_NAME"].iloc[order[0]],
                     "WINNER_RANK": int(np.flatnonzero(order == win)[0]) + 1, "WIN_CHANCE": float(_softmax(temperature * sc)[win]),
                     "TOP3_OF_3": len(set(order[:3]) & set(np.argsort(-share[ix])[:3])),
                     "MOST_BLOCKS": best("BLK"), "BEST_D_RATING": best("D_RATING"), "MOST_DEF_WS": best("BBR_DWS")})
    check = pd.DataFrame(rows)
    w = pd.Series(_fit_shares(X, list(rows_of.values()), list(target.values()), penalty), index=stats).sort_values(key=np.abs, ascending=False)
    if verbose:
        n = len(seasons)
        hits = lambda c: int((check[c] == check["WINNER"]).sum())
        print(f"\nDPOY voting model: {int((share[known] > 0).sum())} vote-getters over {n} seasons, penalty {penalty:g}, temperature {temperature:.2f}")
        print(f"Each season predicted without seeing it: winner picked {hits('PICKED')} of {n}, in the top three "
              f"{int((check['WINNER_RANK'] <= 3).sum())} of {n}, real top three found {check['TOP3_OF_3'].sum()} of {3 * n}")
        print(f"  for comparison, the most blocks picks the winner {hits('MOST_BLOCKS')}, the best defensive rating "
              f"{hits('BEST_D_RATING')}, the most defensive win shares {hits('MOST_DEF_WS')}")
        print("What voters reward most: " + ", ".join(f"{_dpoy_label(k)} ({v:+.2f})" for k, v in w.head(6).items()))
    return AllNBAModel(w, 0.0, penalty, seasons, check, None, "dpoy", temperature=temperature)


def predict_dpoy(voters, df_master, rating_model, season="2026-27", top=15):
    """Each eligible player's chance of Defensive Player of the Year (and expected share of the vote), like predict_mvp.

    Early in a season the defensive stats are pulled toward last season (as for All-Defensive) and games are
    projected to the end; the chances still don't know how much can change."""
    pool, Z = _dpoy_frame(df_master, rating_model)
    here = (pool["SEASON"] == season).to_numpy()
    if not here.any():
        raise ValueError(f"no rotation players for {season}")
    d_rank = pool.loc[here, "D_RATING"].rank(ascending=False).astype(int)
    keep = here & pool["ELIGIBLE"].to_numpy()
    pool, Z = pool[keep], Z[keep]
    pull = Z[voters.weights.index] * voters.weights
    score = pull.sum(axis=1).to_numpy()
    reasons = lambda row, sign: ", ".join(_dpoy_label(k) for k, v in (row * sign).nlargest(2).items() if v > 0.15)
    out = pd.DataFrame({
        "Player": pool["PLAYER_NAME"], "TEAM": pool["TEAM_ABBREVIATION"], "GP": pool["GP"].astype(int), "MIN": pool["MIN"],
        "STL": pool["STL"], "BLK": pool["BLK"], "DEF_RIM_FG_PCT": pool["DEF_RIM_FG_PCT"], "DEF_RATING": pool["DEF_RATING"],
        "WIN_CHANCE": _win_chances(_sharpness(voters, pool) * score, pool["REACH_65"].to_numpy(float)),
        "SHARE_OF_POINTS": _softmax(score), "REACH_65": pool["REACH_65"].to_numpy(float),
        "D_RATING_RANK": d_rank.reindex(pool.index),
        "WHY": [reasons(r, 1) for _, r in pull.iterrows()], "WHY_NOT": [reasons(r, -1) for _, r in pull.iterrows()],
    }, index=pool.index)
    if pool["DECIDED"].any():
        out["ACTUAL_SHARE"], out["FINISH"] = pool["SHARE"], pool["FINISH"]
    out = out.sort_values("WIN_CHANCE", ascending=False).reset_index(drop=True)
    out.insert(0, "RANK", np.arange(1, len(out) + 1))
    out.insert(out.columns.get_loc("WIN_CHANCE") + 1, "WIN_PCT", (out["WIN_CHANCE"] * 100).round(1))
    out.attrs.update(season=season, n=len(out))
    return out.head(top) if top else out


def _defense_added(df_master, rating_model, bpm_model, season, min_min=None):
    """Rotation players' defensive value so far by the two models: LEBRON_DW / BPM_DW (defensive rating x minutes, in wins
    over an average defender), LEBRON_D / BPM_D (per 100 possessions), DVALUE and D_PER_POSS (their averages)."""
    from player_ranking import fit_rating_model
    if bpm_model is None:
        bpm_model = fit_rating_model(df_master, target="bpm", verbose=False)
    d = _regular_season(df_master)
    d = d[d["SEASON"] == season].sort_values("GP").drop_duplicates("PLAYER_ID", keep="last").set_index("PLAYER_ID")
    d = d[d["MIN"] >= (POOL_MIN if min_min is None else min_min)].copy()
    for name, m in (("LEBRON", rating_model), ("BPM", bpm_model)):
        r = rank_players(m, df_master, season, min_min=0, min_gp=0).drop_duplicates("PLAYER_ID").set_index("PLAYER_ID")
        per_point = m.war[0]
        d[f"{name}_D"] = r["D_RATING"].reindex(d.index)
        d[f"{name}_DW"] = (per_point * r["D_RATING"] * r["MIN"] * r["GP"]).reindex(d.index)
    d = d.dropna(subset=["LEBRON_DW", "BPM_DW"])
    d["DVALUE"] = (d["LEBRON_DW"] + d["BPM_DW"]) / 2
    d["D_PER_POSS"] = (d["LEBRON_D"] + d["BPM_D"]) / 2
    return d


# Defense for "who deserves it", three categories weighted equally (each the mean of its z-scores within the season):
#   ADVANCED   our defensive rating (LEBRON-based), defensive BPM, defensive win shares per 48
#   DEFENDED   opponents' FG% below their usual with him the closest defender (shrunk by attempts), FG% allowed at the
#              rim below the league's (shrunk by rim attempts)
#   ACTIVITY   contests, deflections, charges drawn, per 36
# Tested against team defense (each team's players' scores from LAST season, at this season's minutes, 300 team-seasons):
# advanced predicts it best (r 0.59), defended FG% next (0.42), activity 0.21. On/off is left out: it repeats year to
# year at only 0.29 and predicts team defense at 0.13, mostly lineup noise in a single season. Equal weights are a
# choice, not what the test fits (it puts most on advanced): All-Defensive is about stopping people, and the advanced
# stats alone put defensive rebounders first (Jokic: 1st in 2022-23 by them, 19th here).
DEFENSE_CATEGORIES = {"ADVANCED": ["D_LEBRON", "BBR_DBPM", "DWS48"], "DEFENDED": ["DEFENDED", "RIM"],
                      "ACTIVITY": ["CONTEST36", "DEFLECT36", "CHARGE36"]}
# A fourth category:
#   ASSIGNMENT  who he guarded: assignment difficulty and time on opponents' top-two scorers (matchups.py, 2017-18 on;
#               earlier seasons average the other three).
# All-Defensive measures it within position (by_position includes it, as deserving_alldefense does; see below).
# DPOY counts it league-wide, every position (DPOY_ASSIGNMENT). In the same team test, on 2018-19 to 2025-26 (240
# team-seasons, each season predicted by a fit without it), adding it league-wide to the three raised r from 0.567 to
# 0.588 and improved 6 of 8 seasons. Fitted weight: about half the advanced category's. Points held below the matchups'
# usual (PTS_VS_EXP) added nothing on top of the three (r 0.572), so it stays out. A modest gain: the 90% band on the
# error reduction just touches zero (it clears zero, 7 of 8 seasons, against the three without our own rating, which
# already uses the matchup columns). It costs the centers: their assignments are easy by scheme.
ASSIGNMENT_CATEGORY = {"ASSIGNMENT": ["MU_DIFFICULTY_PER_100", "MU_TOP_SHARE_PCT"]}
DPOY_ASSIGNMENT = True                           # False: DPOY on the three, as before
# False: centers average the other three for DPOY too, as All-Defensive does. Tested and kept on: league-wide it's
# mostly one discount on all centers (their ranks among centers barely move), and it matches better both ways:
# team defense r 0.588 counted vs 0.579 without; past vote top-5 finishers in our top ten 38 of 45 vs 34. Without,
# past winners rank higher (Jackson Jr. 4th not 10th, Wembanyama 1st not 3rd), which is the voters' lean, not the test.
DPOY_ASSIGNMENT_CENTERS = True
DPOY_ASSIGNMENT_CENTER_WEIGHT = 0.5              # a center's ASSIGNMENT weight in DPOY (the other three: 1). Dec 28, 2026 (user):
# 1.0 had Ausar Thompson over Wembanyama by 0.01. Backtest 2017-18 to 2025-26, weight 1 / 0.5 / 0: vote top-5 in our top ten
# 38 / 36 / 34 of 45; winner matched 3 / 4 / 4 of 9; median winner rank 4 / 4 / 2; rank-vs-vote corr -.390 / -.413 / -.417.
# Half keeps most of the perimeter stoppers and gets the winner as often as dropping it.
# Guards and forwards only. A center's assignment is mostly his scheme: teams put their rim protector on the weakest
# scorer so he can roam, and the matchup data credits only the man he's nominally on (Clingan, Wembanyama: near the
# bottom). Centers average the other three. All-Defensive picks 2016-17 to 2025-26: 68 of 100 (every position: 65).
ASSIGNMENT_POSITIONS = ("G", "F")
DEFENDED_SHRINK, RIM_SHRINK = 300, 200          # attempts at which his own number counts half (the rest: average)
FULL_SEASON_MINUTES = 2000                       # DVALUE = DSCORE x minutes / this
ALLDEFENSE_BY_POSITION = ("DEFENDED", "ACTIVITY", "ASSIGNMENT")  # deserving_alldefense compares these within G / F / C


def _categories(by_position=()):
    """The defensive categories in use: the three, plus ASSIGNMENT when it's measured within position or, for DPOY
    (no ASSIGNMENT in by_position), league-wide when DPOY_ASSIGNMENT is on."""
    use = "ASSIGNMENT" in by_position or DPOY_ASSIGNMENT
    return {**DEFENSE_CATEGORIES, **(ASSIGNMENT_CATEGORY if use else {})}


def _position_group(pos):
    """Basketball-Reference position -> G, F or C by its first listing (PG-SG and SG -> G, C-PF -> C, SF-PF -> F)."""
    p = str(pos)
    return "C" if p.startswith("C") else "G" if p.startswith(("PG", "SG")) else "F"


def defense_categories(df_master, rating_model, season, by_position=(), prior_games=None):
    """Every rotation player's defensive category scores for a season and their average DSCORE (see DEFENSE_CATEGORIES;
    four when by_position includes ASSIGNMENT).

    Standard deviations from the season's rotation players (15+ minutes a game, 30% of the most games played):
    0 is an average rotation defender, +1 is about the top sixth. Indexed by PLAYER_ID. by_position: categories
    measured against his own position group instead (guards against guards): a guard defends few rim shots and
    contests fewer, which says where he plays, not how well. POS is the group.

    The season in progress is blended with last season's scores (prior_games, default EARLY_PRIOR_GAMES: at 20 games
    this season counts 20 against last season's 25), as the All-Defensive vote model does: 20 games of defended FG%
    are noise (a full season repeats at only 0.47), and z-scoring stretches the noise back out. A player with no last
    season is pulled toward average. Finished seasons are their own numbers. CURRENT_WEIGHT shows this season's share."""
    r = _regular_season(df_master)
    r = r[r["SEASON"] == season].sort_values("GP").drop_duplicates("PLAYER_ID", keep="last").copy()
    r.index = r["PLAYER_ID"].astype(int).to_numpy()
    num = lambda c: pd.to_numeric(r[c], errors="coerce") if c in r else pd.Series(np.nan, index=r.index)
    rated = rank_players(rating_model, df_master, season, min_min=0, min_gp=0)
    r["D_LEBRON"] = rated.assign(PID=rated["PLAYER_ID"].astype(int)).groupby("PID")["D_RATING"].mean().reindex(r.index)
    r["MINUTES"] = num("MIN") * num("GP")
    r["DWS48"] = num("BBR_DWS") / r["MINUTES"].replace(0, np.nan) * 48
    for name, col in (("CONTEST36", "CONTESTED_SHOTS"), ("DEFLECT36", "DEFLECTIONS"), ("CHARGE36", "CHARGES_DRAWN")):
        r[name] = num(col) / num("MIN").replace(0, np.nan) * 36
    dfga, rfga = num("D_FGA") * num("GP"), num("DEF_RIM_FGA") * num("GP")
    league_rim = (num("DEF_RIM_FG_PCT") * rfga).sum() / rfga.sum()
    r["DEFENDED"] = -num("PCT_PLUSMINUS") * dfga / (dfga + DEFENDED_SHRINK)
    r["RIM"] = -(num("DEF_RIM_FG_PCT") - league_rim) * 100 * rfga / (rfga + RIM_SHRINK)
    cats = _categories(by_position)
    for c in ASSIGNMENT_CATEGORY["ASSIGNMENT"]:
        r[c] = num(c)
    ref = r[(num("MIN") >= 15) & (num("GP") >= POOL_GP_SHARE * num("GP").max())]
    for cols in cats.values():
        for c in cols:
            r["Z_" + c] = ((r[c] - ref[c].mean()) / ref[c].std()).clip(-3, 3)
    for cat, cols in cats.items():
        r[cat] = r[["Z_" + c for c in cols]].mean(axis=1)
    r["POS"] = r["BBR_POS"].map(_position_group) if "BBR_POS" in r else "F"
    inref = r.index.isin(ref.index)
    for cat in by_position:
        g = r.loc[inref].groupby("POS")[cat]
        r[cat] = ((r[cat] - r["POS"].map(g.mean())) / r["POS"].map(g.std())).clip(-3, 3)
    if "ASSIGNMENT" in by_position or not DPOY_ASSIGNMENT_CENTERS:
        r.loc[~r["POS"].isin(ASSIGNMENT_POSITIONS), "ASSIGNMENT"] = np.nan   # skipped in DSCORE: the other three
    r["CURRENT_WEIGHT"] = 1.0
    every = sorted(_regular_season(df_master)["SEASON"].unique())
    k = EARLY_PRIOR_GAMES if prior_games is None else prior_games
    if season == every[-1] and k and every.index(season) > 0:
        before = defense_categories(df_master, rating_model, every[every.index(season) - 1], by_position, prior_games=0)
        before = before[before["MINUTES"] >= 500]
        gp = pd.to_numeric(r["GP"], errors="coerce").fillna(0)
        r["CURRENT_WEIGHT"] = gp / (gp + k)
        for cat in cats:
            r[cat] = r["CURRENT_WEIGHT"] * r[cat] + (1 - r["CURRENT_WEIGHT"]) * before[cat].reindex(r.index).fillna(0.0)
    w = pd.DataFrame(1.0, index=r.index, columns=list(cats))   # a category with no data that season (pre-2017 ASSIGNMENT) is skipped
    if "ASSIGNMENT" in w and "ASSIGNMENT" not in by_position and DPOY_ASSIGNMENT_CENTERS:
        w.loc[~r["POS"].isin(ASSIGNMENT_POSITIONS), "ASSIGNMENT"] = DPOY_ASSIGNMENT_CENTER_WEIGHT
    w = w.where(r[list(cats)].notna(), 0.0)
    r["DSCORE"] = (r[list(cats)].fillna(0.0) * w).sum(axis=1) / w.sum(axis=1).replace(0.0, np.nan)
    r["DVALUE_C"] = r["DSCORE"] * r["MINUTES"] / FULL_SEASON_MINUTES
    return r[list(cats) + ["DSCORE", "DVALUE_C", "MINUTES", "POS", "CURRENT_WEIGHT"]]


def deserving_dpoy(df_master, rating_model, bpm_model=None, season="2026-27", top=10, voters=None, by="value", measure="categories",
                   by_position=(), market=True):
    """Who has earned Defensive Player of the Year: the most defensive value so far, among players who can reach 65 games.

    by="value": DVALUE, defensive wins added (defensive rating x minutes, the two models averaged).
    by="per_possession": D_PER_POSS among players with MVP_MIN_SHARE of their team's minutes.
    AGREE counts how many of three have him first: our two defensive ratings and Basketball-Reference's defensive
    win shares (by="value") or defensive BPM (by="per_possession"). No reputation, no team defense for its own sake.

    measure="categories" (default): the three DEFENSE_CATEGORIES plus ASSIGNMENT league-wide (DPOY_ASSIGNMENT; from
    2017-18) weighted equally (defense_categories). by="value":
    DVALUE = DSCORE x minutes / 2,000, so playing more counts; by="per_possession": DSCORE. AGREE then counts how many of
    the categories have him first (All-Defensive: top ten). measure="rating": the defensive half of the two
    ratings only, as above; it leans on defensive rebounds and steals (Jokic first for 2022-24).

    The categories see rim protection better than perimeter stoppers; ASSIGNMENT (who he guarded) narrows that gap.
    measure="rating" doesn't know who he guarded. For a finished
    season VOTE_FINISH / VOTE_SHARE are the real voting; this season, with voters (fit_dpoy_model), WIN_CHANCE.
    """
    if by not in ("value", "per_possession"):
        raise ValueError('by must be "value" or "per_possession"')
    if measure not in ("categories", "rating"):
        raise ValueError('measure must be "categories" or "rating"')
    d = _defense_added(df_master, rating_model, bpm_model, season, min_min=DEFENSE_POOL_MIN)
    cats = defense_categories(df_master, rating_model, season, by_position)
    cats.index = cats.index.astype(str) if d.index.dtype == object else cats.index      # the master keeps ids as text
    d = d.join(cats.drop(columns="MINUTES"), how="left")
    current = season == _regular_season(df_master)["SEASON"].max()
    d["TEAM_GAMES"] = d.groupby("TEAM_ABBREVIATION")["GP"].transform("max")
    d["SEASON"] = season
    d["OUT"] = d["PLAYER_NAME"].map(KNOWN_ABSENCES).fillna(0).astype(float) if current else 0.0
    d = d[_can_reach(d)].copy()
    if by == "per_possession":
        d = d[d["MIN"] * d["GP"] >= MVP_MIN_SHARE * 48 * d["TEAM_GAMES"]].copy()
    cat_names = list(_categories(by_position))
    if measure == "categories":
        share = d["MIN"] * d["GP"] / FULL_SEASON_MINUTES if by == "value" else 1.0
        for cat in cat_names:
            d[f"{cat}_V"] = d[cat] * share
        key = "DVALUE_C" if by == "value" else "DSCORE"
        ranks = {f"{cat}_RANK": f"{cat}_V" for cat in cat_names}
    elif by == "value":
        key, ranks = "DVALUE", {"LEBRON_RANK": "LEBRON_DW", "BPM_RANK": "BPM_DW", "DWS_RANK": "BBR_DWS"}
    else:
        key, ranks = "D_PER_POSS", {"LEBRON_RANK": "LEBRON_D", "BPM_RANK": "BPM_D", "BBR_DBPM_RANK": "BBR_DBPM"}
    d = d.dropna(subset=[key])
    for rank, col in ranks.items():
        d[rank] = pd.to_numeric(d[col], errors="coerce").rank(ascending=False, method="min").astype("Int64")
    d["AGREE"] = (d[list(ranks)] == 1).fillna(False).sum(axis=1)
    d["RANK"] = d[key].rank(ascending=False, method="first").astype(int)
    d["FROM_1"] = d[key] - d[key].max()
    out = pd.DataFrame({"RANK": d["RANK"], "Player": d["PLAYER_NAME"], "TEAM": d["TEAM_ABBREVIATION"], "GP": d["GP"].astype(int),
                        "POS": d.get("POS"), "MIN": d["MIN"], "STL": d["STL"], "BLK": d["BLK"], "DREB": d.get("DREB"),
                        "RIM_FGA": d.get("DEF_RIM_FGA"), "RIM_FG_PCT": d.get("DEF_RIM_FG_PCT"),
                        **({cat: d[cat].round(2) for cat in cat_names} if measure == "categories" else {}),
                        **({"DSCORE": d["DSCORE"].round(2), "DVALUE": d["DVALUE_C"].round(2)} if measure == "categories" else
                           {"DVALUE": d["DVALUE"].round(2), "D_PER_POSS": d["D_PER_POSS"].round(2)}),
                        "FROM_1": d["FROM_1"].round(2), **{c: d[c] for c in ranks}, "AGREE": d["AGREE"]})
    if not current:
        votes = _dpoy_votes()
        votes = votes[votes["yr"] == int(season[:4])].set_index("name_key")
        k = out["Player"].map(norm_name)
        out["VOTE_FINISH"] = k.map(votes["finish"]).astype("Int64")
        out["VOTE_SHARE"] = k.map(votes["share"]).fillna(0.0).round(3)
    elif voters is not None:
        p = predict_dpoy(voters, df_master, rating_model, season, top=None).set_index("Player")
        out["WIN_CHANCE"] = out["Player"].map(p["WIN_CHANCE"]).fillna(0.0).round(3)
    full, out = out, out[out["RANK"] <= top].sort_values("RANK").reset_index(drop=True)
    out = _market(full, out, "dpoy", current and market)
    out.attrs.update(season=season, by=by, measure=measure, key={"DVALUE_C": "DVALUE"}.get(key, key))
    return out


def dpoy_history(df_master, rating_model, bpm_model=None, seasons=None, by="value", measure="categories"):
    """Every finished season: the Defensive Player of the Year next to who deserved it by deserving_dpoy."""
    from player_ranking import fit_rating_model
    if bpm_model is None:
        bpm_model = fit_rating_model(df_master, target="bpm", verbose=False)
    every = sorted(_regular_season(df_master)["SEASON"].unique())
    votes = _dpoy_votes()
    rows = []
    for s in seasons or every[:-1]:
        d = deserving_dpoy(df_master, rating_model, bpm_model, s, top=1000, by=by, measure=measure)
        won = votes[(votes["yr"] == int(s[:4])) & (votes["finish"] == 1)]
        if won.empty:
            continue
        col = d.attrs["key"]
        win = d[d["VOTE_FINISH"] == 1]
        best = d.iloc[0]
        rows.append({"SEASON": s, "WINNER": win["Player"].iloc[0] if len(win) else won["name_key"].iloc[0] + " (not in the pool)",
                     "DESERVED": best["Player"], "WINNER_RANK": int(win["RANK"].iloc[0]) if len(win) else None,
                     "MARGIN": round(float(best[col] - win[col].iloc[0]), 2) if len(win) else None, "AGREE": int(best["AGREE"]),
                     "RUNNER_UP": d["Player"].iloc[1], "RUNNER_UP_GAP": round(float(best[col] - d[col].iloc[1]), 2)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- who deserves the rest
# Rookie of the Year, Sixth Man, Most Improved and All-Defensive, built like deserving_mvp: no voters, wins added from
# the two ratings (or per 100 possessions), AGREE against an outside yardstick, the 65-game rule from 2023-24.

# The 65-game rule covers MVP, DPOY, Most Improved, All-NBA and All-Defensive only; Rookie of the Year, All-Rookie,
# Sixth Man and Clutch Player have no minimum (the CBA text as reported, confirmed Dec 11, 2026). Before that date the
# code applied it to Clutch and to the ROY / Sixth Man "who deserves it" lists too.


def _eligible_now(d, season, df_master, rule=True):
    """The 65-game rule (from 2023-24), as for the other awards: can he still get there? rule=False (awards it
    doesn't cover) keeps everyone, but still adds TEAM_GAMES and OUT."""
    current = season == _regular_season(df_master)["SEASON"].max()
    d = d.copy()
    d["TEAM_GAMES"] = d.groupby("TEAM_ABBREVIATION")["GP"].transform("max")
    d["SEASON"] = season
    d["OUT"] = d["PLAYER_NAME"].map(KNOWN_ABSENCES).fillna(0).astype(float) if current else 0.0
    return (d[_can_reach(d)] if rule else d), current


def _rank_by(d, key, ranks, first=1):
    """RANK and FROM_1 by `key`; each yardstick's league rank; AGREE = how many of them have him in the top `first`."""
    for rank, col in ranks.items():
        d[rank] = pd.to_numeric(d[col], errors="coerce").rank(ascending=False, method="min").astype("Int64")
    d["AGREE"] = (d[list(ranks)] <= first).fillna(False).sum(axis=1)
    d["RANK"] = d[key].rank(ascending=False, method="first").astype(int)
    d["FROM_1"] = d[key] - d[key].max()
    return d.sort_values("RANK")


def deserving_roy(df_master, rating_model, bpm_model=None, season="2026-27", top=10, by="value", pool=None, market=True):
    """Who has earned Rookie of the Year: the most wins added so far among rookies (the Rookie of the Year pool:
    first NBA season, 12+ minutes a game), or by="per_possession" (40%+ of his team's minutes). AGREE counts our two
    ratings and Basketball-Reference's win shares (per possession: BPM) having him first. VOTE_SHARE for a finished season."""
    pool = _award_pool(df_master, rating_model, "roy") if pool is None else pool          # pool: reuse one (award_history)
    pool = pool[pool["SEASON"] == season]
    d = _wins_added(df_master, rating_model, bpm_model, season, min_min=10)
    d = d[d.index.astype(str).isin(pool["PID"])]
    d, current = _eligible_now(d, season, df_master, rule=False)
    if by == "value":
        key, ranks = "VALUE", {"LEBRON_RANK": "LEBRON_W", "BPM_RANK": "BPM_W", "WS_RANK": "BBR_WS"}
    else:
        d = d[d["MIN"] * d["GP"] >= MVP_MIN_SHARE * 48 * d["TEAM_GAMES"]]
        key, ranks = "PER_POSS", {"LEBRON_RANK": "LEBRON_R", "BPM_RANK": "BPM_R", "BBR_BPM_RANK": "BBR_BPM"}
    d = _rank_by(d.copy(), key, ranks)
    out = pd.DataFrame({"RANK": d["RANK"], "Player": d["PLAYER_NAME"], "TEAM": d["TEAM_ABBREVIATION"], "GP": d["GP"].astype(int),
                        "MIN": d["MIN"], **_box(d), "VALUE": d["VALUE"].round(2), "PER_POSS": d["PER_POSS"].round(2),
                        "FROM_1": d["FROM_1"].round(2), **{c: d[c] for c in ranks}, "AGREE": d["AGREE"]})
    if not current:
        share = pool.set_index("PID")["SHARE"]
        out["VOTE_SHARE"] = d.index.astype(str).map(share).fillna(0.0).to_numpy().round(3)
    return _market(out, out.head(top).reset_index(drop=True), "roy", current and market)


def deserving_smoy(df_master, rating_model, bpm_model=None, season="2026-27", top=10, by="value", pool=None, market=True):
    """Who has earned Sixth Man of the Year: wins added in his games off the bench only (the Sixth Man pool: came off
    the bench in more games than he started, 15+ minutes a game), so his starts don't count toward a bench award.

    BENCH_VALUE  wins added x his share of minutes that came in bench games (NBA stats' starter/bench split)
    by="per_possession": the rating, among bench players with 40%+ of... (his bench minutes are the floor: 1,000+ over 82)
    AGREE counts our two ratings and Basketball-Reference's win shares (scaled the same way) having him first."""
    pool = _award_pool(df_master, rating_model, "smoy") if pool is None else pool          # pool: reuse one (award_history)
    pool = pool[pool["SEASON"] == season]
    d = _wins_added(df_master, rating_model, bpm_model, season, min_min=10)
    d = d[d.index.astype(str).isin(pool["PID"])]
    d, current = _eligible_now(d, season, df_master, rule=False)
    bench = _bench_split(season).reindex(d.index.astype(str))
    share = (bench["GP"].to_numpy(float) * bench["MIN"].to_numpy(float)) / (d["GP"] * d["MIN"]).to_numpy(float)
    d = d.assign(BENCH_SHARE=np.clip(np.nan_to_num(share), 0, 1), BENCH_GP=bench["GP"].to_numpy(), BENCH_MIN=bench["MIN"].to_numpy())
    for c in ("LEBRON_W", "BPM_W", "VALUE", "BBR_WS"):
        d[c] = pd.to_numeric(d[c], errors="coerce") * d["BENCH_SHARE"]
    if by == "value":
        key, ranks = "VALUE", {"LEBRON_RANK": "LEBRON_W", "BPM_RANK": "BPM_W", "WS_RANK": "BBR_WS"}
    else:
        d = d[d["BENCH_GP"].fillna(0) * d["BENCH_MIN"].fillna(0) >= 1000 / 82 * d["TEAM_GAMES"]]
        key, ranks = "PER_POSS", {"LEBRON_RANK": "LEBRON_R", "BPM_RANK": "BPM_R", "BBR_BPM_RANK": "BBR_BPM"}
    d = _rank_by(d.copy(), key, ranks)
    out = pd.DataFrame({"RANK": d["RANK"], "Player": d["PLAYER_NAME"], "TEAM": d["TEAM_ABBREVIATION"], "GP": d["GP"].astype(int),
                        "BENCH_GP": d["BENCH_GP"], "BENCH_MIN": d["BENCH_MIN"], "PTS": d["PTS"], "BENCH_VALUE": d["VALUE"].round(2),
                        "PER_POSS": d["PER_POSS"].round(2), "FROM_1": d["FROM_1"].round(2), **{c: d[c] for c in ranks}, "AGREE": d["AGREE"]})
    if not current:
        share = pool.set_index("PID")["SHARE"]
        out["VOTE_SHARE"] = d.index.astype(str).map(share).fillna(0.0).to_numpy().round(3)
    return _market(out, out.head(top).reset_index(drop=True), "smoy", current and market)


STATURE_MINUTES = 500                     # deserving_mip(by="stature"): total minutes to be ranked, over a full season


def _stature_rank(w):
    """League rank (1 = best) by wins added per game played, among players with STATURE_MINUTES total minutes, scaled to
    the share of the season played (so a season in progress ranks the same kind of pool)."""
    played = min(w.groupby("TEAM_ABBREVIATION")["GP"].max().max() / SEASON_GAMES, 1.0)
    pool = w[w["GP"] * w["MIN"] >= STATURE_MINUTES * played]
    return (pool["VALUE"] / pool["GP"]).rank(ascending=False, method="min")


EXPERIENCE_CAP = 6                        # years in the league; 6th year and later share one expected climb


def _years_in_league(df_master):
    """(PLAYER_ID as str, SEASON) -> his year in the league (1 = rookie), capped at EXPERIENCE_CAP. Seasons before the
    data come from the per-season player lists _played_before caches (2002-03 on)."""
    from nba_viz_utils import cached_fetch
    from nba_api.stats.endpoints import LeagueDashPlayerStats
    first = int(SEASONS[0][:4])
    before = {}
    for y in range(first - 13, first):
        ids = cached_fetch(f"players_in_{y}", lambda: LeagueDashPlayerStats(
            season=f"{y}-{(y + 1) % 100:02d}", timeout=45).get_data_frames()[0][["PLAYER_ID"]], retries=6, backoff=6)
        for p in ids["PLAYER_ID"].astype(str):
            before[p] = before.get(p, 0) + 1
    d = _regular_season(df_master)[["PLAYER_ID", "SEASON"]].drop_duplicates().assign(PID=lambda t: t["PLAYER_ID"].astype(str))
    d = d.sort_values("SEASON").drop_duplicates(["PID", "SEASON"])
    d["YEAR"] = d.groupby("PID").cumcount() + 1 + d["PID"].map(before).fillna(0).astype(int)
    return d.set_index(["PID", "SEASON"])["YEAR"].clip(upper=EXPERIENCE_CAP)


_CLIMBS = {}


def _stature_climbs(df_master, rating_model, bpm_model, min_minutes_before=1000):
    """Every finished season's deserving_mip pool: SEASON, YEAR (in the league) and UP_STATURE, built once per models."""
    key = (id(df_master), id(rating_model), id(bpm_model), min_minutes_before)
    if key not in _CLIMBS:
        every = sorted(_regular_season(df_master)["SEASON"].unique())
        years = _years_in_league(df_master)
        rows = []
        for season in every[1:-1]:
            d = _mip_pool(df_master, rating_model, bpm_model, season, min_minutes_before)
            rows.append(pd.DataFrame({"SEASON": season, "YEAR": [years.get((str(p), season), np.nan) for p in d.index],
                                      "UP_STATURE": d["UP_STATURE"].to_numpy()}))
        _CLIMBS[key] = pd.concat(rows, ignore_index=True).dropna()
    return _CLIMBS[key]


def _expected_climb(climbs, season):
    """The average stature climb by year in the league, from every finished season but `season` (so a past season's
    test never sees itself): what a second-year player, say, usually climbs."""
    return climbs[climbs["SEASON"] != season].groupby("YEAR")["UP_STATURE"].mean()


MIP_LOOKBACK = 3                          # seasons back to find his last full one (min_minutes_before)
MIP_STATURE_FROM = "peak"              # "last": his last full season's stature; "peak": his best of the last MIP_PEAK_SEASONS
MIP_PEAK_SEASONS = 3
MIP_RANK_SHIFT = 3                        # climb = log(before + 3) - log(now + 3): 4th -> 1st is 0.56, not 1.39 (Wembanyama 2026-27 was 5th)


def _mip_pool(df_master, rating_model, bpm_model, season, min_minutes_before=1000):
    """deserving_mip's candidates for `season`: his last full season's numbers (BASE_SEASON) and this season's side by side.

    The last full season is last season if he played min_minutes_before in it, else the most recent of the
    MIP_LOOKBACK before that where he did: a year lost to injury is skipped, not compared against (Ty Jerome 2026-27,
    15 games in 2025-26, is measured from 2024-25). Each season's stature rank and 82-game pace are its own."""
    every = sorted(_regular_season(df_master)["SEASON"].unique())
    i = every.index(season)
    now = _wins_added(df_master, rating_model, bpm_model, season, min_min=10)
    frames, taken, peaks = [], set(), []
    for s in every[max(0, i - MIP_LOOKBACK):i][::-1]:                   # last season first
        w = _wins_added(df_master, rating_model, bpm_model, s, min_min=10)
        w["_PACE"] = 82 / w.groupby("TEAM_ABBREVIATION")["GP"].transform("max").clip(lower=1)
        w["_STATURE"] = _stature_rank(w).reindex(w.index)
        w["BASE_SEASON"] = s
        w = w[w["MIN"] * w["GP"] >= min_minutes_before]
        peaks.append(w["_STATURE"].iloc[:0] if len(peaks) >= MIP_PEAK_SEASONS else w["_STATURE"])
        w = w[~w.index.isin(taken)]
        taken |= set(w.index)
        frames.append(w)
    then = pd.concat(frames)
    d, current = _eligible_now(now[now.index.isin(then.index)], season, df_master)
    d = d[d["MIN"] * d["GP"] >= MVP_MIN_SHARE * 48 * d["TEAM_GAMES"]].copy()
    d["STATURE_BEFORE"], d["STATURE_NOW"] = then["_STATURE"].reindex(d.index), _stature_rank(now).reindex(d.index)
    d["BASE_SEASON"] = then["BASE_SEASON"].reindex(d.index)
    if MIP_STATURE_FROM == "peak":               # his best rank in the last MIP_PEAK_SEASONS full seasons
        best = pd.concat(peaks).dropna().groupby(level=0).min()
        d["STATURE_BEFORE"] = np.fmin(d["STATURE_BEFORE"], best.reindex(d.index))
    d["UP_STATURE"] = np.log(d["STATURE_BEFORE"] + MIP_RANK_SHIFT) - np.log(d["STATURE_NOW"] + MIP_RANK_SHIFT)
    d.attrs.update(then=then, current=current)
    return d


def deserving_mip(df_master, rating_model, bpm_model=None, season="2026-27", top=10, by="stature", min_minutes_before=1000, market=True):
    """Who has improved the most since last season.

    by="stature" (default): the climb in where he stands in the league. Stature is wins added per game played (role and
    quality, not availability), ranked among rotation players (STATURE_MINUTES total minutes, scaled to the games
    played so far); the climb is log(rank before + 3) - log(rank now + 3) (MIP_RANK_SHIFT), so 150th -> 30th counts
    about like 13th -> 2nd. Without the shift the top of the league counted far too much: Wembanyama 4th -> 1st in
    2026-27 climbed as much as 100th -> 25th and ranked 5th (43rd with it). Winners 2016-17 to 2025-26, shift 0 / 3 / 5 /
    10: median rank 3 / 2.5 / 2.5 / 3, mean 4.8 / 4.5 / 4.6 / 5.3, first 2 / 3 / 3 / 1.
    Per game, a healthy season after a lost one is no climb (Giannis 2026-27 ranked 2nd by value, per possession
    slightly worse). Ranked by BEYOND_EXPERIENCE: the climb minus EXP_CLIMB, the average climb for his YEAR in the
    league in the other finished seasons (2nd year +0.39, 3rd +0.29, 4th +0.12, 5th -0.03, 6th on -0.32), so a
    sophomore gets credit only for climbing more than sophomores usually do. 2016-17 to 2025-26 the winner's median
    rank is 2.5 (6 of 10 in the top three, 3 first), against 3.5 and 5 by value, where established stars back from a down year
    (Jokic, Lillard, Kawhi, Herro) topped four seasons.
    by="value": the rise in wins added at an 82-game pace: he contributes more, which a bigger role counts
    toward. Every winner 2016-17 to 2025-26 ranks 1st to 12th by it (two 1st).
    by="per_possession": the rise in PER_POSS (the two ratings averaged, per 100 possessions): he got better per
    possession. Noisier, and far from the voters (Siakam 2019 30th, Daniels 2025 43rd).
    Needs min_minutes_before in his last full season (BASE_SEASON: last season, or if he missed most of it the most
    recent of the MIP_LOOKBACK before), 40%+ of his team's minutes this season, and the 65-game rule. With the
    fallback the winner's median rank is 2.5 and 7 of 10 rank in the top three.
    The climb starts from his best stature in the last MIP_PEAK_SEASONS full seasons (MIP_STATURE_FROM="peak"), not
    last season's: a rebound from a down year he played through isn't a new level (Franz Wagner 2026-27: 55th in
    2025-26, 25th before, 16th now; 4th by last season, 24th by peak). Winners 2016-17 to 2025-26, last / peak 2 /
    peak 3: median rank 3 / 3 / 3, top three 7 / 6 / 6, mean rank 6.2 / 5.4 / 4.8 (Daniels 27 -> 17, Alexander-Walker
    9 -> 2; Ingram 2 -> 4, Maxey 3 -> 5). Even on the votes, and it measures what the award says.
    AGE_NORM is the typical change at his age (coaches.age_curve) and BEYOND_AGE the rise over it, for the 21-year-olds
    whose growth is expected. AGREE counts our two ratings' and Basketball-Reference's BPM's rises (value: win shares
    per 82) being in the top three. For a finished season, VOTE_FINISH is his place in the real top five.
    """
    from coaches import age_curve
    from player_ranking import fit_rating_model
    from team_projection import load_or_fit_projection
    import contextlib, io
    if bpm_model is None:
        bpm_model = fit_rating_model(df_master, target="bpm", verbose=False)
    d = _mip_pool(df_master, rating_model, bpm_model, season, min_minutes_before)
    then, current = d.attrs["then"], d.attrs["current"]
    t = then.reindex(d.index)
    pace = lambda x: 82 / x.groupby("TEAM_ABBREVIATION")["GP"].transform("max").clip(lower=1)
    for c in ("LEBRON_R", "BPM_R", "PER_POSS"):
        d[f"UP_{c}"] = d[c] - t[c]
    d["UP_BBR_BPM"] = pd.to_numeric(d["BBR_BPM"], errors="coerce") - pd.to_numeric(t["BBR_BPM"], errors="coerce")
    for c in ("LEBRON_W", "BPM_W", "VALUE", "BBR_WS"):
        d[f"UP_{c}"] = pd.to_numeric(d[c], errors="coerce") * pace(d) - pd.to_numeric(t[c], errors="coerce") * t["_PACE"]
    with contextlib.redirect_stdout(io.StringIO()):
        curve = age_curve(df_master, load_or_fit_projection(df_master, rating_model, max_age_days=400).ratings)
    d["AGE_NORM"] = pd.to_numeric(d.get("BBR_AGE"), errors="coerce").round().clip(20, 36).map(curve).fillna(0.0)
    d["BEYOND_AGE"] = d["UP_PER_POSS"] - d["AGE_NORM"]
    if by == "stature":
        years = _years_in_league(df_master)
        d["YEAR"] = [years.get((str(p), season), np.nan) for p in d.index]
        norm = _expected_climb(_stature_climbs(df_master, rating_model, bpm_model, min_minutes_before), season)
        d["EXP_CLIMB"] = d["YEAR"].map(norm).fillna(0.0)
        d["BEYOND_EXPERIENCE"] = d["UP_STATURE"] - d["EXP_CLIMB"]
        key, ranks = "BEYOND_EXPERIENCE", {"VALUE_RANK": "UP_VALUE", "PER_POSS_RANK": "UP_PER_POSS", "BBR_BPM_RANK": "UP_BBR_BPM"}
    elif by == "per_possession":
        key, ranks = "UP_PER_POSS", {"LEBRON_RANK": "UP_LEBRON_R", "BPM_RANK": "UP_BPM_R", "BBR_BPM_RANK": "UP_BBR_BPM"}
    elif by == "value":
        key, ranks = "UP_VALUE", {"LEBRON_RANK": "UP_LEBRON_W", "BPM_RANK": "UP_BPM_W", "WS_RANK": "UP_BBR_WS"}
    else:
        raise ValueError('by must be "stature", "per_possession" or "value"')
    d = _rank_by(d, key, ranks, first=3)
    out = pd.DataFrame({"RANK": d["RANK"], "Player": d["PLAYER_NAME"], "TEAM": d["TEAM_ABBREVIATION"], "AGE": d.get("BBR_AGE"),
                        "GP": d["GP"].astype(int), "MIN": d["MIN"], "BASE_SEASON": d["BASE_SEASON"],
                        "MIN_BEFORE": t["MIN"].reindex(d.index), "PTS": d["PTS"],
                        "PER_POSS": d["PER_POSS"].round(2), "PER_POSS_BEFORE": t["PER_POSS"].reindex(d.index).round(2),
                        "UP_PER_POSS": d["UP_PER_POSS"].round(2), "AGE_NORM": d["AGE_NORM"].round(2), "BEYOND_AGE": d["BEYOND_AGE"].round(2),
                        "STATURE_BEFORE": d["STATURE_BEFORE"].astype("Int64"), "STATURE_NOW": d["STATURE_NOW"].astype("Int64"),
                        "UP_STATURE": d["UP_STATURE"].round(2),
                        **({"YEAR": d["YEAR"].astype("Int64"), "EXP_CLIMB": d["EXP_CLIMB"].round(2),
                            "BEYOND_EXPERIENCE": d["BEYOND_EXPERIENCE"].round(2)} if by == "stature" else {}),
                        "UP_WINS_82": d["UP_VALUE"].round(2), **{c: d[c] for c in ranks}, "AGREE": d["AGREE"]})
    if not current:
        sel = _mip_selections()
        sel = sel[sel["yr"] == int(season[:4])].set_index("name_key")["finish"]
        out["VOTE_FINISH"] = out["Player"].map(norm_name).map(sel).astype("Int64")
    return _market(out, out.head(top).reset_index(drop=True), "mip", current and market)


def deserving_alldefense(df_master, rating_model, bpm_model=None, season="2026-27", by="value", next_up=5, measure="categories",
                         by_position=ALLDEFENSE_BY_POSITION):
    """Who has earned an All-Defensive team: the top ten by defensive wins added (deserving_dpoy), five a team, no positions
    (the league dropped them in 2023-24). AGREE here: how many of the four categories (measure="rating": yardsticks)
    have him in the top ten. Defended FG% and activity are measured against his position group (ALLDEFENSE_BY_POSITION):
    league-wide, both are big men's numbers and the teams come out all centers (2023-24: ten of ten). The fourth,
    ASSIGNMENT (who he guarded, 2017-18 on), is also by position, and for guards and forwards only (ASSIGNMENT_POSITIONS;
    centers: the other three, so their AGREE tops out at 3). 68 of the 100 picks 2016-17 to 2025-26 match the real teams
    (ASSIGNMENT for centers too: 65; without it: 61; rating only: 55; league-wide: 49); it brings in wing stoppers
    (Holiday, McDaniels, Herbert Jones) for stars (Gilgeous-Alexander, Antetokounmpo). DPOY stays league-wide: it asks
    for the best defender, and by position it matched 2 of 11 winners against 6.
    MADE is the team he was really named to, for a finished season."""
    d = deserving_dpoy(df_master, rating_model, bpm_model, season, top=10 + next_up, by=by, measure=measure, by_position=by_position,
                       market=False)
    cols = [c for c in d.columns if c.endswith("_RANK")]
    d["AGREE"] = (d[cols] <= 10).fillna(False).sum(axis=1)
    d.insert(1, "DESERVES", np.select([d["RANK"] <= 5, d["RANK"] <= 10], ["1st", "2nd"], ""))
    if season != _regular_season(df_master)["SEASON"].max():
        picks = _alldefense_selections()
        picks = picks[picks["yr"] == int(season[:4])].set_index("name_key")["weight"].map({2: "1st", 1: "2nd"})
        d["MADE"] = d["Player"].map(norm_name).map(picks).fillna("")
    return d.drop(columns=[c for c in ("VOTE_FINISH", "VOTE_SHARE", "WIN_CHANCE") if c in d])


def award_history(award, df_master, rating_model, bpm_model=None, by=None):
    """Every finished season since 2016-17 for "roy", "smoy" or "mip": the winner next to who deserved it, and the
    winner's rank by that measure. ("mvp" and "dpoy": mvp_history / dpoy_history; All-Defensive: deserving_alldefense's MADE.)"""
    from player_ranking import fit_rating_model
    if bpm_model is None:
        bpm_model = fit_rating_model(df_master, target="bpm", verbose=False)
    fn = {"roy": deserving_roy, "smoy": deserving_smoy, "mip": deserving_mip}[award]
    kw = {} if by is None else {"by": by}
    if award in ("roy", "smoy"):
        kw["pool"] = _award_pool(df_master, rating_model, award)          # every season's candidates, built once
    rows = []
    for s in [x for x in sorted(_regular_season(df_master)["SEASON"].unique())[:-1] if x >= "2016-17"]:
        d = fn(df_master, rating_model, bpm_model, s, top=1000, **kw)
        win = d[d["VOTE_FINISH"] == 1] if "VOTE_FINISH" in d else d[d["VOTE_SHARE"] == d["VOTE_SHARE"].max()]
        if win.empty or (("VOTE_SHARE" in d) and d["VOTE_SHARE"].max() == 0):
            winner = "(not in the pool)"
            rank = None
        else:
            winner, rank = win["Player"].iloc[0], int(win["RANK"].iloc[0])
        rows.append({"SEASON": s, "WINNER": winner, "DESERVED": d["Player"].iloc[0], "WINNER_RANK": rank,
                     "AGREE": int(d["AGREE"].iloc[0]), "RUNNER_UP": d["Player"].iloc[1]})
    return pd.DataFrame(rows)
