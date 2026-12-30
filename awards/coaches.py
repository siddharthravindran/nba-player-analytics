"""Coaches: who ran each team, Coach of the Year voting, and which team stats follow the coach.

    coaches = fetch_coaches()                  # every team-season's coaches, games each (Basketball-Reference)
    votes = fetch_coy_votes()                  # Coach of the Year voting, every vote-getter
    stats = team_coaching_stats()              # one row per team-season: style and efficiency, both ends
    result = follow_the_coach(stats, coaches)  # which stats move with the coach

Why "follow the coach": a team stat can reflect the coach or the players. If it
is the coach, it should travel with him. Two tests, each stat standardized
within its season (league average 0, one standard deviation 1):

  1. Movers. A coach takes over a new team. Regress the new team's first season
     on what that team did the season before (its players, mostly) and on what
     his last team did under him. CARRYOVER is the second coefficient: 0 means
     his old team's style says nothing about his new one, 0.5 means half of it
     comes along. TEAM_KEEP is the first: how much the new team keeps of itself.
  2. Change shock. Year to year, does a stat move more when the coach changes
     than when he stays, beyond what roster turnover explains? SHOCK is the extra
     change, in standard deviations, with the share of minutes from new players held fixed.

A stat that passes both is something coaches carry. Neither test is free of
confounds: a coach can bring players with him, a team can hire a coach to fit
its roster, and a firing often comes with a teardown (the turnover term is
there for that). Small samples: a few dozen movers. Read the intervals.
"""
import os
import time
from dataclasses import dataclass
from io import StringIO

import numpy as np
import pandas as pd

from bbref_stats import _get
from nba_viz_utils import DATA_DIR, cached_fetch, should_refresh

__all__ = ["fetch_coaches", "fetch_coy_votes", "primary_coaches", "team_coaching_stats", "follow_the_coach", "fit_coy_model", "predict_coy", "style_changes", "preseason_expectations", "coaching_excess", "deserving_coy", "coy_history", "age_curve", "fetch_win_totals", "stats_asof",
           "COACH_STATS"]

FIRST_SEASON = "2004-05"                     # team shot zones and the coaches pages are complete from here
LAST_FINISHED = "2025-26"
SYNERGY_FROM = "2015-16"                     # play types start here
PRIMARY_SHARE = 0.7                          # a team-season's coach: the one who coached 70%+ of its games
MOVER_GAP = 3                                # his last head job ended at most this many seasons before

# Basketball-Reference team codes -> today's NBA abbreviations (relocated franchises keep the current name)
BBR_TEAMS = {"BRK": "BKN", "NJN": "BKN", "CHO": "CHA", "PHO": "PHX", "NOH": "NOP", "NOK": "NOP", "SEA": "OKC",
             "VAN": "MEM", "CHH": "NOP"}


def _seasons(first=FIRST_SEASON, last=LAST_FINISHED):
    a, b = int(first[:4]), int(last[:4])
    return [f"{y}-{str(y + 1)[2:]}" for y in range(a, b + 1)]


def _flat(t):
    t.columns = [c[-1] if isinstance(c, tuple) else c for c in t.columns]
    return t


def _table(html, table_id):
    at = html.find(f'id="{table_id}"')
    if at < 0:
        return None
    return _flat(pd.read_html(StringIO(html[html.rfind("<table", 0, at):html.find("</table>", at) + 8]))[0])


# ---------------------------------------------------------------- scrape

def fetch_coaches(seasons=None, refresh=False):
    """Every team-season's head coaches: SEASON, TEAM, COACH, G, W, L, ORDER (1 = started the season).

    From Basketball-Reference's league coaches pages. A mid-season change gives the team two rows;
    ORDER follows the page, which lists them in the order they coached.
    """
    path = DATA_DIR / "coaches.parquet"
    seasons = seasons or _seasons(last="2026-27")
    have = pd.read_parquet(path) if path.exists() and not refresh else pd.DataFrame(columns=["SEASON"])
    todo = [s for s in seasons if s not in set(have["SEASON"]) or s == seasons[-1]]
    if os.environ.get("NBN_OFFLINE") == "1":                 # build_awards.py --refit: the saved copy only
        todo = [s for s in todo if s not in set(have["SEASON"])]
    rows = [have[~have["SEASON"].isin(todo)]]
    for s in todo:
        html = _get(f"https://www.basketball-reference.com/leagues/NBA_{int(s[:4]) + 1}_coaches.html")
        t = pd.read_html(StringIO(html[html.rfind("<table", 0, html.find('id="NBA_coaches"')):]))[0]
        t = pd.DataFrame({"COACH": t.iloc[:, 0], "TEAM": t.iloc[:, 1], "G": t.iloc[:, 6], "W": t.iloc[:, 7], "L": t.iloc[:, 8]})
        t = t[pd.to_numeric(t["G"], errors="coerce").notna() & (t["COACH"] != "Coach")].copy()
        t[["G", "W", "L"]] = t[["G", "W", "L"]].astype(int)
        t["TEAM"] = t["TEAM"].replace(BBR_TEAMS)
        t["SEASON"] = s
        t["ORDER"] = t.groupby("TEAM").cumcount() + 1
        rows.append(t[["SEASON", "TEAM", "COACH", "G", "W", "L", "ORDER"]])
    out = pd.concat(rows, ignore_index=True).sort_values(["SEASON", "TEAM", "ORDER"]).reset_index(drop=True)
    # Basketball-Reference's coaches page can trail the box scores by a game (Dec 19, 2026: seven COY records a game
    # behind). This season's records come from NBA.com's team table, the current coach taking what earlier ones didn't.
    cur = seasons[-1]
    tf = DATA_DIR / f"team_teams_{cur.replace('-', '_')}_regular_season.parquet"
    if tf.exists():
        tt = pd.read_parquet(tf).set_index("TEAM")
        for team, g in out[out["SEASON"] == cur].groupby("TEAM"):
            if team in tt.index:
                last = g.index[-1]
                w0, l0 = g["W"].iloc[:-1].sum(), g["L"].iloc[:-1].sum()
                w, l = int(tt.at[team, "W"]) - w0, int(tt.at[team, "L"]) - l0
                if w >= 0 and l >= 0:
                    out.loc[last, ["W", "L", "G"]] = [w, l, w + l]
    out.to_parquet(path, index=False)
    return out


def fetch_coy_votes(seasons=None, refresh=False):
    """Coach of the Year voting: SEASON, COACH, TEAM, FINISH, FIRST (first-place votes), SHARE, G, W, L."""
    path = DATA_DIR / "coy_voting.parquet"
    seasons = seasons or _seasons()
    have = pd.read_parquet(path) if path.exists() and not refresh else pd.DataFrame(columns=["SEASON"])
    todo = [s for s in seasons if s not in set(have["SEASON"])]
    rows = [have]
    for s in todo:
        t = _table(_get(f"https://www.basketball-reference.com/awards/awards_{int(s[:4]) + 1}.html"), "coy")
        if t is None:
            continue                                                    # not voted on yet
        t = t.rename(columns={"Coach": "COACH", "Tm": "TEAM", "First": "FIRST", "Share": "SHARE", "Rank": "FINISH"})
        t["FINISH"] = pd.to_numeric(t["FINISH"].astype(str).str.rstrip("T"), errors="coerce")
        t["TEAM"] = t["TEAM"].replace(BBR_TEAMS)
        t["SEASON"] = s
        rows.append(t[["SEASON", "COACH", "TEAM", "FINISH", "FIRST", "SHARE", "G", "W", "L"]])
    out = pd.concat(rows, ignore_index=True)
    out.to_parquet(path, index=False)
    return out


def primary_coaches(coaches, share=PRIMARY_SHARE):
    """The coach of each team-season who ran `share` of its games: SEASON, TEAM, COACH (teams with no such coach are left out)."""
    c = coaches.copy()
    c["SHARE"] = c["G"] / c.groupby(["SEASON", "TEAM"])["G"].transform("sum")
    return c[c["SHARE"] >= share][["SEASON", "TEAM", "COACH", "G", "W", "L"]].reset_index(drop=True)


# ---------------------------------------------------------------- team stats

# name: (description, side). Offense = what the team does, defense = what it allows / forces.
COACH_STATS = {
    "ORTG": ("offensive rating", "off"), "DRTG": ("defensive rating (lower is better)", "def"),
    "NET": ("net rating", "both"), "PACE": ("pace", "both"),
    "TOV_PCT": ("turnover rate", "off"), "FTA_RATE": ("free throw rate", "off"), "OREB_PCT": ("offensive rebounding", "off"),
    "AST_PCT": ("share of baskets assisted", "off"), "FG3A_RATE": ("share of shots from three", "off"),
    "RIM_FREQ": ("share of shots at the rim", "off"), "MID_FREQ": ("share of shots from mid-range", "off"),
    "CORNER3_FREQ": ("share of shots from the corners", "off"),
    "XEFG": ("shot quality: eFG the shot locations would give at league-average accuracy", "off"),
    "MAKING": ("shot making: eFG above what the locations would give", "off"),
    "OPP_TOV_PCT": ("turnovers forced", "def"), "OPP_FTA_RATE": ("free throws allowed", "def"),
    "DREB_PCT": ("defensive rebounding", "def"), "OPP_FG3A_RATE": ("share of opponents' shots from three", "def"),
    "OPP_RIM_FREQ": ("share of opponents' shots at the rim", "def"), "OPP_MID_FREQ": ("share of opponents' shots from mid-range", "def"),
    "OPP_CORNER3_FREQ": ("share of opponents' shots from the corners", "def"),
    "OPP_XEFG": ("shot quality allowed", "def"), "OPP_MAKING": ("opponents' shot making over location", "def"),
    # Synergy, from 2015-16
    "TRANSITION_FREQ": ("share of plays in transition", "off"), "ISO_FREQ": ("share of plays in isolation", "off"),
    "PNR_FREQ": ("share of plays as pick-and-roll ball handler", "off"), "CUT_FREQ": ("share of plays on cuts", "off"),
    "SPOTUP_FREQ": ("share of plays as spot-ups", "off"), "OFFSCREEN_FREQ": ("share of plays off screens", "off"),
    "HALFCOURT_PPP": ("half-court points per play", "off"),
    "OPP_TRANSITION_FREQ": ("share of opponents' plays in transition", "def"), "OPP_HALFCOURT_PPP": ("half-court points per play allowed", "def"),
}


def _zones(season, side):
    """Shot attempts and makes by zone for every team, taken (offense) or allowed (defense)."""
    from team_stats import fetch_team_zones
    z = fetch_team_zones(season, "Regular Season", "Totals", 60, False)
    return z[z["SIDE"] == side] if len(z) else z


def _one_season(season):
    from team_stats import fetch_team_dash, fetch_team_play_types
    d = fetch_team_dash(season, "Regular Season", "Totals", 60, False)
    if d.empty:
        return None
    t = pd.DataFrame({"TEAM": d["TEAM"], "SEASON": season, "GP": d["GP"], "W_PCT": d["W_PCT"]})
    t["ORTG"], t["DRTG"], t["NET"], t["PACE"] = d["OFF_RATING"], d["DEF_RATING"], d["NET_RATING"], d["PACE"]
    t["TOV_PCT"], t["FTA_RATE"], t["OREB_PCT"], t["AST_PCT"] = d["TM_TOV_PCT"], d["FTA_RATE"], d["OREB_PCT"], d["AST_PCT"]
    t["FG3A_RATE"] = d["FG3A"] / d["FGA"]
    t["OPP_TOV_PCT"], t["OPP_FTA_RATE"], t["DREB_PCT"] = d["OPP_TOV_PCT"], d["OPP_FTA_RATE"], d["DREB_PCT"]
    t["OPP_FG3A_RATE"] = d["OPP_FG3A"] / d["OPP_FGA"]
    t["EFG"], t["OPP_EFG"] = d["EFG_PCT"], d["OPP_EFG_PCT"]
    t = t.set_index("TEAM")
    for side, pre in (("offense", ""), ("defense", "OPP_")):
        z = _zones(season, side)
        if z.empty:
            continue
        share = z.pivot_table(index="TEAM", columns="ZONE", values="SHARE")
        t[pre + "RIM_FREQ"], t[pre + "MID_FREQ"], t[pre + "CORNER3_FREQ"] = share["Rim"], share["Mid-range"], share["Corner 3"]
        # each zone's league-average accuracy this season x its points, at each team's mix: what its shots are worth
        league = z.groupby("ZONE")["FGM"].sum() / z.groupby("ZONE")["FGA"].sum()
        points = pd.Series({zone: 3 if "3" in zone else 2 for zone in league.index})
        t[pre + "XEFG"] = (share * (league * points).reindex(share.columns)).sum(axis=1) / 2
        t[pre + "MAKING"] = t[pre + "EFG"] - t[pre + "XEFG"]
    if season >= SYNERGY_FROM:
        pt = fetch_team_play_types(season, "Regular Season", "Totals", 60, False)
        if len(pt):
            for side, pre in (("offense", ""), ("defense", "OPP_")):
                p = pt[pt["SIDE"] == side]
                poss = p.pivot_table(index="TEAM", columns="PLAY_TYPE", values="POSS")
                ppp = p.pivot_table(index="TEAM", columns="PLAY_TYPE", values="PPP")
                freq = poss.div(poss.sum(axis=1), axis=0)
                if "Transition" in freq:
                    t[pre + "TRANSITION_FREQ"] = freq["Transition"]
                if pre == "":
                    for name, col in (("ISO_FREQ", "Isolation"), ("PNR_FREQ", "P&R handler"), ("CUT_FREQ", "Cut"),
                                      ("SPOTUP_FREQ", "Spot up"), ("OFFSCREEN_FREQ", "Off screen")):
                        if col in freq:
                            t[name] = freq[col]
                half = [c for c in poss.columns if c not in ("Transition", "Putback")]
                t[pre + "HALFCOURT_PPP"] = (poss[half] * ppp[half]).sum(axis=1) / poss[half].sum(axis=1)
    return t.drop(columns=["EFG", "OPP_EFG"]).reset_index()


def _returning(seasons):
    """Each team-season's share of minutes played by players who were on the team the season before (by TEAM_ID)."""
    from nba_api.stats.endpoints import LeagueDashPlayerStats
    from team_stats import TEAM_ABBR
    box = {}
    for s in seasons:
        b = cached_fetch(f"player_box_totals_{s}", lambda s=s: LeagueDashPlayerStats(
            season=s, season_type_all_star="Regular Season", per_mode_detailed="Totals", timeout=60).get_data_frames()[0])
        time.sleep(0.3)
        box[s] = pd.DataFrame({"PLAYER_ID": b["PLAYER_ID"].astype(int), "TEAM": b["TEAM_ID"].map(TEAM_ABBR),
                               "MIN": b["MIN"].astype(float)})
    rows = []
    for prev, s in zip(seasons, seasons[1:]):
        before = set(zip(box[prev]["PLAYER_ID"], box[prev]["TEAM"]))
        now = box[s].assign(BACK=[(p, t) in before for p, t in zip(box[s]["PLAYER_ID"], box[s]["TEAM"])])
        g = now.groupby("TEAM")
        rows.append(pd.DataFrame({"SEASON": s, "RETURNING": (g.apply(lambda x: (x["MIN"] * x["BACK"]).sum()) / g["MIN"].sum())}))
    return pd.concat(rows).reset_index()


def team_coaching_stats(seasons=None, refresh=False, current=False):
    """One row per team-season: COACH_STATS plus RETURNING (share of minutes from last season's players).

    Cached at data/team_coaching_stats.parquet. The first build makes about 400 requests (team stats
    from 2004-05, play types from 2015-16), roughly 15-20 minutes; the cached files make later builds instant.
    current=True adds the season in progress, rebuilt on every call (predict_coy, style_changes and
    deserving_coy need it; follow_the_coach and fit_coy_model leave it out on their own).
    """
    path = DATA_DIR / "team_coaching_stats.parquet"
    seasons = seasons or _seasons()
    if current:
        from team_projection import CURRENT
        done = team_coaching_stats(seasons, refresh)
        prev = f"{int(CURRENT[:4]) - 1}-{CURRENT[2:4]}"
        now = _one_season(CURRENT).merge(_returning([prev, CURRENT]), on=["SEASON", "TEAM"], how="left")
        return pd.concat([done[done["SEASON"] != CURRENT], now], ignore_index=True)
    if path.exists() and not refresh:
        t = pd.read_parquet(path)
        if set(seasons) <= set(t["SEASON"]):
            return t[t["SEASON"].isin(seasons)].reset_index(drop=True)
    parts = []
    for s in seasons:
        print(f"   {s}", flush=True)
        one = _one_season(s)
        if one is not None:
            parts.append(one)
    t = pd.concat(parts, ignore_index=True)
    y = int(seasons[0][:4]) - 1
    t = t.merge(_returning(_seasons(f"{y}-{str(y + 1)[2:]}", seasons[-1])), on=["SEASON", "TEAM"], how="left")
    t.to_parquet(path, index=False)
    return t


# ---------------------------------------------------------------- the tests

def _z(stats, cols):
    z = stats.copy()
    for c in cols:
        g = z.groupby("SEASON")[c]
        z[c] = (z[c] - g.transform("mean")) / g.transform("std")
    return z


def _ols(y, X):
    X = np.column_stack([np.ones(len(y)), X])
    return np.linalg.lstsq(X, y, rcond=None)[0][1:]


def _boot(y, X, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    est = _ols(y, X)
    draws = np.array([_ols(y[i], X[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n))])
    return est, np.percentile(draws, 5, axis=0), np.percentile(draws, 95, axis=0)


def _movers(z, prim, col, coaches=None):
    """Coach moves: (new team this season, new team last season, his old team in his last season there).

    A move where he had already coached the new team the season before (a mid-season hire) is left out:
    that season is partly his, so it can't stand for the team without him."""
    order = {s: i for i, s in enumerate(sorted(z["SEASON"].unique()))}
    val = z.set_index(["SEASON", "TEAM"])[col]
    p = prim[prim["SEASON"].isin(order)].assign(I=lambda d: d["SEASON"].map(order)).sort_values("I")
    rows = []
    for coach, jobs in p.groupby("COACH"):
        jobs = jobs.reset_index(drop=True)
        for k in range(1, len(jobs)):
            new, old = jobs.iloc[k], jobs.iloc[k - 1]
            if new["TEAM"] == old["TEAM"] or new["I"] - old["I"] > MOVER_GAP or new["I"] == 0:
                continue
            last = [s for s, i in order.items() if i == new["I"] - 1][0]
            if coaches is not None and ((coaches["SEASON"] == last) & (coaches["TEAM"] == new["TEAM"]) & (coaches["COACH"] == coach)).any():
                continue
            y, a, b = val.get((new["SEASON"], new["TEAM"])), val.get((last, new["TEAM"])), val.get((old["SEASON"], old["TEAM"]))
            if pd.notna(y) and pd.notna(a) and pd.notna(b):
                rows.append((coach, new["SEASON"], new["TEAM"], old["TEAM"], y, a, b))
    return pd.DataFrame(rows, columns=["COACH", "SEASON", "TEAM", "FROM", "Y", "TEAM_BEFORE", "COACH_BEFORE"])


def _changes(z, prim, col):
    """Consecutive team-seasons with a primary coach both years: |change|, coach changed, new players' share."""
    order = sorted(z["SEASON"].unique())
    c = prim.set_index(["SEASON", "TEAM"])["COACH"]
    v = z.set_index(["SEASON", "TEAM"])
    rows = []
    for prev, s in zip(order, order[1:]):
        for team in v.loc[s].index:
            if (prev, team) not in c.index or (s, team) not in c.index or (prev, team) not in v.index:
                continue
            a, b, ret = v.loc[(prev, team), col], v.loc[(s, team), col], v.loc[(s, team), "RETURNING"]
            if pd.notna(a) and pd.notna(b) and pd.notna(ret):
                rows.append((s, team, abs(b - a), float(c[(s, team)] != c[(prev, team)]), 1 - ret))
    return pd.DataFrame(rows, columns=["SEASON", "TEAM", "MOVE", "CHANGE", "NEW_PLAYERS"])


def follow_the_coach(stats, coaches, cols=None, last=LAST_FINISHED):
    """For each stat: does it travel with the coach? One row per stat (see the module docstring).

    N_MOVERS          coach moves with the stat on both teams
    CARRYOVER (LO-HI) his old team's level -> his new team's, holding the new team's own last season (90% interval)
    TEAM_KEEP         the new team's last season -> this one, on the same moves: how much is the players'
    N_CHANGES         consecutive team-seasons with one main coach each year; SHOCK (LO-HI) the extra year-to-year
                      change when the coach changes, in standard deviations, at the same roster turnover
    TURNOVER          the change per 100% of new minutes, for scale
    VERDICT           "follows the coach" when both intervals are above 0, "some sign" when one is, "players" otherwise
    """
    cols = cols or [c for c in COACH_STATS if c in stats.columns]
    stats = stats[stats["SEASON"] <= last]
    z = _z(stats, cols)
    prim = primary_coaches(coaches)
    out = []
    for col in cols:
        mv = _movers(z, prim, col, coaches)
        ch = _changes(z, prim, col)
        row = {"STAT": col, "WHAT": COACH_STATS[col][0], "N_MOVERS": len(mv)}
        if len(mv) >= 10:
            est, lo, hi = _boot(mv["Y"].to_numpy(), mv[["TEAM_BEFORE", "COACH_BEFORE"]].to_numpy())
            row.update(TEAM_KEEP=est[0], CARRYOVER=est[1], CARRY_LO=lo[1], CARRY_HI=hi[1])
        if len(ch) >= 30:
            est, lo, hi = _boot(ch["MOVE"].to_numpy(), ch[["CHANGE", "NEW_PLAYERS"]].to_numpy())
            row.update(N_CHANGES=len(ch), N_COACH_CHANGES=int(ch["CHANGE"].sum()), SHOCK=est[0], SHOCK_LO=lo[0], SHOCK_HI=hi[0],
                       TURNOVER=est[1])
        out.append(row)
    r = pd.DataFrame(out)
    up = (r.get("CARRY_LO", 0) > 0).astype(int) + (r.get("SHOCK_LO", 0) > 0).astype(int)
    r["VERDICT"] = np.select([up == 2, up == 1], ["follows the coach", "some sign"], "players")
    r = r.sort_values(["CARRYOVER"], ascending=False).reset_index(drop=True)
    r.attrs.update(seasons=(stats["SEASON"].min(), last))
    return r


# ---------------------------------------------------------------- preseason expectations

EXPECT_GAMES = 10                              # whose minutes count: each team's rotation over its first 10 games
EXPECT_CARRY = 0.6                             # before player ratings exist: last season's net rating, this much of it
GAME_SD = 12.97                                # spread of game margins (team_projection's fitted sigma): net rating -> win chance


def preseason_expectations(df_master, rating_model, seasons=None, refresh=False):
    """What each team's roster was expected to do: SEASON, TEAM, EXP_NET (points per game vs average), EXP_W_PCT.

    The season projection's roster prior: every player's rating going into the season (last season's, or the one
    before; ROOKIE_RATING for rookies), weighted by his minutes in the team's first EXPECT_GAMES games, times the
    fitted roster weight. Nothing after those games is used, and none of their results. So an injury known before
    the season (Tatum, 2025-26) is in the expectation, as it would be in a preseason forecast. Player ratings start
    in 2015-16, so this covers 2016-17 on. Cached at data/preseason_expectations.parquet; this season is redone each call.
    """
    from scipy.stats import norm
    from team_projection import CURRENT, SEASONS as TP_SEASONS, _asof_minutes, _centered, _cut, _roster_raw, load_games, load_or_fit_projection
    path = DATA_DIR / "preseason_expectations.parquet"
    seasons = seasons or [s for s in TP_SEASONS[1:]]
    have = pd.read_parquet(path) if path.exists() and not refresh else pd.DataFrame(columns=["SEASON"])
    todo = [s for s in seasons if s not in set(have["SEASON"]) or s == CURRENT]
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        proj = load_or_fit_projection(df_master, rating_model, max_age_days=400)
    rows = [have[~have["SEASON"].isin(todo)]]
    for s in todo:
        g = load_games(s)
        teams = sorted(set(g["HOME"]) | set(g["AWAY"]))
        day = _cut(g, EXPECT_GAMES)[2]
        raw = _roster_raw(_asof_minutes(s, day), s, proj.ratings, teams)
        net = proj.roster_weight * _centered(raw)
        rows.append(pd.DataFrame({"SEASON": s, "TEAM": teams, "EXP_NET": net.to_numpy(), "EXP_W_PCT": norm.cdf(net.to_numpy() / GAME_SD)}))
    out = pd.concat(rows, ignore_index=True)
    out.to_parquet(path, index=False)
    return out


SCHEDULED_GAMES = {"2011-12": 66, "2020-21": 72}       # lockout and COVID seasons; the lines were set for these
OLD_TEAM_NAMES = {"New Jersey Nets": "BKN", "Seattle SuperSonics": "OKC", "New Orleans Hornets": "NOP",
                  "New Orleans/Oklahoma City Hornets": "NOP", "Charlotte Bobcats": "CHA", "Charlotte Hornets": "CHA",
                  "Los Angeles Clippers": "LAC", "LA Clippers": "LAC"}


def fetch_win_totals(seasons=None, refresh=False):
    """Each team's preseason over/under on wins (Basketball-Reference's preseason odds pages): SEASON, TEAM, LINE,
    EXP_W_PCT (the line over the games scheduled), SOURCE = "market". What the media expected going in, which is
    what "beat expectations" means to a Coach of the Year voter. Cached at data/win_totals.parquet; the season in
    progress is kept once fetched (the lines are set before it starts)."""
    from nba_api.stats.static import teams as nba_teams
    path = DATA_DIR / "win_totals.parquet"
    seasons = seasons or _seasons(last="2026-27")
    have = pd.read_parquet(path) if path.exists() and not refresh else pd.DataFrame(columns=["SEASON"])
    todo = [x for x in seasons if x not in set(have["SEASON"])]
    abbr = {t["full_name"]: t["abbreviation"] for t in nba_teams.get_teams()} | OLD_TEAM_NAMES
    rows = [have]
    for x in todo:
        html = _get(f"https://www.basketball-reference.com/leagues/NBA_{int(x[:4]) + 1}_preseason_odds.html")
        t = _table(html, "NBA_preseason_odds")
        if t is None:
            continue
        t = t[pd.to_numeric(t["W-L O/U"], errors="coerce").notna()]
        team = t["Team"].str.replace("*", "", regex=False).str.strip().map(abbr)
        if team.isna().any():
            raise ValueError(f"unknown team names {sorted(t.loc[team.isna(), 'Team'])} in {x}")
        line = t["W-L O/U"].astype(float).to_numpy()
        rows.append(pd.DataFrame({"SEASON": x, "TEAM": team.to_numpy(), "LINE": line,
                                  "EXP_W_PCT": line / SCHEDULED_GAMES.get(x, 82), "SOURCE": "market"}))
    out = pd.concat(rows, ignore_index=True)
    out.to_parquet(path, index=False)
    return out


def stats_asof(stats, season, day, games=None):
    """stats with `season`'s record and net rating as they stood before `day`, from the game log: GP, W_PCT, and NET
    (the margin per game, per 100 possessions at the team's season pace). Everything else is left as it is. For
    predict_coy on a past day (the award history) and for testing how early a season can be read."""
    from team_projection import load_games
    g = load_games(season) if games is None else games
    g = g[pd.to_datetime(g["DATE"]) < pd.Timestamp(day)]
    long = pd.concat([pd.DataFrame({"TEAM": g["HOME"], "M": g["MARGIN"]}), pd.DataFrame({"TEAM": g["AWAY"], "M": -g["MARGIN"]})])
    t = long.groupby("TEAM")["M"].agg(GP="size", W=lambda m: (m > 0).sum(), MARGIN="mean")
    out = stats.copy()
    here = out["SEASON"] == season
    team = out.loc[here, "TEAM"]
    out.loc[here, "GP"] = team.map(t["GP"]).fillna(0).to_numpy()
    out.loc[here, "W_PCT"] = (team.map(t["W"]) / team.map(t["GP"])).to_numpy()
    out.loc[here, "NET"] = (team.map(t["MARGIN"]) / out.loc[here, "PACE"] * 100).round(1).to_numpy()
    return out


# ---------------------------------------------------------------- Coach of the Year voting

COY_FEATURES = {
    "W_PCT": "team record", "WIN_CHANGE": "record vs last season", "LAST_W_PCT": "last season's record (turnarounds)",
    "NET": "net rating", "NET_CHANGE": "net rating vs last season", "SEED": "conference seed (lower is better)",
    "FIRST_YEAR": "first season with the team", "PAST_WINS": "Coach of the Year wins before (since 2004-05)",
    "RETURNING": "share of minutes from last season's players", "PART_SEASON": "coached only part of the season",
    "OVER_EXPECT": "record vs preseason expectation", "EXP_W_PCT": "preseason expectation",
}
COY_PENALTIES = (0.003, 0.01, 0.03, 0.1, 0.3)
# A season in progress: the score times (games / 82) ** COY_EARLY. Rebuilt from the game logs at 8 to 60 games into
# 2016-17 to 2025-26 (stats_asof), with the betting lines as the expectation, the vote shares wanted 0.20 of full
# strength at 8 games, 0.45 at 22, 0.72 at 45 and 0.79 at 60: exponents 0.55 to 0.77, about 0.6. The leader after 22
# games won 2 of those 10 seasons. (With the roster forecast it was 0.55, and 1 of 10.)
# Now 1.25, fitted to who won rather than to vote shares, over all 21 seasons since 2005-06 (Dec 16): at ~25 games 0.6
# claimed 48% for its leader and he won 4 of 21 (2 of the 10 it had at 50% or more); the best exponents were 1.05 at 16
# games, 1.24 at 25, 1.28 at 37 and 1.6 at 49. At ~25 games that takes the mean log loss from 3.17 to 2.74.
COY_EARLY = 1.25
EAST = {"ATL", "BOS", "BKN", "CHA", "CHI", "CLE", "DET", "IND", "MIA", "MIL", "NYK", "ORL", "PHI", "TOR", "WAS"}


def _coy_frame(stats, coaches, votes, expectations=None):
    """One row per coach who ran half or more of a team-season, with COY_FEATURES (raw and z-scored within season) and his vote share.

    expectations: preseason_expectations(); where a season has none (before 2016-17, or not given), the expectation
    is EXPECT_CARRY of last season's net rating. EXP_SOURCE says which."""
    from scipy.stats import norm
    s = stats.sort_values("SEASON").copy()
    order = sorted(s["SEASON"].unique())
    prev = {b: a for a, b in zip(order, order[1:])}
    last = s.set_index(["SEASON", "TEAM"])
    s["LAST_W_PCT"] = [last["W_PCT"].get((prev.get(x), t), np.nan) for x, t in zip(s["SEASON"], s["TEAM"])]
    s["LAST_NET"] = [last["NET"].get((prev.get(x), t), np.nan) for x, t in zip(s["SEASON"], s["TEAM"])]
    s["WIN_CHANGE"], s["NET_CHANGE"] = s["W_PCT"] - s["LAST_W_PCT"], s["NET"] - s["LAST_NET"]
    s["EXP_W_PCT"], s["EXP_SOURCE"] = norm.cdf(EXPECT_CARRY * s["LAST_NET"] / GAME_SD), "last season"
    if expectations is not None:
        e = expectations.set_index(["SEASON", "TEAM"])["EXP_W_PCT"]
        roster = pd.Series([e.get((x, tm), np.nan) for x, tm in zip(s["SEASON"], s["TEAM"])], index=s.index)
        s.loc[roster.notna(), "EXP_SOURCE"] = expectations["SOURCE"].iloc[0] if "SOURCE" in expectations else "roster"
        s["EXP_W_PCT"] = roster.fillna(s["EXP_W_PCT"])
    s["OVER_EXPECT"] = s["W_PCT"] - s["EXP_W_PCT"]
    s["CONF"] = np.where(s["TEAM"].isin(EAST), "East", "West")
    s["SEED"] = s.groupby(["SEASON", "CONF"])["W_PCT"].rank(ascending=False, method="min")
    c = coaches.copy()
    c["SHARE_G"] = c["G"] / c.groupby(["SEASON", "TEAM"])["G"].transform("sum")
    c = c[c["SHARE_G"] >= 0.5]
    on_team = set(zip(coaches["SEASON"], coaches["TEAM"], coaches["COACH"]))
    c["FIRST_YEAR"] = [float((prev.get(x), t, n) not in on_team) for x, t, n in zip(c["SEASON"], c["TEAM"], c["COACH"])]
    c["PART_SEASON"] = (c["SHARE_G"] < 0.95).astype(float)
    won = votes[votes["FINISH"] == 1]
    c["PAST_WINS"] = [float(((won["COACH"] == n) & (won["SEASON"] < x)).sum()) for x, n in zip(c["SEASON"], c["COACH"])]
    f = c.merge(s, on=["SEASON", "TEAM"], how="inner")
    v = votes.set_index(["SEASON", "COACH"])
    f["VOTE_SHARE"] = [float(v["SHARE"].get((x, n), 0.0)) for x, n in zip(f["SEASON"], f["COACH"])]
    f["FINISH"] = [v["FINISH"].get((x, n), np.nan) for x, n in zip(f["SEASON"], f["COACH"])]
    f["VOTED"] = f["SEASON"].isin(set(votes["SEASON"]))
    for k in COY_FEATURES:
        g = f.groupby("SEASON")[k]
        f[f"Z_{k}"] = ((f[k] - g.transform("mean")) / g.transform("std")).fillna(0.0)
    return f.dropna(subset=["LAST_W_PCT"]).reset_index(drop=True)


@dataclass
class COYModel:
    weights: pd.Series
    penalty: float
    temperature: float
    check: pd.DataFrame
    expectations: pd.DataFrame = None


def fit_coy_model(stats, coaches, votes, penalty=None, verbose=True, expectations=None, features=None):
    """Coach of the Year voting model: each season's vote shares as a softmax over its coaches, tested a season at a time.

    expectations: pass fetch_win_totals(), the preseason betting lines. Voters judge a coach against what was expected
    in October, and the lines are that: tested on 2005-06 to 2025-26 they pick the winner 13 of 21 and have him in the
    top three 19 of 21 (since 2016-17, all 10), against 11 and 17 with preseason_expectations (the roster forecast,
    which runs low on deep teams whose stars miss early games: Minnesota 38 wins in 2026-27 against a line of 48.5).

    check: every season predicted without seeing it, the real winner, the model's pick, the winner's rank
    and chance, and two yardsticks (the best record, the biggest improvement).
    """
    from awards import _fit_shares, _softmax
    from scipy.optimize import minimize_scalar
    features = features or list(COY_FEATURES)
    f = _coy_frame(stats, coaches, votes, expectations)
    f = f[f["VOTED"]].reset_index(drop=True)
    cols = [f"Z_{k}" for k in features]
    X = f[cols].to_numpy(float)
    seasons = sorted(f["SEASON"].unique())
    rows_of = {s: np.flatnonzero((f["SEASON"] == s).to_numpy()) for s in seasons}
    target = {s: f.loc[ix, "VOTE_SHARE"].to_numpy() / f.loc[ix, "VOTE_SHARE"].sum() for s, ix in rows_of.items()}

    def held_out(lam):
        return {s: X[rows_of[s]] @ _fit_shares(X, [rows_of[x] for x in seasons if x != s],
                                               [target[x] for x in seasons if x != s], lam) for s in seasons}
    if penalty is None:
        loss = {lam: -np.mean([target[s] @ np.log(_softmax(sc) + 1e-12) for s, sc in held_out(lam).items()]) for lam in COY_PENALTIES}
        penalty = min(loss, key=loss.get)
    scores = held_out(penalty)
    win_ix = {s: int(np.argmax(f.loc[ix, "VOTE_SHARE"].to_numpy())) for s, ix in rows_of.items()}
    temperature = float(minimize_scalar(lambda t: -sum(np.log(_softmax(t * scores[s])[win_ix[s]] + 1e-12) for s in seasons),
                                        bounds=(0.5, 5.0), method="bounded").x)
    rows = []
    for s in seasons:
        here, sc = f.loc[rows_of[s]], scores[s]
        order, win = np.argsort(-sc), win_ix[s]
        rows.append({"SEASON": s, "WINNER": here["COACH"].iloc[win], "TEAM": here["TEAM"].iloc[win],
                     "PICKED": here["COACH"].iloc[order[0]], "WINNER_RANK": int(np.flatnonzero(order == win)[0]) + 1,
                     "WIN_CHANCE": float(_softmax(temperature * sc)[win]),
                     "BEST_RECORD": here["COACH"].iloc[int(np.argmax(here["W_PCT"].to_numpy()))],
                     "MOST_IMPROVED": here["COACH"].iloc[int(np.argmax(here["WIN_CHANGE"].to_numpy()))]})
    check = pd.DataFrame(rows)
    w = pd.Series(_fit_shares(X, list(rows_of.values()), list(target.values()), penalty), index=features)
    w = w.sort_values(key=np.abs, ascending=False)
    if verbose:
        n = len(seasons)
        hit = lambda c: int((check[c] == check["WINNER"]).sum())
        print(f"\nCoach of the Year voting model: {n} seasons, penalty {penalty:g}, temperature {temperature:.2f}")
        print(f"Each season predicted without seeing it: winner picked {hit('PICKED')} of {n}, "
              f"in the top three {int((check['WINNER_RANK'] <= 3).sum())} of {n}")
        print(f"  for comparison, the best record picks the winner {hit('BEST_RECORD')}, the biggest improvement {hit('MOST_IMPROVED')}")
        print("What voters reward: " + ", ".join(f"{COY_FEATURES[k]} ({v:+.2f})" for k, v in w.head(6).items()))
    return COYModel(w, penalty, temperature, check, expectations)


def predict_coy(model, stats, coaches, votes, season, top=10):
    """Each coach's chance of Coach of the Year for `season` (stats must include it), with what pushes him up.

    A season in progress is softened by (games / 82) ** COY_EARLY: early records say much less than the fit on full
    seasons assumes. For a past day, pass stats_asof(stats, season, day)."""
    from awards import _softmax
    f = _coy_frame(stats, coaches, votes, model.expectations)
    f = f[f["SEASON"] == season].reset_index(drop=True)
    if f.empty:
        raise ValueError(f"no coaches with stats for {season}")
    Z = f[[f"Z_{k}" for k in model.weights.index]].set_axis(list(model.weights.index), axis=1)
    pull = Z * model.weights.reindex(Z.columns)
    score = pull.sum(axis=1).to_numpy()
    games = float(f["GP"].max()) if "GP" in f else 82.0
    early = 1.0 if f["VOTED"].any() else (min(max(games, 1.0), 82.0) / 82.0) ** COY_EARLY
    out = pd.DataFrame({"COACH": f["COACH"], "TEAM": f["TEAM"], "W_PCT": f["W_PCT"].round(3), "LAST_W_PCT": f["LAST_W_PCT"].round(3),
                        "EXP_W_PCT": f["EXP_W_PCT"].round(3), "OVER_EXPECT": f["OVER_EXPECT"].round(3),
                        "NET": f["NET"], "NET_CHANGE": f["NET_CHANGE"].round(1), "SEED": f["SEED"].astype(int),
                        "FIRST_YEAR": f["FIRST_YEAR"].astype(bool), "WIN_CHANCE": _softmax(early * model.temperature * score).round(3),
                        "WHY": [", ".join(COY_FEATURES[k] for k, v in r.nlargest(2).items() if v > 0.15) for _, r in pull.iterrows()]})
    if f["VOTED"].any():
        out["VOTE_SHARE"], out["FINISH"] = f["VOTE_SHARE"], f["FINISH"]
    return out.sort_values("WIN_CHANCE", ascending=False).head(top).reset_index(drop=True)


STYLE_STATS = [k for k in COACH_STATS if k not in ("ORTG", "DRTG", "NET", "MAKING", "OPP_MAKING", "HALFCOURT_PPP", "OPP_HALFCOURT_PPP")]


def style_changes(stats, season, before=None, cols=None):
    """How much each team's style changed from `before` (default: the season before) to `season`.

    Style only (shot profile, pace, play types, turnovers, rebounding: COACH_STATS less the results), each stat
    in standard deviations within its season. CHANGE is the root-mean-square move over them; BIGGEST lists the
    three largest moves (+ means more of it, e.g. more threes). Results (ratings, shot making) are left out:
    they mostly follow the players."""
    cols = cols or [c for c in STYLE_STATS if c in stats.columns]
    order = sorted(stats["SEASON"].unique())
    before = before or order[order.index(season) - 1]
    z = _z(stats[stats["SEASON"].isin([before, season])], cols).set_index(["SEASON", "TEAM"])[cols]
    d = (z.loc[season] - z.loc[before]).dropna(how="all")
    out = pd.DataFrame({"CHANGE": np.sqrt((d ** 2).mean(axis=1)).round(2),
                        "BIGGEST": [", ".join(f"{k} {v:+.1f}" for k, v in r.dropna().reindex(r.dropna().abs().sort_values(ascending=False).index[:3]).items())
                                    for _, r in d.iterrows()]})
    out.attrs.update(season=season, before=before)
    return out.join(d.round(2)).sort_values("CHANGE", ascending=False)


# ---------------------------------------------------------------- who deserves Coach of the Year

WINS_PER_POINT = 2.7                           # a point per game of margin is about 2.7 wins over 82
AGE_CURVE = True                               # expected = last rating + the typical change at his age (young players improve)


def age_curve(df_master, ratings, min_minutes=500, smooth=1):
    """Typical change in a player's rating from one season to the next, by his age in the second: Series age -> points.

    Players with min_minutes in both seasons, weighted by the smaller of the two. Ages under 20 and over 36 are
    pooled with their neighbours; a rolling mean of +-`smooth` years evens out single ages. Survivors only: a
    player who fell out of the league isn't counted, so the old-age declines are, if anything, too gentle.
    """
    from player_ranking import _regular_season
    reg = _regular_season(df_master)
    age = reg.assign(PLAYER_ID=reg["PLAYER_ID"].astype(int)).groupby(["SEASON", "PLAYER_ID"])["BBR_AGE"].max()
    seasons = sorted(ratings)
    rows = []
    for a, b in zip(seasons, seasons[1:]):
        x, y = ratings[a], ratings[b]
        both = x.index.intersection(y.index)
        both = both[(x.loc[both, "MINUTES"] >= min_minutes) & (y.loc[both, "MINUTES"] >= min_minutes)]
        rows.append(pd.DataFrame({"AGE": [age.get((b, p), np.nan) for p in both], "DELTA": (y.loc[both, "RATING"] - x.loc[both, "RATING"]).to_numpy(),
                                  "W": np.minimum(x.loc[both, "MINUTES"], y.loc[both, "MINUTES"]).to_numpy()}))
    d = pd.concat(rows).dropna()
    d["AGE"] = d["AGE"].round().clip(20, 36)
    g = d.groupby("AGE").apply(lambda t: np.average(t["DELTA"], weights=t["W"]))
    curve = g.rolling(2 * smooth + 1, center=True, min_periods=1).mean()
    curve.attrs["n"] = d.groupby("AGE").size().to_dict()
    return curve


def _team_minutes(season):
    """Every player's minutes for each team he played for that season (a traded player has a row per team)."""
    from nba_api.stats.endpoints import LeagueDashPlayerStats
    from team_stats import TEAM_ABBR
    rows = []
    for tid, abbr in TEAM_ABBR.items():
        d = cached_fetch(f"team_player_minutes_{season}_{abbr}", lambda tid=tid: LeagueDashPlayerStats(
            season=season, team_id_nullable=tid, season_type_all_star="Regular Season", per_mode_detailed="Totals",
            timeout=60).get_data_frames()[0], force_refresh=should_refresh(season, "Regular Season"))   # the season in progress moves
        time.sleep(0.4)
        rows.append(pd.DataFrame({"PLAYER_ID": d["PLAYER_ID"].astype(int), "TEAM": abbr, "GP": d["GP"], "MINUTES": d["MIN"].astype(float)}))
    return pd.concat(rows, ignore_index=True)


def coaching_excess(df_master, rating_model, seasons=None, refresh=False):
    """How much better each team played than the players it actually used: SEASON, TEAM, MARGIN, EXPECTED, EXCESS, SHRUNK.

    MARGIN    points per game better than average, adjusted for opponents and home court (team_projection's ratings)
    EXPECTED  what its players' ratings from before the season say, weighted by the minutes each actually played
              for this team (so injuries, trades and benchings are the players', not the coach's), at the fitted roster weight.
              With AGE_CURVE each rating first gets the typical change at his age (age_curve): a 21-year-old is
              expected to improve, a 34-year-old to decline. Only improvement beyond that is left for the coach. Using
              this season's own ratings instead would be circular: good coaching shows up in them.
    EXCESS    MARGIN - EXPECTED: the part the players' past ratings don't explain. Coaching, but also luck,
              young players improving, veterans declining and anything else new this season
    SHRUNK    EXCESS pulled toward 0 by how noisy it is: a season's margin carries about 13 / sqrt(games) points of
              noise, so 20 games in it is shrunk much harder than after 82
    From 2016-17 (player ratings start in 2015-16). Cached at data/coaching_excess.parquet; this season is redone each call.
    """
    import contextlib, io
    from team_projection import CURRENT, RELIABLE_MIN, SEASONS as TP_SEASONS, _centered, _known_rating, _ratings, load_games, load_or_fit_projection
    path = DATA_DIR / "coaching_excess.parquet"
    seasons = seasons or TP_SEASONS[1:]
    have = pd.read_parquet(path) if path.exists() and not refresh else pd.DataFrame(columns=["SEASON"])
    todo = [s for s in seasons if s not in set(have["SEASON"]) or s == CURRENT]
    with contextlib.redirect_stdout(io.StringIO()):
        proj = load_or_fit_projection(df_master, rating_model, max_age_days=400)
    rows = [have[~have["SEASON"].isin(todo)].drop(columns=["SHRUNK"], errors="ignore")]
    if AGE_CURVE:
        from player_ranking import _regular_season
        curve = age_curve(df_master, proj.ratings)
        reg = _regular_season(df_master)
        reg_age = reg.assign(PLAYER_ID=reg["PLAYER_ID"].astype(int)).groupby(["SEASON", "PLAYER_ID"])["BBR_AGE"].max()
    for s in todo:
        g = load_games(s)
        teams = sorted(set(g["HOME"]) | set(g["AWAY"]))
        r, _, n = _ratings(g, teams, prior_games=0.5)
        mins = _team_minutes(s)
        mins = mins[mins["MINUTES"] > 0]
        pids = mins["PLAYER_ID"].unique()
        rating = _known_rating(pids, s, proj.ratings)                    # one lookup per player; traded players have a row per team
        if AGE_CURVE:                                                    # plus the typical change at his age (none for rookies)
            ages = reg_age.reindex([(s, p) for p in pids]).to_numpy()
            known = set().union(*(set(proj.ratings[x].index[proj.ratings[x]["MINUTES"] >= RELIABLE_MIN])
                                  for x in TP_SEASONS[max(TP_SEASONS.index(s) - 2, 0):TP_SEASONS.index(s)] if x in proj.ratings))
            prior = pd.Series([p in known for p in pids], index=rating.index)      # rookies stay at ROOKIE_RATING
            bump = pd.Series(np.round(ages).clip(20, 36), index=rating.index).map(curve).fillna(0.0)
            rating = rating + bump.where(prior, 0.0)
        mins = mins.assign(R=mins["PLAYER_ID"].map(rating))
        raw = (mins["R"] * mins["MINUTES"]).groupby(mins["TEAM"]).sum() / mins.groupby("TEAM")["MINUTES"].sum() * 5
        exp = proj.roster_weight * _centered(raw.reindex(teams))
        rows.append(pd.DataFrame({"SEASON": s, "TEAM": teams, "GAMES": np.asarray(n, float), "MARGIN": np.asarray(r, float),
                                  "EXPECTED": exp.to_numpy()}))
    out = pd.concat(rows, ignore_index=True)
    out["EXCESS"] = out["MARGIN"] - out["EXPECTED"]
    out.to_parquet(path, index=False)
    # shrinkage: true spread of EXCESS = observed spread less noise, from finished seasons
    done = out[out["SEASON"] != CURRENT]
    noise = (GAME_SD ** 2 / done["GAMES"]).mean()
    true_var = max(done["EXCESS"].var() - noise, 0.0)
    out["SHRUNK"] = out["EXCESS"] * true_var / (true_var + GAME_SD ** 2 / out["GAMES"])
    out.attrs.update(true_sd=float(np.sqrt(true_var)), noise_sd_82=float(GAME_SD / np.sqrt(82)))
    return out


def deserving_coy(df_master, rating_model, coaches, stats=None, votes=None, season="2026-27", top=10, voters=None, excess=None):
    """Who has earned Coach of the Year: the most wins his team added beyond what its players explain.

    VALUE       SHRUNK excess margin (coaching_excess) in wins over an 82-game season: about 2.7 wins per point per game
    EXCESS      the same before shrinking, points per game; MARGIN and EXPECTED, its two parts
    XEFG_Z, OPP_XEFG_Z   shot quality created and allowed, in standard deviations from the league (allowed: lower is
                better). Both follow the coach when he moves (follow_the_coach), so they are shown as support, not added in
    Only coaches who ran 70% of their team's games. Nothing about the record, the preseason talk or last season:
    a team expected to be bad that wins with players who were already good gets credit for its players, not its coach.
    For a finished season VOTE_SHARE / FINISH are the real voting; this season, with voters (fit_coy_model), WIN_CHANCE.
    "Deserves" here is a choice, and the weakest of the award models. Tested 2016-17 to 2025-26, EXCESS does not
    follow the coach: when a coach moves, his old team's EXCESS predicts nothing about his new one (carryover -0.03,
    90% interval -0.47 to 0.39, 21 moves), a coaching change doesn't move it, and it barely repeats year to year even
    under the same coach (correlation 0.10). So it measures a season, not a coach: it says how far a team outplayed
    its players' past ratings this year, which coaching is part of, along with young players improving faster than
    their ratings (OKC 2022-25, San Antonio 2025-26), luck and health. Style (shot quality, three-point rate) does
    follow the coach; this measures results.
    """
    e = coaching_excess(df_master, rating_model) if excess is None else excess      # excess: a coaching_excess() to reuse
    e = e[e["SEASON"] == season]
    prim = primary_coaches(coaches)
    d = prim[prim["SEASON"] == season].merge(e, on=["SEASON", "TEAM"])
    d["VALUE"] = d["SHRUNK"] * WINS_PER_POINT
    if stats is not None:
        z = _z(stats[stats["SEASON"] == season], ["XEFG", "OPP_XEFG", "W_PCT"]).set_index("TEAM")
        d["XEFG_Z"], d["OPP_XEFG_Z"], d["W_PCT"] = d["TEAM"].map(z["XEFG"]), d["TEAM"].map(z["OPP_XEFG"]), d["TEAM"].map(stats[stats["SEASON"] == season].set_index("TEAM")["W_PCT"])
    d = d.sort_values("VALUE", ascending=False).reset_index(drop=True)
    d.insert(0, "RANK", np.arange(1, len(d) + 1))
    cols = ["RANK", "COACH", "TEAM", "W_PCT", "MARGIN", "EXPECTED", "EXCESS", "VALUE", "XEFG_Z", "OPP_XEFG_Z"]
    out = d[[c for c in cols if c in d]].round(2)
    if votes is not None and (votes["SEASON"] == season).any():
        vv = votes[votes["SEASON"] == season].set_index("COACH")
        out["VOTE_SHARE"], out["FINISH"] = out["COACH"].map(vv["SHARE"]).fillna(0.0), out["COACH"].map(vv["FINISH"])
    elif voters is not None and stats is not None:
        p = predict_coy(voters, stats, coaches, votes, season, top=100).set_index("COACH")
        out["WIN_CHANCE"] = out["COACH"].map(p["WIN_CHANCE"]).fillna(0.0)
    out.attrs.update(season=season)
    return out.head(top)


def coy_history(df_master, rating_model, coaches, votes, stats=None):
    """Every finished season since 2016-17: the Coach of the Year next to who deserved it by deserving_coy."""
    from team_projection import CURRENT, SEASONS as TP_SEASONS
    rows = []
    excess = coaching_excess(df_master, rating_model)                    # once, not once a season
    for s in [x for x in TP_SEASONS[1:] if x != CURRENT]:
        d = deserving_coy(df_master, rating_model, coaches, stats, votes, season=s, top=100, excess=excess)
        won = votes[(votes["SEASON"] == s) & (votes["FINISH"] == 1)]
        if won.empty:
            continue
        w = won["COACH"].iloc[0]
        here = d[d["COACH"] == w]
        rows.append({"SEASON": s, "WINNER": w, "DESERVED": d["COACH"].iloc[0], "DESERVED_TEAM": d["TEAM"].iloc[0],
                     "WINNER_RANK": int(here["RANK"].iloc[0]) if len(here) else None,
                     "WINNER_VALUE": float(here["VALUE"].iloc[0]) if len(here) else None, "BEST_VALUE": float(d["VALUE"].iloc[0]),
                     "RUNNER_UP": d["COACH"].iloc[1], "GAP": round(float(d["VALUE"].iloc[0] - d["VALUE"].iloc[1]), 2)})
    return pd.DataFrame(rows)
