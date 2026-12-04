"""Does lineup fit matter beyond the players' ratings? Team margins against role coverage, 2017-18 to 2025-26.

    from role_fit import *
    t = role_table(df_master, model)                 # one row per team-season: MOV, PRED, and role coverage
    tp = role_table(df_master, model, ends=PNR_ENDS, pnr=player_pnr_defense())   # with POA_PNR (2016-17 to 2023-24)
    fit_test(tp, features=["POA_PNR", "NO_POA_PNR"])
    fit_test(t)                                      # each role's effect on margin beyond PRED, and out-of-sample error
    fit_test(t, min_known=0.8)                       # only teams whose minutes are mostly known players

Roles, per player-season (from the season before, forward=True)
  POA    point-of-attack defender: a guard (Basketball-Reference's PG+SG share 50%+) in the league's top quarter of
         MU_DIFFICULTY_PER_100 (the quality of the players he's assigned to), with 300+ defensive possessions
  POA_GOOD  a POA defender who also held those assignments to no more than expected (MU_PTS_VS_EXP_PER_100 <= 0):
         MU_DIFFICULTY says who he guards, not how well, and on a team without a stopper someone still draws the
         top assignment
  POA_PNR  a guard who defended pick-and-roll handlers a lot (top quarter of guards per 36, 500+ minutes) and held
         them to the guards' median points per possession or better: Synergy's defensive play types (pnr_defense),
         2015-16 to 2022-23 only, when a handler play was still charged to the handler's defender
  HIDE   hidden defender: bottom quarter of MU_DIFFICULTY_PER_100, centers (BBR C share 50%+) left out: a center on
         the weakest scorer is usually the roaming rim protector, by design
  C_PCT  his share of minutes at center (BBR)
Team coverage: POA, POA_GOOD and HIDE as the average number of them on the floor (minutes-weighted, x5); SMALL, the share of
the team's center minutes played by players who are not mainly centers. PRED is the minutes-weighted rating x5.

forward=True (the default) is the test that matters for trades: last season's ratings and roles, this season's
minutes, this season's margin. Same-season ratings (forward=False) come from a plus-minus-informed target, so they
can soak up fit; forward ones can't. Players traded mid-season are left out (no per-team minutes), so KNOWN is the
share of a team's minutes that are counted.

Findings (Dec 2026; 240 team-seasons forward, 270 same-season)
  - Nothing beats the ratings out of sample. With last season's ratings, adding any role (POA, no POA at all, HIDE,
    SMALL, or all three) makes the leave-one-season-out error slightly worse (3.66 to 3.67-3.69 points of margin).
  - No point-of-attack defender on the floor costs nothing measurable: +0.0 points (se 0.5); with stoppers who held
    their assignments (POA_GOOD), -0.15 (se 0.5). That rules out a cost of much more than a point of margin (about
    2.5 wins); a smaller one can't be seen in 240 seasons. Not seeing it isn't proof it's absent: the role is measured
    from regular-season matchup tracking, and a stopper may matter most in the playoffs, which this doesn't test.
  - Pick-and-roll stoppers (POA_PNR, 240 team-seasons 2016-17 to 2023-24): the one representation with a signal.
    The 70% of teams with no capable one on the floor a quarter of the time did -0.9 points worse than their ratings
    (t -1.9), and it cuts the out-of-sample error a little (3.251 to 3.240). But among teams with mostly known minutes
    it shrinks to -0.4 (t -0.8) and stops helping. Suggestive, about 2 wins if real; not enough yet to put in the
    model. The matchup-based POA tags (assignment, not the pick-and-roll) found nothing, so how the role is measured
    matters.
  - Hidden defenders (centers left out): -0.6 points per extra one on the floor (t -1.6), the expected direction, but
    it doesn't help out of sample and is gone among teams with mostly known minutes. Not enough to build on.
  - Small ball: no effect (-0.1, se 1.0). Real teams cover the 5 with forwards often enough that it doesn't show.
    trade_fit's MIN_C_MINUTES is a guardrail, not a finding: it only blocks rosters thinner at center than any team
    has (26 minutes after the Horford version of MPJ to Golden State, against a league low of 39).
  - Same season: nothing either (POA -0.1, se 0.25), and among well-covered teams the hints have the wrong sign
    (more POA defenders, worse margin), likely because the rating already credits MU_DIFFICULTY player by player.
  So the matchup cost of a lineup like Curry-Porter-Butler-Lendeborg-a center stays a note on the trade, not a number
  in the model.
"""
import contextlib
import io

import numpy as np
import pandas as pd

import bbref_stats as B
import team_projection as TP
from nba_viz_utils import norm_name
from pnr_defense import ONBALL_LAST

__all__ = ["role_table", "fit_test"]

FIRST_END = 2018                 # the first season with matchup data (2017-18)
PNR_ENDS = range(2017, 2025)     # POA_PNR forward: roles from 2015-16 .. 2022-23 (pnr_defense.ONBALL_LAST)
MIN_PNR_POSS = 100               # handler possessions defended before his points per possession count
MIN_DEF_POSS = 300
FEATURES = ["POA", "NO_POA", "POA_GOOD", "NO_POA_GOOD", "HIDE", "HIDE_HI", "SMALL", "SMALL_HI"]


def _label(end):
    return f"{end - 1}-{str(end)[2:]}"


def _roles(df, model, end, pnr=None):
    """One season's players: RATING and the role tags, by PLAYER_ID. pnr: pnr_defense.player_pnr_defense() rows, for
    POA_PNR (seasons up to pnr_defense.ONBALL_LAST; NaN after)."""
    s = _label(end)
    with contextlib.redirect_stdout(io.StringIO()):
        rt, pos = TP._season_ratings(df, model, s), B.fetch_positions(end)
    d = df.reset_index()
    d = d[(d["SEASON"] == s) & (d["SEASON_TYPE"] == "Regular Season")].copy()
    d["PLAYER_ID"] = d["PLAYER_ID"].astype(int)
    d = d.join(rt["RATING"], on="PLAYER_ID")
    pos = pos.assign(name=pos["PLAYER"].map(norm_name)).drop_duplicates("name").set_index("name")
    for c in B.POSITION_COLS:
        d[c] = d["PLAYER_NAME"].map(norm_name).map(pos[c])
    ok = d["MU_DEF_POSS"] >= MIN_DEF_POSS
    hi, lo = d.loc[ok, "MU_DIFFICULTY_PER_100"].quantile([0.75, 0.25])
    guard = (d["PG_PCT"].fillna(0) + d["SG_PCT"].fillna(0)) >= 0.5
    d["POA"] = guard & ok & (d["MU_DIFFICULTY_PER_100"] >= hi)
    center = d["C_PCT"].fillna(0) >= 0.5
    d["HIDE"] = ok & ~center & (d["MU_DIFFICULTY_PER_100"] <= lo)          # a roaming rim protector isn't hidden
    # a stopper who stops: POA and allowing no more than expected on those assignments (MU_PTS_VS_EXP_PER_100 <= 0)
    d["POA_GOOD"] = d["POA"] & (d["MU_PTS_VS_EXP_PER_100"] <= 0)
    d["POA_PNR"] = np.nan
    if pnr is not None and s <= ONBALL_LAST:
        x = pnr[pnr["SEASON"] == s].groupby("PLAYER_ID")[["D_PNRBH_POSS", "D_PNRBH_PTS"]].sum()
        d = d.join(x, on="PLAYER_ID")
        mins = d["MIN"] * d["GP"]
        d["PNR_RATE"] = d["D_PNRBH_POSS"].fillna(0) / mins.where(mins > 0) * 36
        d["PNR_PPP"] = d["D_PNRBH_PTS"] / d["D_PNRBH_POSS"].where(d["D_PNRBH_POSS"] >= MIN_PNR_POSS)
        pool = guard & (mins >= 500)
        hi_rate, med_ppp = d.loc[pool, "PNR_RATE"].quantile(0.75), d.loc[pool, "PNR_PPP"].median()
        # a guard who takes the handler a lot (top quarter, per 36) and holds him to the guards' median or better
        d["POA_PNR"] = (pool & (d["PNR_RATE"] >= hi_rate) & (d["PNR_PPP"] <= med_ppp)).astype(float)
    return d.drop_duplicates("PLAYER_ID").set_index("PLAYER_ID")[["RATING", "POA", "POA_GOOD", "POA_PNR", "HIDE", "C_PCT"]]


def role_table(df_master, model, forward=True, ends=None, pnr=None):
    """One row per team-season: MOV (margin per game), PRED, KNOWN, POA, HIDE, SMALL (see the module notes).
    pnr (pnr_defense.player_pnr_defense()) adds POA_PNR; for it pass ends=PNR_ENDS (its seasons, forward)."""
    last = int(df_master.index.get_level_values("SEASON").max()[:4]) + (0 if forward else 1)
    ends = ends or range(FIRST_END + (1 if forward else 0), last + 1)
    cache, rows = {}, []
    d_all = df_master.reset_index()
    d_all = d_all[d_all["SEASON_TYPE"] == "Regular Season"]
    for end in ends:
        src = end - 1 if forward else end
        if src not in cache:
            cache[src] = _roles(df_master, model, src, pnr)
        s = _label(end)
        with contextlib.redirect_stdout(io.StringIO()):
            g = TP.load_games(s)
        mov = pd.concat([g.set_index("HOME")["MARGIN"], -g.set_index("AWAY")["MARGIN"]]).groupby(level=0).mean()
        d = d_all[d_all["SEASON"] == s].copy()
        d["PLAYER_ID"], d["MINS"] = d["PLAYER_ID"].astype(int), d["MIN"] * d["GP"]
        if "TEAM_COUNT" in d:
            d = d[d["TEAM_COUNT"].fillna(1) == 1]
        d = d.join(cache[src], on="PLAYER_ID")
        for team, x in d.groupby("TEAM_ABBREVIATION"):
            k = x[x["RATING"].notna()]
            if team not in mov.index or k.empty:
                continue
            w, c = k["MINS"], k["C_PCT"].fillna(0)
            tot, cm = w.sum(), w * c
            rows.append({"SEASON": s, "TEAM": team, "MOV": mov[team], "PRED": 5 * (k["RATING"] * w).sum() / tot,
                         "KNOWN": tot / x["MINS"].sum(), "POA": 5 * w[k["POA"].astype(bool)].sum() / tot,
                         "POA_GOOD": 5 * w[k["POA_GOOD"].astype(bool)].sum() / tot,
                         "POA_PNR": 5 * (w * k["POA_PNR"]).sum() / tot if k["POA_PNR"].notna().any() else np.nan,
                         "HIDE": 5 * w[k["HIDE"].astype(bool)].sum() / tot,
                         "SMALL": cm[c < 0.5].sum() / max(cm.sum(), 1e-9)})
    t = pd.DataFrame(rows)
    t["NO_POA"] = (t["POA"] < 0.25).astype(float)       # a stopper on the floor under a quarter of the time
    t["NO_POA_GOOD"] = (t["POA_GOOD"] < 0.25).astype(float)
    t["NO_POA_PNR"] = (t["POA_PNR"] < 0.25).astype(float).where(t["POA_PNR"].notna())
    t["HIDE_HI"] = (t["HIDE"] >= 1.0).astype(float)     # a hidden defender on the floor at all times, on average
    t["SMALL_HI"] = (t["SMALL"] >= 0.25).astype(float)  # a quarter of center minutes from non-centers
    return t


def _ols(y, X):
    X = np.column_stack([np.ones(len(X)), X])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    inv = np.linalg.inv(X.T @ X)
    return b, np.sqrt(np.diag(inv @ (X.T * e ** 2) @ X @ inv))        # robust (HC0) standard errors


def _loso(t, cols):
    """Leave-one-season-out root mean squared error of MOV."""
    err = []
    for s in t["SEASON"].unique():
        tr, te = t[t["SEASON"] != s], t[t["SEASON"] == s]
        b, _ = _ols(tr["MOV"].to_numpy(), tr[cols].to_numpy())
        err.append(te["MOV"].to_numpy() - np.column_stack([np.ones(len(te)), te[cols].to_numpy()]) @ b)
    return float(np.sqrt(np.mean(np.concatenate(err) ** 2)))


def fit_test(t, min_known=0.0, features=FEATURES):
    """Each role's coefficient on MOV beyond PRED (points of margin), its t, and the out-of-sample error with it
    against PRED alone (LOSO_RMSE vs BASE_RMSE: lower is better)."""
    t = t[t["KNOWN"] >= min_known]
    base = _loso(t, ["PRED"])
    rows = []
    for f in list(features) + ["POA+HIDE+SMALL"]:
        cols = ["PRED"] + (["POA", "HIDE", "SMALL"] if f == "POA+HIDE+SMALL" else [f])
        b, se = _ols(t["MOV"].to_numpy(), t[cols].to_numpy())
        rows.append({"ROLE": f, "COEF": b[2] if len(cols) == 2 else np.nan, "SE": se[2] if len(cols) == 2 else np.nan,
                     "T": b[2] / se[2] if len(cols) == 2 else np.nan, "LOSO_RMSE": _loso(t, cols), "BASE_RMSE": base})
    out = pd.DataFrame(rows).set_index("ROLE").round(3)
    out.attrs["n"] = len(t)
    return out
