"""How teams and players defend the pick-and-roll: Synergy's defensive play types plus the matchup data.

    from pnr_defense import *
    raw = fetch_pnr_defense()                         # Synergy, defensive PRBallHandler and PRRollman, players and teams
    pl = player_pnr_defense()                         # one row per player-season: D_PNRBH_*, D_PNRRM_*
    prof = team_pnr_profile(df_master)                # one row per team-season: how it guards the pick-and-roll
    prof[prof.SEASON == "2026-27"].sort_values("PNR_PPP")

Where the data comes from: stats.nba.com publishes Synergy's play-type numbers (the synergyplaytypes endpoint, read
with nba_api, as the offensive play types in the master already are). type_grouping "Defensive" gives the same
play types from the defense's side. Seasons from 2015-16.

Read with care: Synergy changed how it charges a defensive play in 2023-24 (ONBALL_LAST).
  - Through 2022-23 a ball-handler play went to the handler's defender: the leaders were guards (Teague, Kemba Walker
    and Lillard's defenders in 2016-17; Jrue Holiday, Derrick White in 2019-20). Then D_PNRBH is a point-of-attack
    measure: who guarded pick-and-roll handlers, how often, and what they gave up.
  - From 2023-24 it goes to the defender on the finish: the big meeting the handler in a drop (Gobert, Clingan and
    Jokic led 2025-26). Then D_PNRBH says who ends handler plays, not who guards the point of attack.
  Team totals are the same either way.

The team profile (team_pnr_profile)
  PNR_FREQ    share of opponents' possessions ending in a pick-and-roll (handler or roll man)
  PNR_PPP     points allowed per pick-and-roll possession; BH_PPP / RM_PPP for each end
  BH_TOV      share of handler possessions ending in a turnover: blitzes and hedges force more
  RM_SHARE    roll-man possessions as a share of all pick-and-roll possessions: the big's man finishing, which
              aggressive coverage on the ball gives up more of
  BIG_FINISH  share of the team's handler possessions charged to its centers (BBR C share 50%+): high in drop
              coverage, where the big meets the handler at the level of the rim. From 2023-24 only (NaN before: the
              plays went to the handler's defender then)
  SWITCH      share of opposing guards' matchup possessions guarded by the team's centers: a switching team puts its
              big on guards (matchups, from 2017-18; players traded mid-season left out)
  These describe a scheme; they don't name it. Synergy's coverage tags weren't public when this was written; from
  2025-26 they are (stats.nba.com ballscreensplayer, NBA.com "Inside the Game: Ball Screens": drop, switch, blitz,
  show, up to touch, contain, per handler-screener pair). Checked against them for 2025-26 (Dec 18, 2026), share of
  ball screens in each coverage:
    team SWITCH vs real switch       r 0.42 (top five: 2 of 5 right; OKC 3rd here, 28th real; CLE 2nd here, 25th)
    team BIG_FINISH vs real drop     r 0.07: no signal. Don't read it as drop
    team BH_TOV vs real blitz        r 0.64 (3 of the top five right)
    team PNR_PPP vs ball-screen PPP  r 0.76
    big VS_GUARD vs his switch share r 0.56 (top quarter switches 34% of screens, bottom quarter 19%)
    big BH_FIN vs his drop share     r 0.38 (top quarter drops 62%, league median big 60%)
  Cleveland 2025-26 per the tags: Allen 61% drop / 20% switch, Mobley 51% / 31%: a lean, not drop vs switch.
  For 2025-26 on, use the tags; these stay for the seasons before.

Each big's own coverage (big_coverage): the same two signals per center, so a team that mixes coverages shows which
big plays which (Cleveland 2025-26: Allen dropped more, Mobley switched more; the tags say a lean, see above). From 2023-24 (BH_FIN needs the finish charging):
  VS_GUARD    share of his matchup possessions spent on guards (switching)
  BH_FIN      handler plays charged to him per 100 matchup possessions (drop)
  each with a percentile among the season's centers with BIG_MIN_POSS+ matchup possessions (VS_GUARD_PCT, BH_FIN_PCT)

Handler exposure (handler_exposure): a point-of-attack measure that hasn't changed definition, for every season with
matchups (2017-18 on). From the matchup data (who guarded whom) and each offensive player's own Synergy PnR
ball-handler frequency (PNRBH_POSS_PCT in the master; HANDLER_FREQ+ makes him a handler):
  HX_POSS          partial possessions he spent guarding handlers; HX_PER36 the same per 36 of his minutes
  HX_SHARE         share of his matchup possessions spent on handlers
  HX_VS_EXP        points per 100 those handlers scored on him, less their rate against everyone else; HX_VS_EXP_SHRUNK
                   pulled toward 0 by HX_PRIOR_POSS

Stoppers (poa_tags, role_fit's POA_HX): pooled over STOPPER_SEASONS (this season and the two before), a non-center
with STOPPER_POOLED_MINUTES+ in the top quarter of handler possessions per 36 who held handlers to that group's median
points-vs-expected (shrunk) or better (POA_HX_VOL: the volume part alone). One season was too noisy: it tagged Collin
Sexton for 2025-26 alone and missed Quentin Grimes in 2024-25. The flag
(stopper_flag, used by trade_fit and trade_machine): a trade that takes a team's stoppers on the floor below
STOPPER_COVER, or above it. It's a description, not a cost: with the pooled tag role_fit finds no effect of going
without one (+0.4, t 0.9; the one-season tag's -0.87, t -1.9, didn't survive the tightening).
"""
import contextlib
import io

import numpy as np
import pandas as pd

from nba_viz_utils import _fetch_synergy, cached_fetch, norm_name

__all__ = ["fetch_pnr_defense", "player_pnr_defense", "team_pnr_profile", "big_coverage", "handler_exposure", "poa_tags",
           "current_stoppers", "stopper_cover", "stopper_flag", "SEASONS", "ONBALL_LAST"]

SEASONS = [f"{y}-{str(y + 1)[2:]}" for y in range(2015, 2027)]
PLAY_TYPES = {"PRBallHandler": "PNRBH", "PRRollman": "PNRRM"}
CURRENT = SEASONS[-1]
HANDLER_FREQ = 0.25              # an offensive player who uses 25%+ of his possessions as the PnR ball handler
HX_PRIOR_POSS = 300              # possessions of league-average defense mixed into HX_VS_EXP_SHRUNK
ONBALL_LAST = "2022-23"          # the last season Synergy charged a defensive handler play to the handler's defender
STOPPER_MIN_MINUTES = 500        # minutes in a season before handler exposure can make him a stopper
STOPPER_COVER = 0.25             # a team "has" a stopper when one is on the floor at least this share of the time
STOPPER_SEASONS = 3              # seasons pooled for the stopper tag: this one and the two before
STOPPER_POOLED_MINUTES = 1000    # minutes over those seasons before he can be tagged
BIG_MIN_POSS = 250               # matchup possessions before a center gets his own coverage split


def fetch_pnr_defense(seasons=SEASONS, season_type="Regular Season", force_current=True):
    """Synergy's defensive PRBallHandler and PRRollman rows, players and teams, stacked: WHO ('Player'/'Team'), PLAY,
    SEASON and Synergy's columns (POSS, PTS, PPP, TOV_POSS_PCT, ...). Finished seasons come from the cache."""
    out = []
    for s in seasons:
        for who in ("Player", "Team"):
            for pt, short in PLAY_TYPES.items():
                name = f"synergy_def_{pt}_{who}_{s}_{season_type.replace(' ', '_')}"
                with contextlib.redirect_stdout(io.StringIO()):
                    d = cached_fetch(name, lambda: _fetch_synergy(pt, s, who, "Totals", season_type, "defensive"),
                                     force_refresh=force_current and s == CURRENT)
                if d is None or d.empty:
                    continue
                out.append(d.assign(WHO=who, PLAY=short, SEASON=s))
    return pd.concat(out, ignore_index=True)


def player_pnr_defense(raw=None):
    """One row per player-season (team totals for traded players combined): D_PNRBH_POSS / _PTS / _PPP / _TOV and the
    same for D_PNRRM. Remember: charged to the defender on the finish (module notes)."""
    raw = fetch_pnr_defense() if raw is None else raw
    p = raw[raw["WHO"] == "Player"].copy()
    p["TOV"] = p["TOV_POSS_PCT"] * p["POSS"]
    g = p.groupby(["SEASON", "PLAYER_ID", "PLAY"])[["POSS", "PTS", "TOV"]].sum().unstack("PLAY").fillna(0)
    out = pd.DataFrame(index=g.index)
    for short in PLAY_TYPES.values():
        poss = g[("POSS", short)] if ("POSS", short) in g else 0.0
        out[f"D_{short}_POSS"] = poss
        out[f"D_{short}_PTS"] = g[("PTS", short)]
        out[f"D_{short}_PPP"] = g[("PTS", short)] / poss.where(poss > 0)
        out[f"D_{short}_TOV"] = g[("TOV", short)] / poss.where(poss > 0)
    names = p.drop_duplicates(["SEASON", "PLAYER_ID"]).set_index(["SEASON", "PLAYER_ID"])["PLAYER_NAME"]
    out.insert(0, "PLAYER_NAME", names.reindex(out.index).to_numpy())
    return out.reset_index()


def _centers(season):
    """Normalised names of players who play mainly center that season (BBR C share 50%+)."""
    import bbref_stats as B
    with contextlib.redirect_stdout(io.StringIO()):
        pos = B.fetch_positions(int(season[:4]) + 1)
    return set(pos.loc[pos["C_PCT"] >= 0.5, "PLAYER"].map(norm_name)), \
        set(pos.loc[(pos["PG_PCT"] + pos["SG_PCT"]) >= 0.5, "PLAYER"].map(norm_name))


def _switch_rates(df_master, seasons):
    """SWITCH per team-season from the matchup data (module notes)."""
    from matchups import load_matchups
    f = df_master.reset_index()
    f = f[f["SEASON_TYPE"] == "Regular Season"]
    if "TEAM_COUNT" in f:
        f = f[f["TEAM_COUNT"].fillna(1) == 1]
    rows = []
    for s in seasons:
        try:
            m = load_matchups(s)
        except FileNotFoundError:
            continue
        centers, guards = _centers(s)
        x = f[f["SEASON"] == s].drop_duplicates("PLAYER_ID")
        team = pd.Series(x["TEAM_ABBREVIATION"].to_numpy(), index=x["PLAYER_ID"].astype("int64"))
        m = m.assign(DEF_TEAM=m["DEF_PLAYER_ID"].astype("int64").map(team),
                     BIG=m["DEF_PLAYER_NAME"].map(norm_name).isin(centers),
                     GUARD=m["OFF_PLAYER_NAME"].map(norm_name).isin(guards))
        m = m[m["GUARD"] & m["DEF_TEAM"].notna()]
        r = (m["PARTIAL_POSS"] * m["BIG"]).groupby(m["DEF_TEAM"]).sum() / m.groupby("DEF_TEAM")["PARTIAL_POSS"].sum()
        rows.append(pd.DataFrame({"SEASON": s, "TEAM": r.index, "SWITCH": r.to_numpy()}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["SEASON", "TEAM", "SWITCH"])


def team_pnr_profile(df_master=None, raw=None):
    """One row per team-season: PNR_FREQ, PNR_PPP, BH_PPP, RM_PPP, BH_TOV, RM_SHARE, BIG_FINISH, SWITCH (module notes),
    each also as a within-season rank (1 = most)."""
    raw = fetch_pnr_defense() if raw is None else raw
    t = raw[raw["WHO"] == "Team"].copy()
    t["TOV"] = t["TOV_POSS_PCT"] * t["POSS"]
    t["ALL"] = t["POSS"] / t["POSS_PCT"]                              # the opponents' possessions it's a share of
    g = t.pivot_table(index=["SEASON", "TEAM_ABBREVIATION"], columns="PLAY", values=["POSS", "PTS", "TOV", "ALL"],
                      aggfunc="sum")
    out = pd.DataFrame(index=g.index)
    bh, rm = g[("POSS", "PNRBH")], g[("POSS", "PNRRM")]
    out["PNR_FREQ"] = (bh + rm) / g[("ALL", "PNRBH")]
    out["PNR_PPP"] = (g[("PTS", "PNRBH")] + g[("PTS", "PNRRM")]) / (bh + rm)
    out["BH_PPP"], out["RM_PPP"] = g[("PTS", "PNRBH")] / bh, g[("PTS", "PNRRM")] / rm
    out["BH_TOV"] = g[("TOV", "PNRBH")] / bh
    out["RM_SHARE"] = rm / (bh + rm)
    out = out.reset_index().rename(columns={"TEAM_ABBREVIATION": "TEAM"})

    p = raw[(raw["WHO"] == "Player") & (raw["PLAY"] == "PNRBH")].copy()
    fin = []
    for s, x in p.groupby("SEASON"):
        try:
            centers, _ = _centers(s)
        except Exception:
            continue
        big = x["PLAYER_NAME"].map(norm_name).isin(centers)
        r = (x["POSS"] * big).groupby(x["TEAM_ABBREVIATION"]).sum() / x.groupby("TEAM_ABBREVIATION")["POSS"].sum()
        fin.append(pd.DataFrame({"SEASON": s, "TEAM": r.index, "BIG_FINISH": r.to_numpy()}))
    out = out.merge(pd.concat(fin), on=["SEASON", "TEAM"], how="left")
    out.loc[out["SEASON"] <= ONBALL_LAST, "BIG_FINISH"] = np.nan
    if df_master is not None:
        out = out.merge(_switch_rates(df_master, out["SEASON"].unique()), on=["SEASON", "TEAM"], how="left")
    for c in [c for c in ["PNR_FREQ", "PNR_PPP", "BH_TOV", "RM_SHARE", "BIG_FINISH", "SWITCH"] if c in out]:
        out[c + "_RANK"] = out.groupby("SEASON")[c].rank(ascending=False, method="min")
    return out.sort_values(["SEASON", "TEAM"]).reset_index(drop=True)


def big_coverage(df_master, season=CURRENT, raw=None):
    """One row per center with BIG_MIN_POSS+ matchup possessions in `season`: TEAM (his master team), POSS, VS_GUARD,
    BH_FIN and their percentiles among those centers (module notes)."""
    from matchups import load_matchups
    if season <= ONBALL_LAST:
        raise ValueError(f"BH_FIN needs Synergy's finish charging, from {SEASONS[SEASONS.index(ONBALL_LAST) + 1]}")
    raw = fetch_pnr_defense() if raw is None else raw
    centers, guards = _centers(season)
    m = load_matchups(season)
    m = m[m["PARTIAL_POSS"] > 0].assign(G=lambda x: x["OFF_PLAYER_NAME"].map(norm_name).isin(guards))
    m["PID"] = m["DEF_PLAYER_ID"].astype("int64")
    g = m.groupby("PID")
    out = pd.DataFrame({"PLAYER_NAME": g["DEF_PLAYER_NAME"].last(), "POSS": g["PARTIAL_POSS"].sum(),
                        "VS_GUARD": (m["PARTIAL_POSS"] * m["G"]).groupby(m["PID"]).sum() / g["PARTIAL_POSS"].sum()})
    out = out[out["PLAYER_NAME"].map(norm_name).isin(centers) & (out["POSS"] >= BIG_MIN_POSS)]
    bh = raw[(raw["WHO"] == "Player") & (raw["PLAY"] == "PNRBH") & (raw["SEASON"] == season)]
    bh = bh.groupby(bh["PLAYER_ID"].astype("int64"))["POSS"].sum()
    out["BH_FIN"] = 100 * bh.reindex(out.index).fillna(0) / out["POSS"]
    for c in ("VS_GUARD", "BH_FIN"):
        out[c + "_PCT"] = out[c].rank(pct=True)
    f = df_master.reset_index()
    f = f[(f["SEASON"] == season) & (f["SEASON_TYPE"] == "Regular Season")].drop_duplicates("PLAYER_ID", keep="last")
    out.insert(0, "TEAM", pd.Series(f["TEAM_ABBREVIATION"].to_numpy(), index=f["PLAYER_ID"].astype("int64")).reindex(out.index))
    return out.rename_axis("PLAYER_ID").reset_index().sort_values(["TEAM", "POSS"], ascending=[True, False])


def handler_exposure(df_master, seasons=None, season_type="Regular Season"):
    """One row per defender-season: HX_POSS, HX_PER36, HX_SHARE, HX_VS_EXP, HX_VS_EXP_SHRUNK (module notes)."""
    from matchups import load_matchups
    f = df_master.reset_index()
    f = f[f["SEASON_TYPE"] == season_type].copy()
    f["PLAYER_ID"] = f["PLAYER_ID"].astype("int64")
    m = load_matchups(seasons, season_type=season_type)
    m = m[m["PARTIAL_POSS"] > 0]
    rows = []
    for s, x in m.groupby("SEASON"):
        g = f[f["SEASON"] == s].drop_duplicates("PLAYER_ID").set_index("PLAYER_ID")
        freq = x["OFF_PLAYER_ID"].astype("int64").map(g["PNRBH_POSS_PCT"]).fillna(0.0)
        x = x.assign(HANDLER=freq >= HANDLER_FREQ)
        off = x.groupby("OFF_PLAYER_ID")[["PLAYER_PTS", "PARTIAL_POSS"]].sum()
        pts_o = x["OFF_PLAYER_ID"].map(off["PLAYER_PTS"]) - x["PLAYER_PTS"]
        poss_o = x["OFF_PLAYER_ID"].map(off["PARTIAL_POSS"]) - x["PARTIAL_POSS"]
        league = off["PLAYER_PTS"].sum() / off["PARTIAL_POSS"].sum()
        x["EXP_PTS"] = (pts_o / poss_o).where(poss_o >= 200, league) * x["PARTIAL_POSS"]
        h = x[x["HANDLER"]]
        by = h.groupby("DEF_PLAYER_ID")
        out = pd.DataFrame({"HX_POSS": by["PARTIAL_POSS"].sum(),
                            "HX_VS_EXP": (by["PLAYER_PTS"].sum() - by["EXP_PTS"].sum()) / by["PARTIAL_POSS"].sum() * 100})
        out["HX_SHARE"] = out["HX_POSS"] / x.groupby("DEF_PLAYER_ID")["PARTIAL_POSS"].sum().reindex(out.index)
        mins = (g["MIN"] * g["GP"]).reindex(out.index.astype("int64"))
        out["HX_PER36"] = out["HX_POSS"].to_numpy() / mins.where(mins > 0).to_numpy() * 36
        out["HX_VS_EXP_SHRUNK"] = out["HX_VS_EXP"] * out["HX_POSS"] / (out["HX_POSS"] + HX_PRIOR_POSS)
        out = out.reset_index().rename(columns={"DEF_PLAYER_ID": "PLAYER_ID"})
        out["PLAYER_ID"] = out["PLAYER_ID"].astype("int64")
        out["PLAYER_NAME"] = out["PLAYER_ID"].map(g["PLAYER_NAME"])
        out.insert(0, "SEASON", s)
        rows.append(out)
    return pd.concat(rows, ignore_index=True)


def poa_tags(df_master, hx=None, seasons=None):
    """Per player-season: POA_HX and POA_HX_VOL (module notes) from STOPPER_SEASONS pooled (this season and the two
    before, the ones hx covers), for each of `seasons` (default: every season in hx). A player needs this season's
    games to be tagged. POA_HX1 is the old one-season tag (Sexton's 2025-26 was one of those)."""
    hx = handler_exposure(df_master) if hx is None else hx
    f = df_master.reset_index()
    f = f[f["SEASON_TYPE"] == "Regular Season"].drop_duplicates(["SEASON", "PLAYER_ID"]).copy()
    f["PLAYER_ID"] = f["PLAYER_ID"].astype("int64")
    mins = (f["MIN"] * f["GP"]).set_axis(pd.MultiIndex.from_frame(f[["SEASON", "PLAYER_ID"]]))
    names = f.set_index(["SEASON", "PLAYER_ID"])["PLAYER_NAME"]
    hx = hx.copy()
    key = pd.MultiIndex.from_frame(hx[["SEASON", "PLAYER_ID"]].astype({"PLAYER_ID": "int64"}))
    hx["MINS"] = mins.reindex(key).to_numpy()
    hx["PV"] = hx["HX_VS_EXP"] * hx["HX_POSS"]
    have = sorted(hx["SEASON"].unique())
    out = []
    for s in seasons or have:
        centers, _ = _centers(s)
        x = hx[hx["SEASON"] == s].copy()
        x["name"] = x["PLAYER_ID"].map(names.xs(s)).fillna(x["PLAYER_NAME"]).map(norm_name)
        # the old one-season tag, kept for comparison
        pool = ~x["name"].isin(centers) & (x["MINS"] >= STOPPER_MIN_MINUTES) & x["HX_PER36"].notna()
        vol1 = pool & (x["HX_PER36"] >= x.loc[pool, "HX_PER36"].quantile(0.75))
        x["POA_HX1"] = vol1 & (x["HX_VS_EXP_SHRUNK"] <= x.loc[vol1, "HX_VS_EXP_SHRUNK"].median())
        # pooled: possessions, minutes and points-vs-expected over this season and the two before
        win = [w for w in have if int(s[:4]) - STOPPER_SEASONS < int(w[:4]) <= int(s[:4])]
        q = hx[hx["SEASON"].isin(win) & (hx["MINS"] > 0)].groupby("PLAYER_ID")[["HX_POSS", "MINS", "PV"]].sum()
        q["PER36"] = q["HX_POSS"] / q["MINS"] * 36
        q["VS"] = q["PV"] / (q["HX_POSS"] + HX_PRIOR_POSS)
        q = q.reindex(x["PLAYER_ID"])
        q["center"] = x["name"].isin(centers).to_numpy()
        pool = ~q["center"] & (q["MINS"] >= STOPPER_POOLED_MINUTES) & q["PER36"].notna()
        vol = pool & (q["PER36"] >= q.loc[pool, "PER36"].quantile(0.75))
        x["POA_HX_VOL"] = vol.to_numpy()
        x["POA_HX"] = (vol & (q["VS"] <= q.loc[vol, "VS"].median())).to_numpy()
        x["HX_PER36_POOLED"], x["HX_VS_EXP_POOLED"] = q["PER36"].to_numpy(), q["VS"].to_numpy()
        out.append(x[["SEASON", "PLAYER_ID", "name", "POA_HX", "POA_HX_VOL", "POA_HX1",
                      "HX_PER36_POOLED", "HX_VS_EXP_POOLED"]])
    return pd.concat(out, ignore_index=True)


def current_stoppers(df_master, season=CURRENT):
    """{normalised name: why} for this season's stoppers: the pooled tag (this season and the two before), or last
    season's for a player who hasn't played this season yet."""
    y = int(season[:4])
    lab = [f"{z}-{str(z + 1)[2:]}" for z in range(y - STOPPER_SEASONS, y + 1)]
    tags = poa_tags(df_master, handler_exposure(df_master, seasons=lab), seasons=lab[-2:])
    now, last = tags[tags["SEASON"] == season], tags[tags["SEASON"] == lab[-2]]
    out = {n: season for n in now.loc[now["POA_HX"], "name"]}
    out.update({n: lab[-2] for n in last.loc[last["POA_HX"], "name"] if n not in set(now["name"])})
    return out


def stopper_cover(rot, stoppers, team, out=(), into=()):
    """Stoppers on the floor, on average, for `team` after sending `out` and taking `into`: 5 x their share of the
    healthy rotation's usual minutes (rot: team_projection.rotations with a normalised `name` column)."""
    ks_out, ks_in = {norm_name(k) for k in out}, {norm_name(k) for k in into}
    r = rot[((rot["TEAM"] == team) & ~rot["name"].isin(ks_out)) | rot["name"].isin(ks_in)].drop_duplicates("name")
    tot = r["WANTED"].sum()
    return 5 * r.loc[r["name"].isin(set(stoppers)), "WANTED"].sum() / tot if tot > 0 else 0.0


def stopper_flag(rot, stoppers, team, out=(), into=()):
    """A note when the trade takes `team` below STOPPER_COVER stoppers on the floor, or lifts it above; else ''."""
    before, after = stopper_cover(rot, stoppers, team), stopper_cover(rot, stoppers, team, out, into)
    if before >= STOPPER_COVER > after:
        return f"{team} loses its PnR stopper"
    if before < STOPPER_COVER <= after:
        return f"{team} gains a PnR stopper"
    return ""
