"""Who guarded whom: NBA.com's season matchup data, and what it says about each defender.

    from matchups import *
    fetch_matchups("2025-26")                    # one season, every defender-offensive player pair -> data/matchups/
    fetch_matchups(SEASONS_AVAILABLE)            # every season the endpoint has (about 15 seconds each)
    md = matchup_defense()                       # one row per defender per season, every saved season
    python3 pipeline/matchups.py 2025-26 2026-27

The data (leagueseasonmatchups): one row per (offensive player, defender, season), from player tracking. A
possession is split between defenders by the time each guarded the ball handler's man, so PARTIAL_POSS adds up
across defenders. PLAYER_PTS is what the offensive player scored in that time.

What matchup_defense works out for each defender-season
  DEF_POSS       partial possessions he guarded someone
  DIFFICULTY     how dangerous the players he guarded were: the possession-weighted average of their scoring
                 rate (points per 100 partial possessions over the whole season, everyone who guarded them), less
                 the league average that season. A stopper on the other team's best scorer is high; a player
                 hidden on a non-shooter is low. Lower is easier.
  PTS_VS_EXP     points per 100 possessions he allowed, against what those same players scored on everyone else
                 (each one's rate with this defender left out). Negative is good defense. Noisy: see SHRUNK.
  PTS_VS_EXP_SHRUNK  the same, pulled toward 0 by PRIOR_POSS possessions of league-average defense, so a small
                 sample can't look elite or awful.
  MATCHUP_HT     possession-weighted height (inches) of the players he guarded: his role on defense
  PTS_VS_ROLE    PTS_VS_EXP less what defenders with the same MATCHUP_HT allowed that season (a weighted quadratic).
                 Matchup points are charged unevenly by role: a big contesting at the rim is charged with the
                 finish, a guard rarely is, so raw PTS_VS_EXP mostly says who guards centers.
                 PTS_VS_ROLE_SHRUNK pulls it toward 0 like PTS_VS_EXP_SHRUNK.
  TOP_SHARE      share of his possessions spent on the opponent's best scorers (the top TOP_N per team by rate)

Read with care: matchups are assigned by the tracking system, and switches, help and zone make "his man" fuzzy.
Points allowed in a matchup depend on teammates too. These are inputs to test, not verdicts.
"""
import sys
import time

import numpy as np
import pandas as pd
from nba_api.stats.endpoints import LeagueSeasonMatchups

import nba_viz_utils  # noqa: F401  (installs the x-nba-stats headers on NBAStatsHTTP)
from nba_viz_utils import ACTIVE_SEASON, ACTIVE_SEASON_TYPE, DATA_DIR

__all__ = ["fetch_matchups", "load_matchups", "matchup_defense", "add_matchups", "MASTER_COLS", "SEASONS_AVAILABLE"]

FOLDER = DATA_DIR / "matchups"
SEASONS_AVAILABLE = [f"{y}-{str(y + 1)[2:]}" for y in range(2017, 2027)]     # tracking matchups start in 2017-18
PRIOR_POSS = 1000      # possessions of league-average defense mixed into PTS_VS_EXP_SHRUNK. A judgment; to be tuned
MIN_OFF_POSS = 200     # offensive players guarded less than this all season get the league-average rate
TOP_N = 2              # "best scorers": the top TOP_N per team by scoring rate (TOP_SHARE)


def _heights():
    """Height in inches by player id, from bio_registry (the latest listing)."""
    b = pd.read_parquet(DATA_DIR / "bio_registry.parquet").sort_values("SEASON").drop_duplicates("PLAYER_ID", keep="last")
    return pd.Series(b["HT_INCHES"].to_numpy(), index=b["PLAYER_ID"].astype("int64"))


def _path(season, season_type):
    return FOLDER / f"matchups_{season}_{season_type.replace(' ', '_').lower()}.parquet"


def fetch_matchups(seasons=ACTIVE_SEASON, season_type=ACTIVE_SEASON_TYPE, pause=2.0, retries=3):
    """Fetch and save the league's season matchups for one season or a list. Returns {season: rows saved}.
    A season that fails or comes back empty is skipped and its saved file left as it was."""
    FOLDER.mkdir(parents=True, exist_ok=True)
    saved = {}
    for season in [seasons] if isinstance(seasons, str) else seasons:
        for attempt in range(retries):
            try:
                d = LeagueSeasonMatchups(season=season, season_type_playoffs=season_type, timeout=180).get_data_frames()[0]
                if d.empty:
                    raise ValueError("no rows")
                d.insert(0, "SEASON", season)
                d.insert(1, "SEASON_TYPE", season_type)
                d.to_parquet(_path(season, season_type), index=False)
                saved[season] = len(d)
                break
            except Exception as e:
                if attempt == retries - 1:
                    print(f"⚠️ matchups {season} not saved ({type(e).__name__}: {e})")
                else:
                    time.sleep(10 * (attempt + 1))
        time.sleep(pause)
    print("matchups: " + ", ".join(f"{k} {v:,}" for k, v in saved.items()))
    return saved


def load_matchups(seasons=None, season_type=ACTIVE_SEASON_TYPE):
    """Saved matchup rows, every season (or `seasons`), stacked."""
    files = sorted(FOLDER.glob(f"matchups_*_{season_type.replace(' ', '_').lower()}.parquet"))
    if seasons is not None:
        want = {seasons} if isinstance(seasons, str) else set(seasons)
        files = [f for f in files if f.stem.split("_")[1] in want]
    if not files:
        raise FileNotFoundError("no matchups saved; run fetch_matchups first")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def _season_defense(m, df_master=None):
    m = m[m["PARTIAL_POSS"] > 0].copy()
    league = m["PLAYER_PTS"].sum() / m["PARTIAL_POSS"].sum() * 100
    # each offensive player's scoring rate against everyone, and with each defender left out
    off = m.groupby("OFF_PLAYER_ID")[["PLAYER_PTS", "PARTIAL_POSS"]].sum()
    rate = (off["PLAYER_PTS"] / off["PARTIAL_POSS"] * 100).where(off["PARTIAL_POSS"] >= MIN_OFF_POSS, league)
    m["OFF_RATE"] = m["OFF_PLAYER_ID"].map(rate)
    pts_o = m["OFF_PLAYER_ID"].map(off["PLAYER_PTS"]) - m["PLAYER_PTS"]
    poss_o = m["OFF_PLAYER_ID"].map(off["PARTIAL_POSS"]) - m["PARTIAL_POSS"]
    m["EXP_RATE"] = (pts_o / poss_o * 100).where(poss_o >= MIN_OFF_POSS, league)
    m["EXP_PTS"] = m["EXP_RATE"] * m["PARTIAL_POSS"] / 100
    # best scorers: top TOP_N per team by rate, team from the master when given (else none are flagged)
    top = set()
    if df_master is not None:
        season = m["SEASON"].iloc[0]
        f = df_master.reset_index() if "PLAYER_ID" not in df_master.columns else df_master
        f = f[(f["SEASON"] == season) & (f["SEASON_TYPE"] == m["SEASON_TYPE"].iloc[0])]
        team = f.drop_duplicates("PLAYER_ID", keep="last").set_index("PLAYER_ID")["TEAM_ABBREVIATION"]
        team.index = team.index.astype("int64")                  # the master keeps ids as text
        r = rate[off["PARTIAL_POSS"] >= MIN_OFF_POSS].rename("RATE").to_frame().join(team.rename("TEAM"), how="inner")
        top = set(r.sort_values("RATE", ascending=False).groupby("TEAM").head(TOP_N).index)
    m["TOP"] = m["OFF_PLAYER_ID"].isin(top)

    g = m.groupby(["DEF_PLAYER_ID", "DEF_PLAYER_NAME"])
    poss = g["PARTIAL_POSS"].sum()
    out = pd.DataFrame({
        "DEF_POSS": poss,
        "DIFFICULTY": (m["OFF_RATE"] * m["PARTIAL_POSS"]).groupby([m["DEF_PLAYER_ID"], m["DEF_PLAYER_NAME"]]).sum() / poss - league,
        "PTS_ALLOWED_100": g["PLAYER_PTS"].sum() / poss * 100,
        "PTS_VS_EXP": (g["PLAYER_PTS"].sum() - g["EXP_PTS"].sum()) / poss * 100,
        "TOP_SHARE": (m["PARTIAL_POSS"] * m["TOP"]).groupby([m["DEF_PLAYER_ID"], m["DEF_PLAYER_NAME"]]).sum() / poss,
    }).reset_index()
    # role: who he guards, not how tall he is (a 6'11" forward guarding forwards isn't a center). Matchup points are
    # charged unevenly by role, so PTS_VS_ROLE is PTS_VS_EXP less what defenders with the same matchups allow:
    # a possession-weighted quadratic in MATCHUP_HT, fitted on this season's defenders
    ht = _heights()
    m["OFF_HT"] = m["OFF_PLAYER_ID"].map(ht)
    known = m.dropna(subset=["OFF_HT"])
    mh = (known["OFF_HT"] * known["PARTIAL_POSS"]).groupby(known["DEF_PLAYER_ID"]).sum() / known.groupby("DEF_PLAYER_ID")["PARTIAL_POSS"].sum()
    out["MATCHUP_HT"] = out["DEF_PLAYER_ID"].map(mh)
    fit = out.dropna(subset=["MATCHUP_HT"])
    coef = np.polyfit(fit["MATCHUP_HT"], fit["PTS_VS_EXP"], 2, w=np.sqrt(fit["DEF_POSS"]))
    out["PTS_VS_ROLE"] = out["PTS_VS_EXP"] - np.polyval(coef, out["MATCHUP_HT"].fillna(fit["MATCHUP_HT"].median()))
    out["PTS_VS_EXP_SHRUNK"] = out["PTS_VS_EXP"] * out["DEF_POSS"] / (out["DEF_POSS"] + PRIOR_POSS)
    out["PTS_VS_ROLE_SHRUNK"] = out["PTS_VS_ROLE"] * out["DEF_POSS"] / (out["DEF_POSS"] + PRIOR_POSS)
    out.insert(0, "SEASON", m["SEASON"].iloc[0])
    out.attrs["league_rate"] = league
    return out.rename(columns={"DEF_PLAYER_ID": "PLAYER_ID", "DEF_PLAYER_NAME": "PLAYER_NAME"})


def matchup_defense(seasons=None, season_type=ACTIVE_SEASON_TYPE, df_master=None, min_poss=0):
    """One row per defender per season (see the module docstring). df_master adds TOP_SHARE (it needs teams).
    min_poss: drop defenders who guarded fewer partial possessions than this."""
    m = load_matchups(seasons, season_type)
    out = pd.concat([_season_defense(g, df_master) for _, g in m.groupby("SEASON")], ignore_index=True)
    return out[out["DEF_POSS"] >= min_poss].reset_index(drop=True)


# Master columns, named so the rating model reads them as rates, not per-game counts (player_ranking._RATE)
MASTER_COLS = {"DIFFICULTY": "MU_DIFFICULTY_PER_100", "TOP_SHARE": "MU_TOP_SHARE_PCT",
               "PTS_VS_EXP": "MU_PTS_VS_EXP_PER_100", "PTS_VS_ROLE": "MU_PTS_VS_ROLE_PER_100",
               "MATCHUP_HT": "MU_MATCHUP_HEIGHT", "DEF_POSS": "MU_DEF_POSS"}


def add_matchups(df_master, seasons=None, fetch=False):
    """Write the matchup columns (MASTER_COLS) into the master's regular-season rows, from the saved matchups.

        df_master = add_matchups(df_master)                                # every saved season
        df_master = add_matchups(df_master, [ACTIVE_SEASON], fetch=True)   # keep the season in progress current

    Joins on player id and season. Fills rows that exist and creates none; seasons without matchup data (before
    2017-18, playoffs) stay empty, which the rating model reads as league average. In a held-out test (each of
    2017-18 to 2025-26 predicted from the others) these cut the defensive rating's error against LEBRON by 1.5%,
    in all nine seasons. MU_DEF_POSS is a count of possessions: kept for reference, the rating model leaves it out.
    Through these inputs the rating already prices who a player guards: adding assignment difficulty on top of it
    (D_RATING + k x assignment z, k chosen on the other seasons) barely moved next season's team net rating from last
    season's ratings at this season's minutes (2018-19 to 2025-26, 240 team-seasons: RMSE 3.256 -> 3.246, 90% band
    across zero; win % no better), so trade values and wins added use the rating as it is. DPOY's category score,
    which has no rating-sized slot for it, does count it (awards.DPOY_ASSIGNMENT).
    """
    if fetch:
        fetch_matchups(seasons or ACTIVE_SEASON)
    md = matchup_defense(seasons, df_master=df_master)
    indexed = isinstance(df_master.index, pd.MultiIndex)
    m = df_master.reset_index() if indexed else df_master.copy()
    for col in MASTER_COLS.values():
        if col not in m.columns:
            m[col] = np.nan
    key = pd.to_numeric(m["PLAYER_ID"], errors="coerce").astype("Int64").astype(str) + "|" + m["SEASON"]
    look = md.assign(_k=md["PLAYER_ID"].astype(str) + "|" + md["SEASON"]).drop_duplicates("_k").set_index("_k")
    rows = (m["SEASON_TYPE"] == "Regular Season") & m["SEASON"].isin(set(md["SEASON"]))
    for src, col in MASTER_COLS.items():
        m.loc[rows, col] = key[rows].map(look[src]).to_numpy()
    print(f"matchups: {int(m.loc[rows, 'MU_DIFFICULTY_PER_100'].notna().sum()):,} player-seasons filled, "
          f"{', '.join(sorted(set(md['SEASON'])))}")
    return m.set_index(list(df_master.index.names)) if indexed else m


if __name__ == "__main__":
    fetch_matchups(sys.argv[1:] or ACTIVE_SEASON)
