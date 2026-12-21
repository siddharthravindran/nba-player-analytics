"""Every player's game, from the saved play-by-play: a box score and his win probability added (WPA).

WPA: each play moves the home team's chance to win (pipeline/win_prob.py); the change is credited to the player the play
names, from his own team's side. A made shot goes to the shooter; a miss is charged to the shooter when the other team
(or nobody) gets the rebound, and an offensive rebound is the rebounder's; a turnover is the player's who lost it; free
throws are the shooter's. Assists, steals and blocks are counted in the box score but
carry no WPA of their own (the play they ride on is credited to the shooter or the ball handler). Overtime plays count
in the box score, not in WPA (the model is fit on regulation).

Cached in data/player_games.parquet (gitignored), one row per player per game; only new games are computed.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

import win_prob as W

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "player_games.parquet"
VERSION = 2
COLS = ["PTS", "REB", "AST", "STL", "BLK", "TOV", "FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "WPA"]


def one_game(model, gid, season, games, pre):
    raw = pd.read_parquet(W.PBP / season / f"{gid}.parquet")
    st = W.game_states(raw, pre.get(gid, 0.0))
    g = games.loc[gid]
    reg = (st["P"] <= 4).to_numpy()
    wp = np.full(len(st), np.nan)
    wp[reg] = model.predict_proba(st.loc[reg, W.FEATURES])[:, 1]
    if isinstance(g.get("CITY"), str):
        flip = st.loc[reg, W.FEATURES].copy()
        for c in ("MARGIN", "POSS", "PRE", "MARGIN_PER_T"):
            flip[c] = -flip[c]
        wp[reg] = (wp[reg] + 1 - model.predict_proba(flip)[:, 1]) / 2
    if int(st["P"].max()) <= 4:
        wp[st["T_LEFT"].to_numpy() <= 0] = 1.0 if g.MARGIN > 0 else 0.0
    prev = np.concatenate([[np.nan], wp[:-1]])
    dwp = np.where(reg, wp - prev, np.nan)
    if reg.any():
        first = int(np.argmax(reg))
        dwp[first] = 0.0
    # names on the play are short ("Harper"); within one team in one game they map to one player
    ids = {}
    for r in raw[(raw["personId"].fillna(0) > 0)][["teamTricode", "playerName", "personId"]].drop_duplicates().itertuples():
        ids.setdefault((r.teamTricode, W.plain(r.playerName)), r.personId)       # the assist text drops accents
    other = {g.HOME: g.AWAY, g.AWAY: g.HOME}
    box = {}

    def add(pid, team, col, v=1):
        b = box.setdefault(pid, dict.fromkeys(COLS, 0.0) | {"TEAM": team})
        b[col] += v

    shooter = None                                             # the last miss, until the ball is rebounded
    for k, r in enumerate(st.itertuples()):
        pid, team = int(r.personId or 0), r.teamTricode
        a, dsc = r.actionType, str(r.description or "")
        if a == "Rebound" and shooter is not None:
            # a defensive (or team) rebound ends the possession: that's the miss's cost, so it's the shooter's
            s_pid, s_team = shooter
            shooter = None
            if team != s_team or not pid:
                if not np.isnan(dwp[k]):
                    add(s_pid, s_team, "WPA", dwp[k] if s_team == g.HOME else -dwp[k])
                if pid and team in other:
                    add(pid, team, "REB")
                continue
        if not pid or team not in other:
            continue
        if "STEAL (" in dsc:
            add(pid, team, "STL")
            continue
        if "BLOCK (" in dsc:
            add(pid, team, "BLK")
            continue
        if a == "Made Shot":
            v = int(r.shotValue or 0)
            add(pid, team, "PTS", v); add(pid, team, "FGM"); add(pid, team, "FGA")
            if v == 3:
                add(pid, team, "FG3M"); add(pid, team, "FG3A")
            m = re.search(r"\(([^()]+?) \d+ AST\)", dsc)
            if m and (team, W.plain(m.group(1))) in ids:
                add(ids[(team, W.plain(m.group(1)))], team, "AST")
        elif a == "Missed Shot":
            add(pid, team, "FGA")
            if int(r.shotValue or 0) == 3:
                add(pid, team, "FG3A")
            shooter = (pid, team)
        elif a == "Free Throw":
            add(pid, team, "FTA")
            if not dsc.startswith("MISS"):
                add(pid, team, "FTM"); add(pid, team, "PTS")
            else:
                shooter = (pid, team)
        elif a == "Rebound":
            add(pid, team, "REB")
        elif a == "Turnover":
            add(pid, team, "TOV")
        if not np.isnan(dwp[k]):
            add(pid, team, "WPA", dwp[k] if team == g.HOME else -dwp[k])
    names = raw[raw["personId"].fillna(0) > 0].drop_duplicates("personId").set_index("personId")["playerName"]
    rows = [dict(GAME_ID=gid, DATE=g.DATE, PLAYER_ID=pid, NAME=names.get(pid, ""), **b) for pid, b in box.items()]
    return pd.DataFrame(rows)


def build(season, model=None):
    """All of the season's games with play-by-play, the cached ones read back."""
    model = model or W.load_model()
    pre, games = W._pre(season)
    have = pd.read_parquet(OUT) if OUT.exists() else pd.DataFrame()
    if len(have) and ("VERSION" not in have or have["VERSION"].iloc[0] != VERSION):
        have = pd.DataFrame()
    done = set(have["GAME_ID"]) if len(have) else set()
    todo = [gid for gid in games.index if gid not in done and (W.PBP / season / f"{gid}.parquet").exists()]
    parts = [have] if len(have) else []
    for gid in todo:
        try:
            parts.append(one_game(model, gid, season, games, pre))
        except Exception as ex:
            print(f"⚠️ player games: {gid} left out ({type(ex).__name__}: {ex})")
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if len(out):
        out["VERSION"] = VERSION
    if todo and len(out):
        out.to_parquet(OUT)
    return out
