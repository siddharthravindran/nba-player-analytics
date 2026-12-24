"""Win probability from NBA.com play-by-play, and the stretch of each game that swung it most.

    from win_prob import *
    states = load_states(["2022-23", "2023-24", "2024-25"])    # one row per play: game state + whether home won
    model = fit_model(states)                                     # gradient-boosted, monotone in the margin
    evaluate(model, load_states(["2025-26"]))                     # held-out log loss, Brier, calibration by bin
    swing(model, "0022600386")                                    # that game's biggest swing: who, when, the run, WP before/after

Our own model (not ESPN's): the state at each play is time left, the home team's margin, who has the ball, and a
pregame edge from both teams' point differential in the season's earlier games (shrunk toward even, plus home court).
Play-by-play comes from pipeline/pbp_backfill.py (data/pbp/<season>/<GAME_ID>.parquet).
"""
import re
import sys
import unicodedata
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / x) for x in ("", "awards", "pipeline", "ratings", "salary", "site", "team")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PBP = ROOT / "data" / "pbp"
SHRINK_GAMES = 10          # pregame edge: a team's average margin so far, shrunk as if it had also played this many even games
SWING_MAX_SEC = 6 * 60     # the swing: the biggest move in win probability over at most this much game clock
FEATURES = ["T_LEFT", "MARGIN", "POSS", "PRE", "MARGIN_PER_T"]


def plain(name):
    """A name without its accents."""
    return "".join(c for c in unicodedata.normalize("NFKD", str(name)) if not unicodedata.combining(c))


def _secs(clock):
    m = re.match(r"PT(\d+)M([\d.]+)S", clock or "")
    return int(m.group(1)) * 60 + float(m.group(2)) if m else np.nan


def extra_games(season):
    """Games outside the standings that still belong on the site: the NBA Cup final (game IDs 006...), on a neutral
    court. GAME_ID, DATE, HOME, AWAY (as NBA.com lists them), LABEL, CITY. Scores come from the play-by-play."""
    try:
        from team_projection import _schedule
        x = _schedule(season)
        x = x[x["gameId"].astype(str).str.startswith("006") & (x["gameStatus"] == 3)]
    except Exception as e:
        print(f"win probability: NBA Cup games not read ({type(e).__name__}: {e})")
        return pd.DataFrame(columns=["GAME_ID", "DATE", "HOME", "AWAY", "LABEL", "CITY"])
    return pd.DataFrame([dict(GAME_ID=str(r.gameId), DATE=pd.Timestamp(str(r.gameDateEst)[:10]), AWAY=r.gameCode.split("/")[1][:3],
                              HOME=r.gameCode.split("/")[1][3:6], LABEL="NBA Cup final", CITY=r.arenaCity) for r in x.itertuples()],
                        columns=["GAME_ID", "DATE", "HOME", "AWAY", "LABEL", "CITY"])


def _pregame(season):
    """Each game's pregame edge for the home team: (home avg margin - away avg margin) so far, shrunk. Also returns
    the games (standings games plus any NBA Cup final with play-by-play saved) indexed by GAME_ID."""
    from team_projection import load_games
    g = load_games(season).sort_values("DATE")
    tot, n, out = {}, {}, {}
    for r in g.itertuples():
        h = tot.get(r.HOME, 0.0) / (n.get(r.HOME, 0) + SHRINK_GAMES)
        a = tot.get(r.AWAY, 0.0) / (n.get(r.AWAY, 0) + SHRINK_GAMES)
        out[r.GAME_ID] = h - a
        for t, m in ((r.HOME, r.MARGIN), (r.AWAY, -r.MARGIN)):
            tot[t] = tot.get(t, 0.0) + m
            n[t] = n.get(t, 0) + 1
    rows = []
    for r in extra_games(season).itertuples():
        f = PBP / season / f"{r.GAME_ID}.parquet"
        if not f.exists():
            continue
        sc = pd.read_parquet(f)[["scoreHome", "scoreAway"]].replace("", np.nan).dropna().astype(int).iloc[-1]
        before = g[g["DATE"] < r.DATE]
        edge = lambda t: (before.loc[before["HOME"] == t, "MARGIN"].sum() - before.loc[before["AWAY"] == t, "MARGIN"].sum()) / (
            (before["HOME"] == t).sum() + (before["AWAY"] == t).sum() + SHRINK_GAMES)
        out[r.GAME_ID] = edge(r.HOME) - edge(r.AWAY)
        rows.append(dict(GAME_ID=r.GAME_ID, DATE=r.DATE, HOME=r.HOME, AWAY=r.AWAY, HOME_PTS=int(sc.scoreHome), AWAY_PTS=int(sc.scoreAway),
                         MARGIN=int(sc.scoreHome - sc.scoreAway), LABEL=r.LABEL, CITY=r.CITY))
    if rows:
        g = pd.concat([g, pd.DataFrame(rows)], ignore_index=True).sort_values("DATE")
    for c in ("LABEL", "CITY"):
        if c not in g.columns:
            g[c] = None
    return out, g.set_index("GAME_ID")


def game_states(d, pre=0.0):
    """One game's plays as states: T_LEFT (seconds of regulation left; overtime counts down its own 5 minutes),
    MARGIN (home minus away, after the play), POSS (+1 home ball, -1 away, 0 unclear), PRE, plus labels to show."""
    d = d.copy()
    d["P"] = d["period"].astype(int)
    sec = d["clock"].map(_secs)
    d["T_LEFT"] = np.where(d["P"] <= 4, (4 - d["P"]) * 720 + sec, sec)
    for c in ("scoreHome", "scoreAway"):
        d[c] = pd.to_numeric(d[c].replace("", np.nan), errors="coerce")
    d[["scoreHome", "scoreAway"]] = d[["scoreHome", "scoreAway"]].ffill().fillna(0)
    d["MARGIN"] = d["scoreHome"] - d["scoreAway"]
    side = d["location"].map({"h": 1, "v": -1}).fillna(0).to_numpy()
    kind, desc = d["actionType"].to_numpy(), d["description"].fillna("").to_numpy()
    poss, cur = np.zeros(len(d)), 0
    for i in range(len(d)):
        k, s = kind[i], side[i]
        if s:
            if k == "Made Shot" or k == "Turnover":
                cur = -s
            elif k == "Rebound":
                cur = s
            elif k == "Free Throw":
                m = re.search(r"(\d) of (\d)", desc[i])
                if m and m.group(1) == m.group(2) and not desc[i].startswith("MISS"):
                    cur = -s
            elif k in ("Missed Shot", "Jump Ball"):
                cur = s if k == "Missed Shot" else cur
        if k == "period":
            cur = 0
        poss[i] = cur
    d["POSS"] = poss
    d["PRE"] = pre
    d["MARGIN_PER_T"] = d["MARGIN"] / np.sqrt(d["T_LEFT"].clip(lower=0) + 30)
    return d


def load_states(seasons, every=1):
    rows = []
    for s in seasons:
        pre, games = _pregame(s)
        for f in sorted((PBP / s).glob("*.parquet")):
            gid = f.stem
            if gid not in games.index:
                continue
            st = game_states(pd.read_parquet(f), pre.get(gid, 0.0))
            st = st[st["P"] <= 4].iloc[::every]                 # regulation states (overtime is close to a coin flip)
            st = st.assign(GAME_ID=gid, SEASON=s, HOME_WON=int(games.at[gid, "MARGIN"] > 0))
            rows.append(st[["GAME_ID", "SEASON", "T_LEFT", "MARGIN", "POSS", "PRE", "MARGIN_PER_T", "HOME_WON"]])
    return pd.concat(rows, ignore_index=True).dropna(subset=["T_LEFT"])


def fit_model(states):
    from sklearn.ensemble import HistGradientBoostingClassifier
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200,
                                       monotonic_cst=[0, 1, 1, 1, 1], random_state=0)
    return m.fit(states[FEATURES], states["HOME_WON"])


def evaluate(model, states):
    from sklearn.metrics import brier_score_loss, log_loss
    p = model.predict_proba(states[FEATURES])[:, 1]
    y = states["HOME_WON"].to_numpy()
    bins = pd.cut(p, np.linspace(0, 1, 11), include_lowest=True)
    cal = pd.DataFrame({"pred": p, "won": y}).groupby(bins, observed=True).agg(pred=("pred", "mean"), won=("won", "mean"), n=("won", "size"))
    late = states["T_LEFT"].to_numpy() <= 300
    return dict(log_loss=log_loss(y, p), brier=brier_score_loss(y, p),
                brier_last5=brier_score_loss(y[late], p[late]), start_auc_proxy=float(np.mean((p[states["T_LEFT"] >= 2870] > .5) == y[states["T_LEFT"] >= 2870])),
                calibration=cal.round(3))


MODEL = ROOT / "data" / "win_prob_model.pkl"
STORY_VERSION = 8          # bump when swing() changes, so the site's saved stories are rebuilt
TRAIN = ["2022-23", "2023-24", "2024-25"]
_PRE = {}


def _pre(season):
    if season not in _PRE:
        _PRE[season] = _pregame(season)
    return _PRE[season]


def load_model():
    """The fitted model, fitting and saving it first if it isn't on disk (about a minute)."""
    import pickle
    if not MODEL.exists():
        pickle.dump(fit_model(load_states(TRAIN)), open(MODEL, "wb"))
    return pickle.load(open(MODEL, "rb"))


def _clock(p, t_left):
    r = t_left - (4 - p) * 720
    return f"Q{int(p)} {int(r // 60)}:{int(round(r % 60)) % 60:02d}"


def swing(model, gid, season=None, max_sec=SWING_MAX_SEC):
    """One game's story: the home team's win probability through regulation, the pregame chance, the winner's lowest
    point, and the swing, the stretch (at most max_sec of game clock) where win probability moved most."""
    season = season or next(p.name for p in PBP.iterdir() if (p / f"{gid}.parquet").exists())
    pre, games = _pre(season)
    raw = pd.read_parquet(PBP / season / f"{gid}.parquet")
    st = game_states(raw, pre.get(gid, 0.0))
    ot = int(st["P"].max()) > 4
    st = st[st["P"] <= 4].reset_index(drop=True)
    wp = model.predict_proba(st[FEATURES])[:, 1]
    neutral = isinstance(games.at[gid, "CITY"], str)
    if neutral:                                                # no home court: average the game seen from both benches
        flip = st[FEATURES].copy()
        for c in ("MARGIN", "POSS", "PRE", "MARGIN_PER_T"):
            flip[c] = -flip[c]
        wp = (wp + 1 - model.predict_proba(flip)[:, 1]) / 2
    t = st["T_LEFT"].to_numpy()
    if not ot:                                                 # at the final buzzer the result is known
        wp[t <= 0] = 1.0 if games.at[gid, "MARGIN"] > 0 else 0.0
    best, j0 = (0.0, 0, 0), 0
    for j in range(len(st)):                                   # window [i, j]: t[i] - t[j] <= max_sec
        while t[j0] - t[j] > max_sec:
            j0 += 1
        seg = wp[j0:j + 1]
        i = j0 + (int(np.argmin(seg)) if wp[j] - seg.min() > seg.max() - wp[j] else int(np.argmax(seg)))
        if abs(wp[j] - wp[i]) > abs(best[0]):
            best = (wp[j] - wp[i], i, j)
    dv, i, j = best
    g = games.loc[gid]
    # the biggest stretches, every play counted (the first is the swing): up to 3, not overlapping, each 8+ points of chance
    runs, used = [], []
    for _ in range(3):
        b2, j0 = None, 0
        free = np.ones(len(st), bool)                          # plays not inside a stretch already taken
        for hi_, lo_ in used:
            free &= ~((t < hi_) & (t > lo_))
        for jj in range(len(st)):
            while t[j0] - t[jj] > max_sec:
                j0 += 1
            if jj == j0:
                continue
            ii_ = np.arange(j0, jj)
            # a stretch [ii, jj] may only touch a taken one at its ends: every play strictly inside must be free, and it
            # can't contain a taken stretch
            ok = np.array([free[ii + 1:jj].all() and not any(t[ii] >= hi_ > t[jj] or t[ii] > lo_ >= t[jj] for hi_, lo_ in used)
                           for ii in ii_]) if used else np.ones(len(ii_), bool)
            if not ok.any():
                continue
            d = wp[jj] - wp[ii_]
            d = np.where(ok, d, 0.0)
            k_ = int(np.argmax(np.abs(d)))
            if b2 is None or abs(d[k_]) > abs(b2[0]):
                b2 = (float(d[k_]), int(ii_[k_]), jj)
        if b2 is None or abs(b2[0]) < 0.08:
            break
        d_, ii, jj = b2
        used.append((t[ii], t[jj]))
        ra_, rb_ = st.iloc[ii], st.iloc[jj]
        hh, aa = int(rb_.scoreHome - ra_.scoreHome), int(rb_.scoreAway - ra_.scoreAway)
        home_ = d_ > 0
        runs.append(dict(team=g.HOME if home_ else g.AWAY, run_for=hh if home_ else aa, run_against=aa if home_ else hh,
                         start=_clock(ra_.P, ra_.T_LEFT), end=_clock(rb_.P, rb_.T_LEFT),
                         before=float(wp[ii] if home_ else 1 - wp[ii]), after=float(wp[jj] if home_ else 1 - wp[jj])))
    home_won = g.MARGIN > 0
    a, b = st.iloc[i], st.iloc[j]
    rh, ra = int(b.scoreHome - a.scoreHome), int(b.scoreAway - a.scoreAway)
    to_home = dv > 0
    win_wp = wp if home_won else 1 - wp
    # who drove it: the swing team's points, assists, steals and blocks inside the window
    box = {}
    spelled = {plain(n): n for n in st["playerName"].dropna().unique() if n}      # the assist text drops accents: "Jokic" is Jokić
    for r in st.iloc[i + 1:j + 1].itertuples():
        if r.teamTricode != (g.HOME if to_home else g.AWAY):
            continue
        k, dsc, who = r.actionType, str(r.description or ""), str(r.playerName or "")
        add = lambda n, f, v=1: box.setdefault(n, {"pts": 0, "ast": 0, "stl": 0, "blk": 0}).__setitem__(f, box[n][f] + v)
        if k == "Made Shot" and who:
            add(who, "pts", int(r.shotValue or 0))
            m = re.search(r"\(([^()]+?) \d+ AST\)", dsc)
            if m:
                add(spelled.get(plain(m.group(1)), m.group(1)), "ast")
        elif k == "Free Throw" and who and not dsc.startswith("MISS"):
            add(who, "pts")
        elif "STEAL" in dsc and who:
            add(who, "stl")
        elif "BLOCK" in dsc and who:
            add(who, "blk")
    # the plays that moved it most: the change from the state before each player's play (not the final buzzer)
    plays = []
    dwp = np.diff(wp, prepend=wp[0])
    for k in np.argsort(-np.abs(dwp)):
        if len(plays) >= 5 or abs(dwp[k]) < 0.04:
            break
        r = st.iloc[k]
        if t[k] <= 0 or not str(r.playerName or "") or k == 0:
            continue
        up = dwp[k] > 0
        clean = re.sub(r"\s*\((?:\d+ PTS|[^()]*\d+ AST|[^()]*\d+ (?:STL|BLK|REB)|Off:\d+ Def:\d+)\)", "", str(r.description)).strip()
        plays.append(dict(desc=clean, clock=_clock(r.P, r.T_LEFT), team=g.HOME if up else g.AWAY, t=float(t[k]),
                          before=float(wp[k - 1] if up else 1 - wp[k - 1]), after=float(wp[k] if up else 1 - wp[k]),
                          home=int(r.scoreHome), away=int(r.scoreAway), event=int(r.actionNumber)))
    # the game's shape, over every play (overtime too): largest leads, lead changes, ties
    full = game_states(raw, pre.get(gid, 0.0))
    mg = full["MARGIN"].to_numpy()
    shape = dict(lead_changes=0, ties=0)
    side, prev = 0, 0
    for v in mg:
        sv = int(np.sign(v))
        if sv and side and sv != side:
            shape["lead_changes"] += 1
        if sv == 0 and prev != 0:                              # a new tie, not every play while it's level
            shape["ties"] += 1
        if sv:
            side = sv
        prev = sv
    for who, f in ((g.HOME, np.argmax), (g.AWAY, np.argmin)):
        k = int(f(mg))
        big = int(abs(mg[k])) if (mg[k] > 0) == (who == g.HOME) and mg[k] != 0 else 0
        r = full.iloc[k]
        shape[who] = dict(lead=big, clock=_clock(min(int(r.P), 4), r.T_LEFT) if int(r.P) <= 4 else f"OT{int(r.P) - 4} {int(r.T_LEFT // 60)}:{int(r.T_LEFT % 60):02d}")
    score = lambda b: b["pts"] + 2 * (b["ast"] + b["stl"] + b["blk"])
    leaders = [dict(name=n, **b) for n, b in sorted(box.items(), key=lambda x: -score(x[1])) if score(b) >= 4][:3]
    if len(leaders) == 3 and score(leaders[2]) < 0.6 * score(leaders[1]):
        leaders = leaders[:2]
    keep = pd.DataFrame({"t": t, "wp": wp, "h": st["scoreHome"].astype(int), "a": st["scoreAway"].astype(int),
                         "p": st["P"]}).drop_duplicates("t", keep="last")
    if len(keep) > 260:                                        # enough points for a small chart, always with the
        ww = keep["wp"].to_numpy() if home_won else 1 - keep["wp"].to_numpy()   # winner's low point (Dec 24, 2026: the
        idx = np.linspace(0, len(keep) - 1, 260).astype(int)    # Celtics' 3% vs POR fell between samples, drawn at 11%)
        keep = keep.iloc[np.unique(np.append(idx, int(np.argmin(ww))))]
    return dict(runs=runs, shape=shape, plays=plays, leaders=leaders, game=gid, date=g.DATE, label=g.LABEL if isinstance(g.LABEL, str) else None, city=g.CITY if neutral else None, home=g.HOME, away=g.AWAY, home_pts=int(g.HOME_PTS), away_pts=int(g.AWAY_PTS),
                ot=ot, winner=g.HOME if home_won else g.AWAY, loser=g.AWAY if home_won else g.HOME,
                pre_home=float(wp[0]), pre_winner=float(win_wp[0]), low_winner=float(win_wp.min()),
                team=g.HOME if to_home else g.AWAY, run_for=rh if to_home else ra, run_against=ra if to_home else rh,
                start=_clock(a.P, a.T_LEFT), end=_clock(b.P, b.T_LEFT), t0=float(a.T_LEFT), t1=float(b.T_LEFT),
                before=float(wp[i] if to_home else 1 - wp[i]), after=float(wp[j] if to_home else 1 - wp[j]),
                curve=[[round(float(r.t), 1), round(float(r.wp), 3), int(r.h), int(r.a)] for r in keep.itertuples()])


def stories(gids, season, model=None):
    """swing() for several games; a game that fails is left out with a note."""
    model = model or load_model()
    out = []
    for gid in gids:
        try:
            out.append(swing(model, gid, season))
        except Exception as e:
            print(f"win probability: {gid} skipped ({type(e).__name__}: {e})")
    return out
