"""The monthly model check: is the standings model missing by more than luck, and in one direction?

    cd ~/nba_data_vis && python3 team/model_check.py          # prints the report
    from model_check import check; check()                     # or from a notebook: returns the tables too

It grades only what's already happened, against predictions locked before it happened (data/frozen/<date>/, see
frozen.py). Each frozen copy's team ratings give every later game a home win chance the way the season simulation
does (normal on rating difference plus home court, over the spread of real margins); the games played until the next
copy are scored against those chances. So a team losing a star after the copy counts as a miss here: that's the point
of locking it, and the injury section says how much of the miss that explains.

  1. Calibration    of games given ~70%, did ~70% get won? Brier score against a coin flip and against home court alone
  2. Bigger than luck?   each team's wins since the copy against expected, and whether the spread is wider than chance
  3. One-sided?     whether the misses lean with team strength, lineup changes the copy knew of, or home court
  4. What's locked  the copies on file and what April grades them on

Not a reason to retune mid-season: a month of games is mostly noise, and changing the model now would make April's
grade meaningless. Bugs get fixed; patterns that hold up get looked at in the offseason, with a re-test on past seasons.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import nba_paths  # noqa: E402,F401
import team_projection as TP  # noqa: E402

FROZEN = ROOT / "data" / "frozen"
SEASON = "2026-27"
BINS = [0, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0]


def _sigma():
    """The spread of game margins around the rating difference, from the saved season-projection fit."""
    with open(ROOT / "data" / "team_projection_fit.pkl", "rb") as f:
        return float(pickle.load(f).sigma)


def _home_edge(games, ratings):
    """Home court in points, as of the copy: average home margin minus average rating difference, games before it."""
    d = games["HOME"].map(ratings) - games["AWAY"].map(ratings)
    return float((games["MARGIN"] - d).mean())


def copies():
    """[(date, win_totals table, meta)] for every frozen copy, oldest first."""
    out = []
    for p in sorted(FROZEN.glob("20*")):
        if (p / "win_totals.csv").exists():
            out.append((pd.Timestamp(p.name), pd.read_csv(p / "win_totals.csv"), json.loads((p / "meta.json").read_text())))
    return out


def scored_games(games=None):
    """Every game played after the first copy, with the home win chance the latest earlier copy gave it."""
    games = TP.load_games(SEASON) if games is None else games
    games = games.assign(DATE=pd.to_datetime(games["DATE"]))
    sigma, cs, rows = _sigma(), copies(), []
    for i, (day, wt, meta) in enumerate(cs):
        through = pd.Timestamp(meta["games_through"])
        until = pd.Timestamp(cs[i + 1][2]["games_through"]) if i + 1 < len(cs) else games["DATE"].max()
        r = wt.set_index("TEAM")["RATING"] + wt.set_index("TEAM")["LINEUP_ADJ"].fillna(0)
        h = _home_edge(games[games["DATE"] <= through], wt.set_index("TEAM")["RATING"])
        g = games[(games["DATE"] > through) & (games["DATE"] <= until)].copy()
        g["P_HOME"] = norm.cdf((h + g["HOME"].map(r) - g["AWAY"].map(r)) / sigma)
        g["HOME_WON"] = (g["MARGIN"] > 0).astype(int)
        g["COPY"], g["HOME_EDGE"] = str(day.date()), h
        rows.append(g)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def calibration(g):
    """Games by predicted chance for the favorite: predicted vs won, plus Brier scores."""
    fav = np.where(g["P_HOME"] >= 0.5, g["P_HOME"], 1 - g["P_HOME"])
    won = np.where(g["P_HOME"] >= 0.5, g["HOME_WON"], 1 - g["HOME_WON"])
    t = pd.DataFrame({"P": fav, "WON": won})
    t["BIN"] = pd.cut(t["P"], [0.5, 0.6, 0.7, 0.8, 1.0], include_lowest=True)
    table = t.groupby("BIN", observed=True).agg(GAMES=("P", "size"), PREDICTED=("P", "mean"), WON=("WON", "mean"))
    # home court alone: the home edge each copy knew (from games before it), with no team ratings. Not this stretch's
    # own home record, which nobody knew in advance (the first version used that, and flattered the baseline)
    p_home = norm.cdf(g["HOME_EDGE"] / _sigma())
    brier = {"model": float(((g["P_HOME"] - g["HOME_WON"]) ** 2).mean()), "coin flip": 0.25,
             "home court alone": float(((p_home - g["HOME_WON"]) ** 2).mean())}
    return table, brier


def team_misses(g):
    """Each team's wins since its copy against the wins the copy expected, and the chance-only spread."""
    side = pd.concat([pd.DataFrame({"TEAM": g["HOME"], "COPY": g["COPY"], "P": g["P_HOME"], "W": g["HOME_WON"]}),
                      pd.DataFrame({"TEAM": g["AWAY"], "COPY": g["COPY"], "P": 1 - g["P_HOME"], "W": 1 - g["HOME_WON"]})])
    t = side.groupby("TEAM").agg(GAMES=("P", "size"), EXPECTED=("P", "sum"), WON=("W", "sum"),
                                 VAR=("P", lambda p: float((p * (1 - p)).sum())))
    t["MISS"] = t["WON"] - t["EXPECTED"]
    t["Z"] = t["MISS"] / np.sqrt(t["VAR"])
    return t.sort_values("MISS")


def leans(g, misses):
    """Do the misses lean one way? Against the copy's rating, its lineup adjustment, and home court."""
    cs = {str(d.date()): wt.set_index("TEAM") for d, wt, _ in copies()}
    first = cs[g["COPY"].iloc[0]]
    m = misses.join(first[["RATING", "LINEUP_ADJ"]])
    out = {"rating": float(m["MISS"].corr(m["RATING"])), "lineup adjustment": float(m["MISS"].corr(m["LINEUP_ADJ"]))}
    out["home: won vs predicted"] = (float(g["HOME_WON"].mean()), float(g["P_HOME"].mean()))
    tiers = pd.qcut(m["RATING"], 3, labels=["bottom 10", "middle 10", "top 10"])
    out["by tier"] = m.groupby(tiers, observed=True)["MISS"].mean().round(2).to_dict()
    return out


def check(verbose=True):
    g = scored_games()
    if g.empty:
        print("No frozen copies with games after them yet.")
        return None
    cal, brier = calibration(g)
    miss = team_misses(g)
    lean = leans(g, miss)
    if verbose:
        n, cs = len(g), copies()
        print(f"MODEL CHECK · {SEASON} · {n} games scored, from {len(cs)} frozen copies "
              f"({', '.join(str(d.date()) for d, _, _ in cs)}) through {g['DATE'].max().date()}\n")
        print("1. Calibration: the favorite's chance vs how often the favorite won")
        print(cal.assign(PREDICTED=lambda t: (t.PREDICTED * 100).round(0), WON=lambda t: (t.WON * 100).round(0)).to_string())
        print(f"   Brier (lower is better): model {brier['model']:.3f}, home court alone {brier['home court alone']:.3f}, "
              f"coin flip 0.250\n")
        chance_sd = float(np.sqrt(miss["VAR"].mean()))
        spread = float(miss["MISS"].std())
        print("2. Bigger than luck? Wins since the copy minus expected, per team")
        print(f"   spread of misses {spread:.2f} wins; luck alone would give about {chance_sd:.2f}. "
              f"Teams beyond 2 SD of luck: {int((miss['Z'].abs() > 2).sum())} of 30 (about 1-2 expected by chance)")
        show = pd.concat([miss.head(3), miss.tail(3)])[["GAMES", "EXPECTED", "WON", "MISS", "Z"]].round(1)
        print(show.to_string(), "\n")
        print("3. One-sided?")
        print(f"   miss vs the copy's rating: r = {lean['rating']:+.2f} (negative: good teams underdo it, i.e. the model is too sure)")
        print(f"   miss vs its lineup adjustment: r = {lean['lineup adjustment']:+.2f} (injuries it knew of: is it over- or under-charging them?)")
        hw, hp = lean["home: won vs predicted"]
        print(f"   home teams won {hw:.1%}, predicted {hp:.1%}")
        print(f"   average miss by rating tier: {lean['by tier']}\n")
        print("4. What's locked for April (frozen.py's grade_win_totals and grade_player_wins):")
        for d, wt, meta in cs:
            print(f"   {d.date()}: games through {meta['games_through']} ({meta['games_played']} played), "
                  f"{len(wt)} win totals, awards, All-Stars, trade values")
    return {"games": g, "calibration": cal, "brier": brier, "misses": miss, "leans": lean}


if __name__ == "__main__":
    check()
