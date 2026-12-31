"""Build the awards page (one static HTML file) from the models and the saved data.

    python3 site/build_awards.py                    # writes ../nothing-but-numbers/index.html (the site's own repo)
    python3 site/build_awards.py --publish          # ... then commits and pushes it: live in a minute or two
    python3 site/build_awards.py --out /tmp/a.html  # somewhere else, to look at first
    python3 site/build_awards.py --refit --publish  # a daytime rebuild after an override change: award odds refit too

Live at https://nothingbutnumbers.net/ (Pages serves that repo's main branch).
docs/ in this repo only redirects there now.

Everything on the page comes from here: the MVP chart and the voters' MVP and
Rookie of the Year numbers from data/award_history.parquet (save_award_snapshot),
the market from award_markets (Polymarket, fetched if today's copy is stale),
and the rest from the awards models fit on the current master. The notes beside
the tables are written from the numbers, so they stay true after tonight's games.
"""
import argparse
import os
import subprocess
import math
import contextlib
import html
import io
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT.parent / "nothing-but-numbers"                          # the site's own repo, beside this one
SITE_URL = "https://nothingbutnumbers.net/"
sys.path.insert(0, str(ROOT))
import nba_paths  # noqa: E402,F401  (awards, ratings and pipeline folders)
import awards as A  # noqa: E402
from award_markets import THIN_VOLUME, award_market  # noqa: E402
from player_ranking import fit_rating_model  # noqa: E402

SEASON = "2026-27"
SEASON_DATES = ("2026-10-20", "2027-04-11")      # the regular season's first and last days (NBA schedule)
MVP_LINES = ["#6EA8FF", "#FFB547"]          # the race's top two today; everyone else is gray
# the chart's races: tab id, label, history AWARD, what CHANCE is, accent (the leader's line, the tab, the section marks)
RACES = [("mvp", "MVP", "MVP", "chance of winning", "#6EA8FF"),
         ("roy", "Rookie of the Year", "Rookie of the Year", "chance of winning", "#4FD1C5"),
         ("allrookie", "All-Rookie", "All-Rookie", "chance of making a team", "#A5F3FC"),
         ("mip", "Most Improved", "Most Improved (win)", "chance of winning", "#B794F6"),
         ("dpoy", "Defensive Player", "Defensive Player of the Year", "chance of winning", "#34D399"),
         ("smoy", "Sixth Man", "Sixth Man of the Year", "chance of winning", "#F6AD55"),
         ("allstar", "All-Star", "All-Star", "chance of being picked", "#F472B6"),
         ("coy", "Coach of the Year", "Coach of the Year", "chance of winning", "#FCA5A5"),
         ("clutch", "Clutch Player", "Clutch Player of the Year", "chance of winning", "#38BDF8"),
         ("allnba", "All-NBA", "All-NBA", "chance of making a team", "#F6C343"),
         ("alldef", "All-Defensive", "All-Defensive", "chance of making a team", "#A3E635")]
ACCENT = {r[0]: r[4] for r in RACES}
TAB_GROUPS = [("Players", ["mvp", "roy", "mip", "dpoy", "smoy", "clutch"]),      # the tab bar, one row each on a phone
              ("Teams", ["allstar", "allnba", "alldef", "allrookie"]),
              ("Coaches", ["coy"])]
assert sorted(k for _, ks in TAB_GROUPS for k in ks) == sorted(r[0] for r in RACES), "every race needs a tab group"


def tab_groups():
    by = {r[0]: r for r in RACES}
    return "\n".join(
        f'<div class="tabg" role="group" aria-label="{g}"><span class="tabl">{g}</span><div class="tabr">'
        + "".join(f'<button class="tab pill" role="tab" data-race="{k}"><span class="dot" style="background: {by[k][4]}"></span>'
                  f'{html.escape(by[k][1])}</button>' for k in ks) + "</div></div>" for g, ks in TAB_GROUPS)
MOVE_MIN = 0.01                       # a week's change smaller than a point isn't a move
TIER = {"1st": ("#F6C343", "rgba(246,195,67,.14)"), "2nd": ("#C9D1DC", "rgba(201,209,220,.12)"),
        "3rd": ("#E0A274", "rgba(224,162,116,.14)")}
INK, DIM, MUTED, LINE = "#EEF0F3", "#969CA7", "#A3A8B2", "#23262D"
TEAM_ORDER = {"1st": 1, "2nd": 2, "3rd": 3}

e = html.escape
ACCENTS = {"Luka Doncic": "Luka Dončić", "Nikola Jokic": "Nikola Jokić", "Alperen Sengun": "Alperen Şengün",
           "Nikola Vucevic": "Nikola Vučević", "Bogdan Bogdanovic": "Bogdan Bogdanović", "Jonas Valanciunas": "Jonas Valančiūnas",
           "Kristaps Porzingis": "Kristaps Porziņģis", "Dennis Schroder": "Dennis Schröder"}
show = lambda n: ACCENTS.get(n, n)


# ---------------------------------------------------------------- data

def _quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


REAL_QUOTE = 0.35        # thin markets: a price counts when its bid-ask gap is at most this share of it


def _market(award):
    """{normalized name: chance}, and the day it was priced. A failed fetch falls back to the newest saved copy.
    In a thin market (all but MVP so far) most players have only placeholder quotes (2 cents, bid 0.2, ask 4.8). Scaling the
    prices to add up to 1 then lets dozens of those water down the real ones (Wembanyama's DPOY: 77 cents, shown as 46%).
    So there, only prices someone is really quoting count (REAL_QUOTE), as they are, and the rest show a dash."""
    try:
        m = award_market(award, SEASON)
    except Exception:
        saved = sorted((ROOT / "data" / "award_markets").glob(f"{award}_{SEASON}_*.parquet"))
        if not saved:
            return {}, None
        m = pd.read_parquet(saved[-1])
    day = pd.Timestamp(m["FETCHED"].max()).tz_convert("America/Los_Angeles")
    if m["VOLUME"].sum() < THIN_VOLUME:
        m = m[(m["ASK"] - m["BID"]) <= REAL_QUOTE * m["PRICE"]].assign(MARKET=lambda x: x["PRICE"])
    return dict(zip(m["Player"].map(A.norm_name), m["MARKET"])), day


def gather():
    started = time.time()
    df = pd.read_parquet(ROOT / "data" / "df_master_current.parquet")
    model = _quiet(fit_rating_model, df, verbose=False)
    bpm = _quiet(fit_rating_model, df, target="bpm", verbose=False)
    hist = pd.read_parquet(A.AWARD_HISTORY)
    today = hist["DATE"].max()
    now = hist[hist["DATE"] == today]
    A.KNOWN_ABSENCES.clear()                     # the injury absences the snapshot used that day, so the tables match the chart
    if A.AWARD_ABSENCES.exists():
        ab = pd.read_parquet(A.AWARD_ABSENCES)
        A.KNOWN_ABSENCES.update(dict(zip(ab.loc[ab["DATE"] == today, "Player"], ab.loc[ab["DATE"] == today, "GAMES"])))
    try:                                         # news since that run (an override dated after it): counted now, for the
        for n, v in A.load_overrides().items():  # projections and contract values; the award odds catch up tonight
            # dated on or after that run: the override is newer news, or a same-day count changed since (Barnes, Dec 20:
            # 1 -> 5 games on the Dec 19 line), so it wins; older lines were already counted down by the nightly run
            if pd.Timestamp(v[1]) >= today:
                A.KNOWN_ABSENCES[n] = int(v[0])
    except Exception as e:
        print(f"overrides since the last run not read ({type(e).__name__}: {e})")

    mip_v = _quiet(A.fit_mip_model, df, model, verbose=False)
    mip_w = _quiet(A.fit_mip_winner_model, df, model, verbose=False)
    dpoy_v = _quiet(A.fit_dpoy_model, df, model, verbose=False)
    nba_v = _quiet(A.fit_allnba_model, df, model, verbose=False)
    def_v = _quiet(A.fit_alldefense_model, df, model, verbose=False)
    star_v = _quiet(A.fit_allstar_model, df, model, verbose=False)
    rook_v = _quiet(A.fit_allrookie_model, df, model, verbose=False)
    import coaches as C
    co, votes = _quiet(C.fetch_coaches), _quiet(C.fetch_coy_votes)
    tstats = _quiet(C.team_coaching_stats, current=True)
    try:                                          # the standings page's "plays differently" section
        style = C.style_changes(tstats, SEASON)
        style.attrs["labels"] = {k: v[0] for k, v in C.COACH_STATS.items()}
    except Exception as ex:
        style = None
        print(f"⚠️ style changes left out ({type(ex).__name__}: {ex})")
    expect = _quiet(C.fetch_win_totals)                                # preseason betting lines: what voters judge against
    coy_v = _quiet(C.fit_coy_model, tstats, co, votes, verbose=False, expectations=expect)
    asof = C.stats_asof(tstats, SEASON, today + pd.Timedelta(days=1))   # records through `today` (games before the next day)
    by_season = star_v.check.groupby("SEASON", as_index=False)[["RIGHT_OF_12", "TOP_SCORERS", "TOP_RATING"]].sum()
    star_v.check = by_season.rename(columns={"RIGHT_OF_12": "RIGHT_OF_24", "TOP_SCORERS": "BY_POINTS", "TOP_RATING": "BY_RATING"})
    models = dict(mvp=_quiet(A.fit_mvp_model, df, model, verbose=False), roy=_quiet(A.fit_roy_model, df, model, verbose=False),
                  mip=mip_w, dpoy=dpoy_v, smoy=_quiet(A.fit_smoy_model, df, model, verbose=False), allstar=star_v, allnba=nba_v, alldef=def_v,
                  allrookie=rook_v, coy=coy_v, clutch=_quiet(A.fit_clutch_model, verbose=False))
    d = dict(
        today=today, hist=hist, now=now, style=style,
        mip=_quiet(A.predict_mip, mip_v, df, model, SEASON, top=None, winner=mip_w),
        mip_des=_quiet(A.deserving_mip, df, model, bpm, SEASON, top=1000, market=False),
        dpoy=_quiet(A.predict_dpoy, dpoy_v, df, model, SEASON, top=None),
        dpoy_des=_quiet(A.deserving_dpoy, df, model, bpm, SEASON, top=1000),
        nba=_quiet(A.predict_allnba, nba_v, df, model, SEASON, top=None),
        nba_des=_quiet(A.deserving_allnba, df, model, bpm, SEASON, next_up=1000),
        **{"def": _quiet(A.pick_all_defense, model, df, SEASON, top=None, voters=def_v)},
        def_des=_quiet(A.deserving_alldefense, df, model, bpm, SEASON, next_up=1000),
        def_norep=_quiet(A.pick_all_defense, model, df, SEASON, top=None, reputation=False),    # for the reputation line (user, Dec 28)
        rook=_quiet(A.predict_allrookie, rook_v, df, model, SEASON, top=None),
        coy=_quiet(C.predict_coy, coy_v, asof, co, votes, SEASON, top=100),
        coy_gp=asof[asof["SEASON"] == SEASON].set_index("TEAM")["GP"].to_dict(),
        coy_des=_quiet(C.deserving_coy, df, model, co, tstats, votes, SEASON, top=100),
        rook_des=_quiet(A.deserving_allrookie, df, model, bpm, SEASON),
        clutch=_quiet(A.predict_clutch, models["clutch"], SEASON, top=None),
        clutch_des=_quiet(A.deserving_clutch, SEASON, top=None),
        models=models,
        star=_quiet(A.predict_allstars, star_v, df, model, SEASON, next_up=40),
        star_des=_quiet(A.deserving_allstars, df, model, bpm, SEASON, voters=star_v),
        mvp_des=_quiet(A.deserving_mvp, df, model, bpm, SEASON, top=1000, market=False),
        markets={a: _market(a) for a in ("mvp", "mip", "dpoy", "smoy")},
        smoy=_quiet(A.predict_smoy, models["smoy"], df, model, SEASON, top=None),
        smoy_des=_quiet(A.deserving_smoy, df, model, bpm, SEASON, top=1000, market=False),
    )
    try:                                          # the players page: every rotation player by the rating model
        from player_ranking import rank_players
        d["all_ratings"] = _quiet(rank_players, model, df, SEASON, min_min=5, min_gp=5)      # the lineups page: nearly everyone
        allp = _quiet(rank_players, model, df, SEASON, min_min=10.0, min_gp=1, by="WINS")
        team_g = allp.groupby("TEAM")["GP"].transform("max")       # a team's games so far: its most-used player's
        allp = allp[allp["GP"] >= np.ceil(team_g * PLAYERS_MIN_GP_SHARE)].reset_index(drop=True)
        d["players"] = with_box(allp, df)
        from player_ranking import rank_multi_year
        from trade_value import NOT_RETURNING
        for _k in (2, 3):                                         # the last-2 and last-3-seasons views
            _m = _quiet(rank_multi_year, model, df, last=_k)
            _m = _m[~_m["Player"].isin(NOT_RETURNING)].reset_index(drop=True)
            _m["RANK"] = range(1, len(_m) + 1)
            _gp = df[df["SEASON"] == SEASON].groupby("PLAYER_NAME")["GP"].sum()
            _m["GP_NOW"] = _m["Player"].map(_gp).fillna(0).astype(int)
            _tm = df[df["SEASON"] == SEASON].drop_duplicates("PLAYER_NAME", keep="last").set_index("PLAYER_NAME")["TEAM_ABBREVIATION"]
            _m["TEAM"] = _m["Player"].map(_tm).fillna(_m["TEAM"])
            d[f"players{_k}"] = _m
    except Exception as ex:
        print(f"⚠️ player ranking left out ({type(ex).__name__}: {ex})")
    try:                                          # the standings page: never let it sink the awards
        from team_projection import load_or_fit_projection, project_season
        proj = _quiet(load_or_fit_projection, df, model)
        d["standings"] = _quiet(project_season, proj, df, absences=dict(A.KNOWN_ABSENCES))
        try:                                      # Ask's "what would it take for the Grizzlies to finish top 4"
            from team_paths import team_paths
            d["team_paths"] = team_paths()
        except Exception as ex:
            print(f"⚠️ team paths left out ({type(ex).__name__}: {ex})")
        import team_projection as TP
        d["roster"] = TP._LAST["roster"].copy()   # who plays where and how much, as that projection saw it (trade machine)
        # the projection's MPG is minutes per *team* game (his minutes x how often he's expected to play); pages show
        # minutes per game he played
        from player_ranking import _regular_season
        cur = _regular_season(df)
        cur = cur[cur["SEASON"] == SEASON].sort_values("GP").drop_duplicates("PLAYER_ID", keep="last")
        d["roster"]["MIN_PLAYED"] = d["roster"]["NAME"].map(cur.set_index("PLAYER_NAME")["MIN"])
        _ALL_TEAMS[:] = list(d["standings"]["TEAM"])
        ck = proj.check
        d["standings_check"] = ({**ck.drop(columns="IN_80_RANGE").mean().to_dict(), "IN_80": float(ck["IN_80_RANGE"].mean()),
                                 "SEASONS": len(ck)} if isinstance(ck, pd.DataFrame) and "IN_80_RANGE" in ck else {})
    except Exception as ex:
        print(f"⚠️ standings left out ({type(ex).__name__}: {ex})")
    try:                                          # Ask's "what would it take": simulated seasons the player wins (awards/paths.py)
        import paths as PATHS
        d["paths"] = {"MVP": _quiet(PATHS.mvp_paths, models["mvp"], df, model, SEASON,
                                         team_proj=d["standings"] if d.get("standings") is not None else None)}
    except Exception as ex:
        print(f"⚠️ MVP paths left out ({type(ex).__name__}: {ex})")
    try:                                          # each day's ratings, kept to grade later: same rule
        from daily_ratings import save_daily_ratings
        saved = save_daily_ratings(proj, df, today)
        if saved:
            print(f"🗂️ ratings saved: {saved.name}")
    except Exception as ex:
        print(f"⚠️ daily ratings not saved ({type(ex).__name__}: {ex})")
    if FREEZE[0]:                                 # the weekly locked copy to grade in April (team/frozen.py): nightly runs only
        try:
            from frozen import freeze_predictions
            hist_day = pd.Timestamp(pd.read_parquet(A.AWARD_HISTORY)["DATE"].max()).normalize()
            if (pd.Timestamp.today().normalize() - hist_day).days > 1:
                print(f"🧊 no frozen copy tonight: the award history stops at {hist_day.date()}")
            else:
                got = freeze_predictions(df, model, proj, absences=dict(A.KNOWN_ABSENCES), today=hist_day)
                if got:
                    print(f"🧊 frozen copy saved: {got.name}")
        except Exception as ex:
            print(f"⚠️ frozen copy not saved ({type(ex).__name__}: {ex})")
    try:                                          # the contracts page: same rule, never sinks the awards
        from trade_value import trade_value
        d["contracts"] = _quiet(trade_value, model, df, absences=dict(A.KNOWN_ABSENCES), verbose=False)
        from trade_value import fetch_contract_years
        d["contract_years"] = _quiet(fetch_contract_years)              # season-by-season salaries, for the Owed hover
    except Exception as ex:
        print(f"⚠️ contracts left out ({type(ex).__name__}: {ex})")
    try:                                          # the trade machine: same rule
        d["trade"] = trade_data(model, df, proj, d)
    except Exception as ex:
        print(f"⚠️ trade machine left out ({type(ex).__name__}: {ex})")
    try:                                          # what changed today: same rule
        d["changes"] = what_changed(df, d)
    except Exception as ex:
        print(f"⚠️ what-changed panel left out ({type(ex).__name__}: {ex})")
    try:                                          # each day's "most deserving" tables, for their charts later: same rule
        from daily_ratings import save_deserving
        saved = save_deserving(d, today)
        if saved:
            print(f"🗂️ deserving saved: {saved.name}")
    except Exception as ex:
        print(f"⚠️ deserving tables not saved ({type(ex).__name__}: {ex})")
    _apply_moves(d)
    print(f"gathered in {time.time() - started:.0f}s")
    return d


def _apply_moves(d):
    """Traded players who haven't played for their new team yet are still on the old one in the stats. Put them on
    the new one on every page (team_projection.KNOWN_MOVES, the list the projections and the trade machine use), so
    Players, Contracts, the award tables and the trade machine agree. Past days of the award history keep the team
    he was on then."""
    try:
        import team_projection as TP
    except Exception:
        return
    moves = {A.norm_name(n): t for n, t in TP.KNOWN_MOVES.items()}
    if not moves:
        return
    for k, v in list(d.items()):
        if not isinstance(v, pd.DataFrame) or "TEAM" not in v.columns:
            continue
        col = "Player" if "Player" in v.columns else "NAME" if "NAME" in v.columns else None
        if col is None:
            continue
        new = v[col].map(lambda n: moves.get(A.norm_name(n)) if isinstance(n, str) else None)
        if k == "hist":
            new = new.where(v["DATE"] == v["DATE"].max())
        if new.notna().any():
            v = v.copy()
            v.loc[new.notna(), "TEAM"] = new[new.notna()]
            d[k] = v


# ---------------------------------------------------------------- formatting

def pct(v):
    if v is None or pd.isna(v):
        return ("—", DIM, -1, None)
    # a simulated chance is never certain: 10,000 of 10,000 runs is ">99%", not 100% (Muse, Dec 22)
    return ("<1%" if v < 0.01 else ">99%" if v >= 0.995 else f"{int(np.floor(round(float(v), 4) * 100 + 0.5 + 1e-9))}%", INK, float(v), float(v))


def with_sub(v, sub):
    """A cell value with a small second line: ordinal(3) + "4.2 wins" -> 3rd over 4.2 wins."""
    return tuple(v[:4]) + (None,) * (4 - len(v[:4])) + (sub,) if sub else v


def wins_sub(x, unit="wins", nd=1):
    return None if x is None or pd.isna(x) else f"{x:.{nd}f} {unit}"


def ordinal(n, good=10):
    if n is None or pd.isna(n):
        return ("—", DIM, -99999, None)
    n = int(n)
    suffix = "th" if 10 < n % 100 < 14 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return (f"{n}{suffix}", INK if n <= good else DIM, -n, None)


def short(v):
    return "under 1%" if v < 0.01 else f"{round(v * 100)}%"


def day(ts):
    return f"{ts:%b} {ts.day}"


def lookup(table, col, key="Player"):
    return dict(zip(table[key].map(A.norm_name), table[col]))


def last_name(name):
    parts = name.split()
    if parts[-1] in ("Jr.", "Sr.", "II", "III", "IV") and len(parts) > 2:
        parts = parts[:-1]
    two = len(parts) > 2 and (parts[-2].lower() in ("da", "de") or name in ("David Jones Garcia", "Yanic Konan Niederhauser"))
    return " ".join(parts[-2:]) if two else parts[-1]


# ---------------------------------------------------------------- pieces

def one(v, nd=1):
    """1.2 / -0.4, and 0.0 for anything that rounds to zero (never "-0.0")."""
    t = f"{v:.{nd}f}"
    return f"{0:.{nd}f}" if float(t) == 0 else t


def signed(v, nd=1):
    """+1.2 / −0.4, and 0.0 for anything that rounds to zero (never "-0.0")."""
    t = f"{v:+.{nd}f}"
    return f"{0:.{nd}f}" if float(t) == 0 else t


def _fold(x):
    """Lowercase without accents, for search: "jokic" finds Jokić."""
    import unicodedata
    return unicodedata.normalize("NFKD", x).encode("ascii", "ignore").decode().lower()


# Player pages, the name links to them and the nav's search: off until they're reviewed (--players builds them anyway)
PLAYER_PAGES = True
PLAYER_EXTRA = {}           # the ones with stats only (no rating, no contract), for the search box
PLAYER_FILES = {}           # norm_name -> players/<name>.html, filled in main() before any page is written


def player_href(name, team):
    """His page when player pages are on, else his team's page."""
    return PLAYER_FILES.get(A.norm_name(name)) or team_file(team)


def plink(name, style=""):
    """A player's name, linked to his page when he has one."""
    f = PLAYER_FILES.get(A.norm_name(name))
    st = f' style="{style}"' if style else ""
    return f'<a href="{f}" class="plink"{st}>{e(show(name))}</a>' if f else f'<span{st}>{e(show(name))}</span>'


def name_cell(name, team):
    return (f'<span role="cell" class="who">{plink(name)} {team_tag(team)}</span>')


def _lift(hex_color, floor=0.30):
    """A dark team color brightened until it reads on the dark page, keeping its hue and saturation (navy turns a
    clear blue, not gray); light ones unchanged."""
    import colorsys
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    hh, ll, ss = colorsys.rgb_to_hls(r, g, b)
    lum = lambda c: 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    if hh < 0.04 or hh > 0.9:                         # reds and wines turn pink when brightened: keep them
        return hex_color
    top = min(ll + 0.15, 0.55)
    while lum(colorsys.hls_to_rgb(hh, ll, ss)) < floor and ll < top:
        ll += 0.02
    return "#" + "".join(f"{round(x * 255):02X}" for x in colorsys.hls_to_rgb(hh, ll, ss))


def _rgba(hex_color, a):
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a:.2f})"


def cell(v, accent=None):
    """One numeric cell. v: (text, color[, sort key[, heat[, sub]]]). A heat value tints the cell in the table's accent;
    sub: a small second line under it (the number behind a deserving rank)."""
    text, color = v[0], v[1]
    key = v[2] if len(v) > 2 else None
    heat = v[3] if len(v) > 3 else None
    sub = v[4] if len(v) > 4 else None
    inner = e(text)
    if accent and heat is not None and heat >= 0.01:
        inner = f'<span class="heat" style="background: {_rgba(accent, 0.10 + 0.55 * min(heat, 1) ** 0.6)}">{inner}</span>'
    if sub:
        inner += f'<span class="dsub">{e(sub)}</span>'
    data = f' data-v="{key}"' if key is not None else ""
    return f'<span role="cell" class="num r"{data} style="color: {color}">{inner}</span>'


def table(label, cls, cols, heads, rows, lead="", sortable=False, accent=None, sorted_by=0):
    """rows: [(name, team, [cell values], prefix_html, line color)]. heads: numeric column titles.
    sortable: the column headers sort the rows (best first; again for the other way)."""
    def h(i, t):
        if not sortable:
            return f'<span role="columnheader" class="r">{e(t)}</span>'
        on = " on" if i == sorted_by else ""         # the column the rows come sorted by
        return (f'<span role="columnheader" class="r"><button class="sort{on}" data-col="{i}" style="--accent: {accent or INK}">'
                f'{e(t)}<span class="arrow" aria-hidden="true"></span></button></span>')
    head = (f'<div role="row" class="trow thead" style="grid-template-columns: {cols}">{lead}'
            f'<span role="columnheader">{"Coach" if label.startswith("Coach") else "Player"}</span>' + "".join(h(i, t) for i, t in enumerate(heads)) + "</div>")
    body = ""
    coach = label.startswith("Coach")                 # a coach has no season line to open
    for name, team, vals, pre, line, *attrs in rows:
        who = "" if coach else f' data-p="{e(A.norm_name(name))}"'
        body += (f'<div role="row" class="trow body"{attrs[0] if attrs else ""}{who} style="grid-template-columns: {cols}; border-bottom-color: {line}">{pre}'
                 + name_cell(name, team) + "".join(cell(v, accent) for v in vals) + "</div>")
    return (("" if coach else '<p class="taphint"><span aria-hidden="true"></span>Tap a row for his season stats</p>')
            + f'<div role="table" class="tbl {cls}{" sortable" if sortable else ""}" aria-label="{e(label)}">{head}{body}</div>')


def season_rows():
    """This regular season's rows of the master, one a player, with K: his name key."""
    m = pd.read_parquet(ROOT / "data" / "df_master_current.parquet")
    m = m[(m["SEASON"] == SEASON) & (m["SEASON_TYPE"] == "Regular Season")]
    return m.assign(K=m["PLAYER_NAME"].map(A.norm_name)).drop_duplicates("K")


def table_stats(html):
    """{name key: [games, minutes, points, rebounds, assists, steals, blocks, FG%, 3P%]} for the players in the awards
    tables, this regular season: what a tapped row opens. The same rows his player page shows."""
    import re
    from html import unescape
    want = {unescape(x) for x in re.findall(r'data-p="([^"]*)"', html)}
    m = season_rows()
    out = {}
    for x in m[m["K"].isin(want) & m["PTS"].notna()].itertuples():
        share = lambda v, a: f"{v * 100:.1f}%" if pd.notna(v) and pd.notna(a) and a > 0 else "—"
        out[x.K] = [str(int(x.GP))] + [f"{v:.1f}" for v in (x.MIN, x.PTS, x.REB, x.AST, x.STL, x.BLK)] \
            + [share(x.FG_PCT, x.FGA), share(x.FG3_PCT, x.FG3A)]
    return out


def bars(rows, top):
    out = ""
    for name, team, v in rows:
        w = max(1, round(v / top * 100))
        out += (f'<div class="bar"><div class="barline"><span>{plink(name)} {team_tag(team)}</span>'
                f'<span class="num" style="font-size: 13px">{pct(v)[0]}</span></div>'
                f'<div style="height: 2px; background: {LINE}" aria-hidden="true"><div style="height: 2px; background: #6EA8FF; width: {w}%"></div></div></div>')
    return out


def section_head(title, sub, accent=None):
    mark = f'<span class="mark" style="background: {accent}"></span>' if accent else ""
    return (f'<div style="display: flex; flex-direction: column; gap: 3px"><h2>{mark}{e(title)}</h2>'
            f'<div class="sub">{e(sub)}</div></div>')


def notes(paras, foot=None):
    out = "".join(f'<p><span style="color: {INK}">{e(a)}</span> {e(b)}</p>' for a, b in paras)
    if foot:
        out += f'<p class="foot">{e(foot)}</p>'
    return out


# ---------------------------------------------------------------- MVP

def mvp_chart(d):
    m = d["hist"][d["hist"]["AWARD"] == "MVP"]
    wide = m.pivot_table(index="DATE", columns="Player", values="CHANCE").fillna(0.0).sort_index()
    latest = wide.iloc[-1].sort_values(ascending=False)
    lead, top5 = list(latest.index[:2]), list(latest.index[:5])
    dates = list(wide.index)
    first, last = dates[0], dates[-1]
    span = max((last - first).days, 1)
    x = lambda t: 44 + (t - first).days / span * 596
    y = lambda v: 260 - v * 240

    def path(series):
        solid, gap = "", ""
        for i, (t, v) in enumerate(series.items()):
            p = f"{x(t):.1f} {y(v):.1f}"
            if i == 0:
                solid = "M" + p
            elif (t - prev).days > 2:                                        # no saved day in between
                gap += f"M{prev_p} L{p} "
                solid += " M" + p
            else:
                solid += " L" + p
            prev, prev_p = t, p
        return solid, gap or "M0 0"

    svg = []
    for v in (0, .25, .5, .75, 1):
        svg.append(f'<line x1="44" x2="640" y1="{y(v)}" y2="{y(v)}" stroke="{LINE}" stroke-width="1"/>'
                   f'<text x="36" y="{y(v) + 4}" fill="{DIM}" font-size="11" text-anchor="end" font-family="JetBrains Mono, monospace">{round(v * 100)}%</text>')
    t = first
    while t <= last:
        svg.append(f'<text x="{x(t):.1f}" y="290" fill="{DIM}" font-size="11" text-anchor="middle" font-family="JetBrains Mono, monospace">{day(t)}</text>')
        t += pd.Timedelta(days=7)
    for p in top5[2:]:
        s, g = path(wide[p])
        svg.append(f'<path d="{s}" fill="none" stroke="#5B616B" stroke-width="1.25"/>'
                   f'<path d="{g}" fill="none" stroke="#5B616B" stroke-width="1.25" stroke-dasharray="2 4"/>')
    for p, color in reversed(list(zip(lead, MVP_LINES))):
        s, g = path(wide[p])
        svg.append(f'<path d="{s}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"/>'
                   f'<path d="{g}" fill="none" stroke="{color}" stroke-width="2" stroke-dasharray="3 5" opacity="0.7"/>')
        for t2, v in wide[p].items():
            svg.append(f'<circle cx="{x(t2):.1f}" cy="{y(v):.1f}" r="7" fill="transparent"><title>{day(t2)}: {e(p)} {pct(v)[0]}</title></circle>')
        v = wide[p].iloc[-1]
        svg.append(f'<circle cx="{x(last):.1f}" cy="{y(v):.1f}" r="4" fill="{color}" stroke="#0C0D10" stroke-width="2"/>')
    ends = sorted([(y(wide[p].iloc[-1]), pct(wide[p].iloc[-1])[0], INK) for p in lead]
                  + [(y(0.03), f"≤{max(1, math.ceil(latest.iloc[2] * 100))}%", DIM)])
    lasty = -99
    for yy, label, color in ends:                                            # keep the end labels apart
        yy = max(yy, lasty + 14)
        svg.append(f'<text x="650" y="{yy + 4:.1f}" fill="{color}" font-size="12" font-family="JetBrains Mono, monospace">{e(label)}</text>')
        lasty = yy
    legend = "".join(f'<span><span class="key" style="background: {c}"></span>{e(last_name(p))}</span>' for p, c in zip(lead, MVP_LINES))
    legend += f'<span><span class="key" style="background: #5B616B; height: 1px"></span>Next three</span>'
    if any((b - a).days > 2 for a, b in zip(dates, dates[1:])):
        legend += ('<span><svg width="16" height="4" style="vertical-align: middle; margin-right: 6px" aria-hidden="true">'
                   f'<line x1="0" y1="2" x2="16" y2="2" stroke="{MUTED}" stroke-width="2" stroke-dasharray="3 3"/></svg>No update those days</span>')
    aria = f"MVP win chance from {day(first)} to {day(last)}: " + ", ".join(
        f"{p} {pct(wide[p].iloc[0])[0]} to {pct(wide[p].iloc[-1])[0]}" for p in lead)
    return wide, lead, (f'<div class="chart"><svg viewBox="0 0 700 300" style="width: 100%; height: auto" role="img" aria-label="{e(aria)}">'
                        + "".join(svg) + "</svg></div>"), legend


TEAM_SHOW_MIN = 0.20                  # a team chart adds anyone this likely to make that team
TEAM_SHOW_MAX = 7


def week_moves(wide, teams):
    """The biggest rises and falls since about a week ago."""
    base = [t for t in wide.index if t <= wide.index[-1] - pd.Timedelta(days=7)]
    base = base[-1] if base else wide.index[0]
    if base == wide.index[-1]:
        return None
    change = (wide.iloc[-1] - wide.loc[base]).sort_values()
    mv = lambda part: [dict(name=show(p), team=teams.get(p, ""), was=round(float(wide.at[base, p]), 4),
                            now=round(float(wide.iloc[-1][p]), 4)) for p, c in part.items()]
    return dict(since=day(base), up=mv(change[change >= MOVE_MIN].iloc[::-1].head(3)),
                down=mv(change[change <= -MOVE_MIN].head(3)))


def week_ago(wide):
    """The chart's values a week before its last day (None until it has a week), and on the saved day before it."""
    back = wide[wide.index <= wide.index[-1] - pd.Timedelta(days=7)]
    return (back.iloc[-1] if len(back) else None, wide.iloc[-2] if len(wide) > 1 else None)


def spot_headline(group, spot, mem, nxt, now, ago=(None, None)):
    """The last-spot headline for a team or an All-Star conference, with the week's movement in it.
    group: "the All-NBA First Team"; spot: "the last All-NBA First Team spot"; mem: the picks, surest first;
    nxt: the first one out; ago: the same chances a week earlier and the day before (week_ago)."""
    ago, prev = ago
    weak = mem[-1]
    gap = now[weak] - now[nxt]
    W, N = last_name(show(weak)), last_name(show(nxt))
    G = group[0].upper() + group[1:]
    if ago is not None:
        a = lambda p: float(ago.get(p, 0.0))
        d_weak, d_nxt, d_gap = now[weak] - a(weak), now[nxt] - a(nxt), gap - (a(weak) - a(nxt))
    else:
        d_weak, d_nxt, d_gap = 0.0, 0.0, 0.0
    new_in = []
    if prev is not None:                              # in today, not yesterday: news for one day only
        b = lambda p: float(prev.get(p, 0.0))
        then = sorted(set(mem) | {nxt}, key=lambda p: -b(p))[:len(mem)]
        new_in = [p for p in mem if p not in then and b(p) < now[p]]
    if new_in:
        p = max(new_in, key=lambda x: now[x] - float(prev.get(x, 0.0)))
        return f"{last_name(show(p))} moves onto {group}" if p != weak or gap >= 0.05 else f"{last_name(show(p))} just cracks {group}"
    if gap >= 0.30:
        return f"{G} is all but locked"
    if gap >= 0.15:
        return f"{G} looks settled" if d_gap > -0.05 else f"{G} is settled, for now"
    if gap < 0.05:
        if d_nxt >= 0.08:
            return f"{N} is knocking on {group}"
        if d_weak <= -0.08:
            return f"{W} is about to lose {spot}"
        return f"{spot[0].upper() + spot[1:]} is a coin flip"
    if d_nxt >= 0.08:
        return f"{N} is closing in on {spot}"
    if d_weak <= -0.08:
        return f"{W}'s hold on {spot} is slipping"
    if d_gap >= 0.05:
        return f"{W} tightens his grip on {spot}"
    return f"{W} holds {spot}"


def team_headline(label, word, members, now, placed, ago=(None, None)):
    """One team's headline, from the numbers on its own chart: the shakiest projected pick against the likeliest
    player projected below it or on no team. placed: player -> projected team ("" if none). Returns (h, sub, challenger)."""
    if not members:
        return ("", "", None)
    mem = sorted(members, key=lambda p: -now[p])
    weak = mem[-1]
    rank = {"1st": 1, "2nd": 2, "3rd": 3}
    here = rank[{v: k for k, v in TEAM_WORD.items()}[word]]
    # the threat to the last spot comes from below: a lower team's pick moving up, or someone on no team
    outside = [p for p in now.sort_values(ascending=False).index
               if p not in mem and rank.get(placed.get(p, ""), 9) > here]
    if not outside:
        return (f"The {label} {word} Team", "", None)
    nxt = outside[0]
    gap = now[weak] - now[nxt]
    h = spot_headline(f"the {label} {word} Team", f"the last {label} {word} Team spot", mem, nxt, now, ago)
    other = placed.get(nxt, "")
    who = f"{show(nxt)} ({'projected ' + TEAM_WORD[other] + ' Team' if other else 'on no team yet'})"
    tied = [p for p in mem[1:] if short(now[p]) == short(now[weak])]    # picks that show the same number share it
    shaky = (f"{show(weak)} is the shakiest at {short(now[weak])}" if len(tied) < 2 else
             f"{', '.join(show(p) for p in tied[:-1])} and {show(tied[-1])} are the shakiest, each at {short(now[weak])}")
    sub = (f"{show(mem[0])} is the surest pick at {short(now[mem[0]])}. {shaky}; "
           + (f"{who} is next at {short(now[nxt])}." if gap >= 0 else
              f"{who} is ahead of {'him' if len(tied) < 2 else 'them'} at {short(now[nxt])}, but more likely to land somewhere else."
              if other else f"{who} is ahead of {'him' if len(tied) < 2 else 'them'} at {short(now[nxt])}, but less likely to make any team."))
    return (h, sub, nxt)


TEAM_WORD = {"1st": "First", "2nd": "Second", "3rd": "Third"}
STAR_SHOW_OUT = 3                                 # an All-Star conference chart: all twelve, and the next three


def conference_views(d, wide, teams, label, hl):
    """All-Star one conference at a time: the twelve picks and the STAR_SHOW_OUT closest outside, by the chart's
    own numbers (saved the history's way: no Basketball-Reference stats, no teammate tax). When the table's live
    projection has a different twelve, the subline says so."""
    vote = d["star"]
    conf_of = dict(zip(vote["Player"].map(A.norm_name), vote["CONF"]))
    live = set(vote.loc[vote["SPOT"] != "next", "Player"].map(A.norm_name))
    starters = set(vote.loc[vote["SPOT"] == "starter", "Player"].map(A.norm_name))
    views = {}
    for conf in ("East", "West"):
        cols = [p for p in wide.columns if conf_of.get(A.norm_name(p)) == conf]
        if not cols:
            continue
        wc = wide[cols]
        now = wc.iloc[-1].sort_values(ascending=False)
        mem, out_ = list(now.index[:12]), list(now.index[12:])
        start = [p for p in mem if A.norm_name(p) in starters]
        groups = {f"{conf} starters": start,                                     # the five the vote seeds as starters
                  f"{conf} reserves": [p for p in mem if p not in start] + out_[:STAR_SHOW_OUT]}
        h, sub = hl
        if mem and out_:
            weak, nxt = mem[-1], out_[0]
            gap = now[weak] - now[nxt]
            h = spot_headline(f"the {conf} All-Star team", f"the last {conf} All-Star spot", mem, nxt, now, week_ago(wc))
            sub = f"{show(weak)} is the 12th at {short(now[weak])}; {show(nxt)} is the first one out, at {short(now[nxt])}."
            ins = [p for p in now.index if A.norm_name(p) in live and p not in mem]
            outs = [p for p in mem if A.norm_name(p) not in live]
            if ins or outs:
                sub += (" The table below, with this season’s Basketball-Reference stats and the teammate tax, has "
                        + _join([show(p) for p in ins]) + " in" + (" for " + _join([show(p) for p in outs]) if outs else "") + ".")
        f0 = wc.index[0]
        for name, shown in groups.items():
            shown = sorted(shown, key=lambda p: -now[p])
            kind = name.split()[1]
            views[name] = dict(label=f"{label} · {conf} {kind}", what="chance of making the team", h=h, sub=sub,
                               moves=week_moves(wc[shown], teams) if shown else None, start=f"{f0:%Y-%m-%d}",
                               days=[(x - f0).days for x in wc.index], labels=[day(x) for x in wc.index],
                               series=[dict(name=show(p), vals=[round(float(v), 4) for v in wc[p]]) for p in shown],
                               today=[dict(name=show(p), team=teams.get(p, ""), v=round(float(now[p]), 4)) for p in shown])
    return views or None


# Most deserving, day by day: each chart's other view, from the ranks saved each night (data/deserving_history/)
DES_CODE = {"mvp": "mvp", "roy": "rook", "allrookie": "rook", "mip": "mip", "dpoy": "dpoy", "smoy": "smoy",
            "allstar": "star", "coy": "coy", "clutch": "clutch", "allnba": "nba", "alldef": "def"}
DES_CUT = {"allstar": 12, "allnba": 15, "alldef": 10, "allrookie": 10}     # team races: how many make it
_DES = None


def _des_history():
    """Every saved night's deserving ranks: AWARD, RANK, NAME, TEAM, CONF, DATE."""
    global _DES
    if _DES is None:
        parts = []
        for f in sorted((Path(__file__).parent.parent / "data" / "deserving_history").glob("*.csv")):
            x = pd.read_csv(f, usecols=lambda c: c in ("AWARD", "RANK", "Player", "COACH", "TEAM", "CONF"))
            name = x["Player"] if "COACH" not in x else x["Player"].fillna(x["COACH"])
            parts.append(pd.DataFrame({"AWARD": x["AWARD"], "RANK": x["RANK"], "NAME": name.map(show), "TEAM": x["TEAM"],
                                       "CONF": x["CONF"] if "CONF" in x else None, "DATE": pd.Timestamp(f.stem)}))
        _DES = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return _DES


def _des_view(h, label, cut=None):
    """One chart of deserving ranks: a line per player (current top five, or for a team race the players either side
    of the cut), the top eight or the bubble today, and the week's biggest rank moves."""
    wide = h.pivot_table(index="DATE", columns="NAME", values="RANK", aggfunc="min").sort_index()
    if len(wide) < 2:
        return None
    now = wide.iloc[-1].dropna().sort_values()
    teams = h.sort_values("DATE").drop_duplicates("NAME", keep="last").set_index("NAME")["TEAM"].to_dict()
    if cut:                                   # the last two in and the first three out, plus one more above
        shown = [p for p in now.index if cut - 2 <= now[p] <= cut + 3]
        first = [p for p in shown if now[p] == cut][:1] + [p for p in shown if now[p] == cut + 1][:1]
        shown = first + [p for p in shown if p not in first]
        ymax, listed = cut + 8, [p for p in now.index if cut - 4 <= now[p] <= cut + 4]
    else:
        shown, ymax, listed = list(now.index[:5]), 10, list(now.index[:8])
    f0 = wide.index[0]
    base = [t for t in wide.index if t <= wide.index[-1] - pd.Timedelta(days=7)]
    base = base[-1] if base else wide.index[0]
    pool = [p for p in now.index if now[p] <= (cut or 10) + 5]
    ch = {p: wide.at[base, p] - now[p] for p in pool if pd.notna(wide.at[base, p])}       # positive: climbed
    mv = lambda ps: [dict(name=p, team=teams.get(p, ""), was=int(wide.at[base, p]), now=int(now[p])) for p in ps]
    up = sorted([p for p in ch if ch[p] >= 2], key=lambda p: -ch[p])[:3]
    down = sorted([p for p in ch if ch[p] <= -2], key=lambda p: ch[p])[:3]
    above = [p for p in now.index if now[p] < cut - 4] if cut else []        # safely in: listed by name above the bubble
    return dict(label=label, ymax=ymax, cut=cut, above=above, start=f"{f0:%Y-%m-%d}", days=[(t - f0).days for t in wide.index],
                labels=[day(t) for t in wide.index],
                series=[dict(name=p, vals=[None if pd.isna(v) or v > ymax else int(v) for v in wide[p]]) for p in shown],
                today=[dict(name=p, team=teams.get(p, ""), rank=int(now[p]),          # was, vals: for Save image
                            was=None if pd.isna(wide.at[base, p]) else int(wide.at[base, p]),
                            vals=[None if pd.isna(v) or v > ymax else int(v) for v in wide[p]]) for p in listed],
                moves=dict(since=day(base), up=mv(up), down=mv(down)) if base != wide.index[-1] else None)


def deserving_data(key, label):
    """The chart's Most deserving view for a race, or None before two nights are saved."""
    h = _des_history()
    if h.empty or key not in DES_CODE:
        return None
    h = h[h["AWARD"] == DES_CODE[key]]
    if key == "allstar":
        confs = {c: _des_view(h[h["CONF"] == c], f"{label} · {c}", DES_CUT[key]) for c in ("East", "West")}
        confs = {c: v for c, v in confs.items() if v}
        return dict(teams=confs) if confs else None
    return _des_view(h, label, DES_CUT.get(key))


IMAGE_RACES = {"mvp": "Most Valuable Player", "roy": "Rookie of the Year", "mip": "Most Improved Player", "dpoy": "Defensive Player of the Year",
               "smoy": "Sixth Man of the Year", "coy": "Coach of the Year", "clutch": "Clutch Player of the Year"}    # one-winner races get a Save image button


def race_data(d, heads=None):
    """Every tab's chart: the five highest today, each with a value per saved day, and today's top eight."""
    import json
    out = {}
    for key, label, award, what, accent in RACES:
        h = d["hist"][d["hist"]["AWARD"] == award]
        if h.empty and award == "Most Improved (win)":                 # before the win chance was saved
            h, what = d["hist"][d["hist"]["AWARD"] == "Most Improved"], "chance of a top-five finish"
        if h.empty:
            continue
        wide = h.pivot_table(index="DATE", columns="Player", values="CHANCE").fillna(0.0).sort_index()
        latest = wide.iloc[-1].sort_values(ascending=False)
        teams = h.sort_values("DATE").drop_duplicates("Player", keep="last").set_index("Player")["TEAM"]
        first = wide.index[0]
        moves = week_moves(wide, teams)
        track = track_record(key, d["models"][key])[3] if key in d.get("models", {}) else ""
        latest_top = list(latest.index[:2])
        if heads and key in heads:
            hl = heads[key]
        elif len(latest_top) == 2:
            hl = headline(wide, latest_top, label)
        else:
            hl = ("", "")
        teams_view = None
        proj = {"allnba": d.get("nba"), "alldef": d.get("def"), "allrookie": d.get("rook")}.get(key)
        if proj is not None:
            teams_view = {}
            for t in sorted(set(proj["PROJECTED"]) - {""}, key=TEAM_ORDER.get):
                word = {"1st": "First", "2nd": "Second", "3rd": "Third"}[t]
                # "this team or better" (Dec 31, user): the Second Team chart is 1st + 2nd, so a projected Second Teamer's
                # number isn't split with the First Team he narrowly misses. Players projected for a better team are left off.
                tiers_up = [u for u in TEAM_ORDER if TEAM_ORDER[u] <= TEAM_ORDER[t]]
                ht = d["hist"][d["hist"]["AWARD"].isin([f"{award} ({u})" for u in tiers_up])]
                wt = (ht.pivot_table(index="DATE", columns="Player", values="CHANCE", aggfunc="sum").fillna(0.0).sort_index().clip(upper=1.0)
                      if len(ht) else wide)
                now_t = wt.iloc[-1]
                placed_at = dict(zip(proj["Player"], proj["PROJECTED"]))
                higher = {p for p, u in placed_at.items() if u and TEAM_ORDER.get(u, 9) < TEAM_ORDER[t]}
                members = [p for p in proj.loc[proj["PROJECTED"] == t, "Player"] if p in wt.columns]
                # the projected five, plus anyone else (not projected higher) with a real shot at this team or better
                extra = [p for p in now_t.sort_values(ascending=False).index
                         if len(ht) and now_t[p] >= TEAM_SHOW_MIN and p not in members and p not in higher]
                shown = sorted(members + extra[:TEAM_SHOW_MAX - len(members)], key=lambda p: -now_t[p])
                f0 = wt.index[0]
                th = team_headline(label, word, members, now_t, dict(zip(proj["Player"], proj["PROJECTED"])), week_ago(wt)) if len(ht) else (*hl, None)
                if th[2] and th[2] not in shown:                        # the headline's challenger is always drawn
                    if len(shown) >= TEAM_SHOW_MAX:                         # make room by dropping the weakest extra, never a pick
                        drop = [p for p in shown if p not in members][-1:]
                        shown = [p for p in shown if p not in drop]
                    shown = shown + [th[2]]
                    shown = sorted(shown, key=lambda p: -now_t[p])
                teams_view[t] = dict(label=f"{label} {word} Team" + (" or better" if TEAM_ORDER[t] > 1 else ""), h=th[0], sub=th[1],
                                     what=(f"chance of making the {word} Team" + (" or better" if TEAM_ORDER[t] > 1 else "")) if len(ht) else what,
                                     moves=week_moves(wt.drop(columns=[p for p in higher if p in wt.columns]), teams) if len(ht) else moves,
                                     start=f"{f0:%Y-%m-%d}", days=[(x - f0).days for x in wt.index], labels=[day(x) for x in wt.index],
                                     series=[dict(name=show(p), vals=[round(float(v), 4) for v in wt[p]]) for p in shown],
                                     today=[dict(name=show(p), team=teams.get(p, ""), v=round(float(now_t[p]), 4)) for p in shown],
                                     # Save image's player picker: the twelve likeliest for this team, more than the chart draws
                                     pool=[dict(name=show(p), team=teams.get(p, ""), v=round(float(now_t[p]), 4),
                                                vals=[round(float(v), 4) for v in wt[p]]) for p in now_t.sort_values(ascending=False).index if p not in higher][:12]
                                     if len(ht) else None)
        if key == "allstar" and d.get("star") is not None:
            teams_view = conference_views(d, wide, teams, label, hl)
        out[key] = dict(teams=teams_view, h=hl[0], sub=hl[1], moves=moves, track=track, label=label, what=what, accent=accent, start=f"{first:%Y-%m-%d}",
                        days=[(t - first).days for t in wide.index], labels=[day(t) for t in wide.index],
                        series=[dict(name=show(p), vals=[round(float(v), 4) for v in wide[p]]) for p in latest.index[:5]],
                        today=[dict(name=show(p), team=teams.get(p, ""), v=round(float(v), 4)) for p, v in latest.head(8).items()])
        mk = d.get("markets", {}).get(key, ({},))[0]
        real = {show(p): round(float(mk[A.norm_name(p)]), 4) for p in latest.index[:5] if A.norm_name(p) in mk}
        out[key].update(full=IMAGE_RACES.get(key), mk=real if len(real) >= 3 else None)
        out[key]["des"] = deserving_data(key, label)     # for Save image: no market column for one price
        if key == "allstar" and d.get("star_des_lead"):
            out[key]["deslead"] = d["star_des_lead"]
    return json.dumps(out, ensure_ascii=False)


CHART_JS = r"""
const RACES = __RACES__;
// phones draw on a narrower canvas so the text stays readable without a sideways swipe (Dec 27)
const PHONE = window.matchMedia('(max-width: 600px)').matches, W = PHONE ? 400 : 700, X0 = 44, X1 = W - 60, LX = X1 + 10, STEP = PHONE ? 14 : 7, ns = 'http://www.w3.org/2000/svg';
const TIERC = __TIERC__;
const pc = (v) => (v < .01 ? '<1' : Math.round(v * 100)) + '%';
const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'})[c]);
const lastName = (n) => { const p = n.split(' '); return ['Jr.', 'Sr.', 'II', 'III', 'IV'].includes(p[p.length - 1]) && p.length > 2 ? p[p.length - 2] + ' ' + p[p.length - 1] : p[p.length - 1]; };
const pick = {};                                   // team shown in a team award's chart
let view = null;
let mode = 'voters';                               // the chart: voter chances, or the most-deserving ranks
const desPick = {};                                // All-Star's conference in the deserving view
function modeSeg(key) {
  const m = document.getElementById('modeseg'), base = RACES[key];
  m.hidden = !base.des; if (!base.des) mode = 'voters';
  m.querySelectorAll('.segb').forEach((b) => { b.classList.toggle('on', b.dataset.m === mode);
    b.style.setProperty('--tc', base.accent); b.style.setProperty('--tb', base.accent + '24'); });
}
function tabsOn(key) {
  document.querySelectorAll('.tab').forEach((b) => { const on = b.dataset.race === key;
    if (on && b.parentElement.scrollWidth > b.parentElement.clientWidth)        // a phone's scrolling row: keep it in view
      b.parentElement.scrollTo({left: b.offsetLeft - b.parentElement.offsetLeft - 40, behavior: 'smooth'});
    b.setAttribute('aria-selected', on); b.style.background = on ? RACES[b.dataset.race].accent + '26' : '';
    b.style.borderColor = on ? RACES[b.dataset.race].accent : ''; b.style.color = on ? '#EEF0F3' : ''; });
}
const ord = (n) => n + (n % 100 >= 11 && n % 100 <= 13 ? 'th' : ['th', 'st', 'nd', 'rd'][n % 10] || 'th');
// Most deserving: each player's rank by our deserving model, night by night (1 at the top); team races show the cut
function drawDes(key) {
  const base = RACES[key], D = base.des;
  const confs = D.teams ? Object.keys(D.teams) : null;
  const c = confs ? (desPick[key] = desPick[key] || ((pick[key] || '').split(' ')[0] in D.teams ? pick[key].split(' ')[0] : confs[0])) : null;
  const r = Object.assign({accent: base.accent, rank: true}, confs ? D.teams[c] : D);
  view = r; current = key;
  const seg = document.getElementById('chart-seg');
  seg.hidden = !confs;
  seg.innerHTML = confs ? confs.map((k) => `<button class="segb${k === c ? ' on' : ''}" data-ct="${k}" style="--tc:${base.accent};--tb:${base.accent}24">${k}</button>`).join('') : '';
  seg.querySelectorAll('.segb').forEach((b) => b.addEventListener('click', () => { desPick[key] = b.dataset.ct; drawDes(key); }));
  const span = Math.max(1, r.days[r.days.length - 1]);
  const x = (d) => X0 + d / span * (X1 - X0), y = (v) => 20 + (v - 1) / (r.ymax - 1) * 240;
  r.y = y;
  const path = (vals) => { let a = '', on = false;
    vals.forEach((v, i) => { if (v == null) { on = false; return; }
      a += (on ? ' L' : ' M') + x(r.days[i]).toFixed(1) + ' ' + y(v).toFixed(1); on = true; });
    return a || 'M0 0'; };
  let g = '';
  const ticks = [1, ...[5, 10, 15, 20].filter((t) => t < r.ymax)];
  for (const t of ticks) g += `<line x1="${X0}" x2="${X1}" y1="${y(t)}" y2="${y(t)}" stroke="#23262D"/><text x="36" y="${y(t) + 4}" fill="#969CA7" font-size="11" text-anchor="end" font-family="JetBrains Mono, monospace">${ord(t)}</text>`;
  for (let d = 0; d <= span; d += STEP) {
    const first = new Date(r.start + 'T12:00:00'); first.setDate(first.getDate() + d);
    g += `<text x="${x(d)}" y="290" fill="#969CA7" font-size="11" text-anchor="middle" font-family="JetBrains Mono, monospace">${first.toLocaleString('en-US', {month: 'short'}) + ' ' + first.getDate()}</text>`;
  }
  if (r.cut) { const yc = y(r.cut + .5);
    g += `<line x1="${X0}" x2="${X1}" y1="${yc}" y2="${yc}" stroke="#A3A8B2" stroke-width="1" stroke-dasharray="4 4"/>`; }
  r.series.slice(2).forEach((s) => { g += `<path d="${path(s.vals)}" fill="none" stroke="#5B616B" stroke-width="1.25"/>`; });
  const colors = [r.accent, '#E4E7EC'];
  r.series.slice(0, 2).reverse().forEach((s, j) => { const col = colors[1 - j];
    g += `<path d="${path(s.vals)}" fill="none" stroke="${col}" stroke-width="2" stroke-linejoin="round"/>`;
    const v = s.vals[s.vals.length - 1];
    if (v != null) g += `<circle cx="${x(span)}" cy="${y(v)}" r="4" fill="${col}" stroke="#0C0D10" stroke-width="2"/>`; });
  let last = -99;
  r.series.map((s) => s.vals[s.vals.length - 1]).filter((v) => v != null).sort((a, b) => a - b).forEach((v) => {
    const yv = Math.max(y(v), last + 14); last = yv;
    g += `<text x="${LX}" y="${yv + 4}" fill="${r.series.findIndex((s) => s.vals[s.vals.length - 1] === v) < 2 ? '#EEF0F3' : '#969CA7'}" font-size="12" font-family="JetBrains Mono, monospace">${ord(v)}</text>`; });
  g += `<line id="guide" x1="0" x2="0" y1="20" y2="260" stroke="#A3A8B2" stroke-width="1" stroke-dasharray="2 3" opacity="0"/>`;
  g += `<g id="dots"></g><rect x="${X0}" y="0" width="${X1 - X0}" height="270" fill="transparent" id="hit"/>`;
  const svg = document.getElementById('chart-svg'); svg.setAttribute('viewBox', `0 0 ${W} 300`); svg.innerHTML = g;
  svg.setAttribute('aria-label', `${r.label}, rank by who deserves it most, ${r.labels[0]} to ${r.labels[r.labels.length - 1]}`);
  document.getElementById('saverace').hidden = false;
  const who = document.getElementById('savewho');            // team races: pick the player; the last one in to start
  who.hidden = !r.cut;
  if (r.cut) { const keep = who.value;
    who.innerHTML = r.today.map((p) => `<option value="${esc(p.name)}">${esc(p.name)} · ${ord(p.rank)}</option>`).join('');
    who.value = r.today.some((p) => p.name === keep) ? keep : (r.today.find((p) => p.rank === r.cut) || r.today[0]).name; }
  document.getElementById('chart-title').textContent = `${r.label} · who deserves it most, night by night`;
  document.getElementById('chart-legend').innerHTML = r.series.slice(0, 2).map((s, j) =>
      `<span><span class="key" style="background:${colors[j]}"></span>${esc(lastName(s.name))}</span>`).join('')
    + (r.series.length > 2 ? `<span><span class="key" style="background:#5B616B;height:1px"></span>${r.cut ? 'Others near the cut' : 'Next ' + ['', 'one', 'two', 'three'][r.series.length - 2]}</span>` : '')
    + (r.cut ? `<span><svg width="16" height="4" style="vertical-align:middle;margin-right:6px" aria-hidden="true"><line x1="0" y1="2" x2="16" y2="2" stroke="#A3A8B2" stroke-width="1" stroke-dasharray="4 4"/></svg>Top ${r.cut} make it</span>` : '');
  document.getElementById('today-title').innerHTML = `<span class="mark" style="background:${r.accent}"></span>${esc(r.label)} · most deserving today`;
  document.getElementById('today-sub').textContent = r.cut ? `Rank by our deserving model, around the ${ord(r.cut)} spot. It ignores what voters will do.`
    : 'Rank by our deserving model. It ignores what voters will do.';
  document.getElementById('today-bars').innerHTML = (r.above && r.above.length ? `<div style="font-size:13px;line-height:1.5;color:#A3A8B2;padding-bottom:6px"><span style="color:#969CA7">Also in, ranked 1st–${ord(r.above.length)}:</span> ${r.above.map(esc).join(', ')}</div>` : '') + r.today.map((p) =>
    `<div class="barline"${r.cut && p.rank === r.cut ? ' style="border-bottom:1px solid #A3A8B2;padding-bottom:10px"' : ''}><span>${esc(p.name)} <span style="color:#969CA7;font-size:12px">${esc(p.team)}</span></span><span class="num" style="font-size:13px">${ord(p.rank)}</span></div>`).join('');
  document.getElementById('track').innerHTML = `<a href="method.html#${key}">How who deserves it is measured</a>`;
  const m = r.moves, mrow = (p, col) => `<div class="barline" style="font-size:13px"><span>${esc(p.name)} <span style="color:#969CA7;font-size:12px">${esc(p.team)}</span></span>`
    + `<span class="num" style="font-size:12px;color:#A3A8B2">${ord(p.was)} → <span style="color:${col}">${ord(p.now)}</span></span></div>`;
  document.getElementById('movers').innerHTML = !m || !(m.up.length + m.down.length) ? '' :
    `<div style="display:flex;flex-direction:column;gap:3px"><h2 style="font-size:13px">Since ${esc(m.since)}</h2><div class="sub">Biggest climbs and drops in a week</div></div>`
    + (m.up.length ? `<div class="mv"><span class="mvh" style="color:#4ADE80">▲ Climbing</span>${m.up.map((p) => mrow(p, '#4ADE80')).join('')}</div>` : '')
    + (m.down.length ? `<div class="mv"><span class="mvh" style="color:#F87171">▼ Dropping</span>${m.down.map((p) => mrow(p, '#F87171')).join('')}</div>` : '');
  modeSeg(key); tabsOn(key); fitMovers();
}
function fitMovers() {          // a long list on the right (the team races' deserving view): the week's moves go under the chart
  const mv = document.getElementById('movers'), slot = document.getElementById('movers-left'), right = document.getElementById('track').parentElement, left = slot.parentElement;
  if (mv.parentElement !== right) { right.appendChild(mv); mv.classList.remove('left'); }
  const tall = (el) => { const k = [...el.children].filter((c) => c.offsetHeight); return k.length ? k[k.length - 1].getBoundingClientRect().bottom - k[0].getBoundingClientRect().top : 0; };
  if (mv.innerHTML && right.offsetTop === left.offsetTop && tall(right) - tall(left) > 120) { slot.appendChild(mv); mv.classList.add('left'); }
}
addEventListener('resize', fitMovers);
function draw(key) {
  const base = RACES[key]; if (!base) return;
  modeSeg(key);
  if (mode === 'des' && base.des) return drawDes(key);
  const t = base.teams ? (pick[key] = pick[key] || Object.keys(base.teams)[0]) : null;
  const r = t && base.teams[t] ? Object.assign({}, base, base.teams[t]) : base;
  view = r;
  const seg = document.getElementById('chart-seg');
  seg.hidden = !base.teams;
  seg.innerHTML = base.teams ? Object.keys(base.teams).map((k) =>
    `<button class="segb${k === t ? ' on' : ''}" data-ct="${k}" style="--tc:${(TIERC[k] || [base.accent])[0]};--tb:${(TIERC[k] || [0, 'rgba(244,114,182,.14)'])[1]}">${{'1st': 'First', '2nd': 'Second', '3rd': 'Third'}[k] || k}</button>`).join('') : '';
  seg.querySelectorAll('.segb').forEach((b) => b.addEventListener('click', () => { pick[key] = b.dataset.ct; draw(key); syncTable(key); }));
  if (r.h) { document.getElementById('headline').textContent = r.h; document.getElementById('headsub').textContent = r.sub; }
  const ht = document.getElementById('herotrack');
  if (ht) ht.innerHTML = r.track ? `Tested on seasons the model never saw: <b>${esc(r.track.charAt(0).toLowerCase() + r.track.slice(1))}</b>. <a href="method.html#${key}" style="color: inherit; text-decoration: underline">How it's tested</a>` : '';
  const span = Math.max(1, r.days[r.days.length - 1]);
  const peak = Math.max(...r.series.flatMap((s) => s.vals));
  const top = [.1, .2, .4, .6, .8, 1].find((t) => t >= peak * 1.08) || 1;            // the axis fits the race
  const x = (d) => X0 + d / span * (X1 - X0), y = (v) => 260 - v / top * 240;
  const pt = (i, vals) => x(r.days[i]).toFixed(1) + ' ' + y(vals[i]).toFixed(1);
  const path = (vals) => { let solid = 'M' + pt(0, vals), gap = '';
    for (let i = 1; i < vals.length; i++) {
      if (r.days[i] - r.days[i - 1] > 2) { gap += 'M' + pt(i - 1, vals) + ' L' + pt(i, vals) + ' '; solid += ' M' + pt(i, vals); }
      else solid += ' L' + pt(i, vals); }
    return [solid, gap || 'M0 0']; };
  const colors = [r.accent, '#E4E7EC'];
  let g = '';
  for (const f of [0, .25, .5, .75, 1]) { const v = f * top;
    g += `<line x1="${X0}" x2="${X1}" y1="${y(v)}" y2="${y(v)}" stroke="#23262D"/><text x="36" y="${y(v) + 4}" fill="#969CA7" font-size="11" text-anchor="end" font-family="JetBrains Mono, monospace">${+(v * 100).toFixed(1)}%</text>`; }
  for (let d = 0; d <= span; d += STEP) {
    const first = new Date(r.start + 'T12:00:00'); first.setDate(first.getDate() + d);
    const lab = first.toLocaleString('en-US', {month: 'short'}) + ' ' + first.getDate();
    g += `<text x="${x(d)}" y="290" fill="#969CA7" font-size="11" text-anchor="middle" font-family="JetBrains Mono, monospace">${lab}</text>`;
  }
  r.series.slice(2).forEach((s) => { const [a, b] = path(s.vals);
    g += `<path d="${a}" fill="none" stroke="#5B616B" stroke-width="1.25"/><path d="${b}" fill="none" stroke="#5B616B" stroke-width="1.25" stroke-dasharray="2 4"/>`; });
  r.series.slice(0, 2).reverse().forEach((s, j) => { const c = colors[1 - j], [a, b] = path(s.vals);
    g += `<path d="${a}" fill="none" stroke="${c}" stroke-width="2" stroke-linejoin="round"/><path d="${b}" fill="none" stroke="${c}" stroke-width="2" stroke-dasharray="3 5" opacity=".7"/>`;
    const v = s.vals[s.vals.length - 1];
    g += `<circle cx="${x(span)}" cy="${y(v)}" r="4" fill="${c}" stroke="#0C0D10" stroke-width="2"/>`; });
  const ends = r.series.slice(0, 2).map((s) => [y(s.vals[s.vals.length - 1]), pc(s.vals[s.vals.length - 1]), '#EEF0F3']);
  if (r.series.length > 2) { const rest = Math.max(...r.series.slice(2).map((s) => s.vals[s.vals.length - 1]));
    ends.push([y(rest), '≤' + Math.max(1, Math.ceil(rest * 100)) + '%', '#969CA7']); }
  ends.sort((a, b) => a[0] - b[0]); let last = -99;
  for (const [yy, t, c] of ends) { const yv = Math.max(yy, last + 14); last = yv;
    g += `<text x="${LX}" y="${yv + 4}" fill="${c}" font-size="12" font-family="JetBrains Mono, monospace">${esc(t)}</text>`; }
  g += `<line id="guide" x1="0" x2="0" y1="20" y2="260" stroke="#A3A8B2" stroke-width="1" stroke-dasharray="2 3" opacity="0"/>`;
  g += `<g id="dots"></g><rect x="${X0}" y="0" width="${X1 - X0}" height="270" fill="transparent" id="hit"/>`;
  document.getElementById('chart-svg').setAttribute('viewBox', `0 0 ${W} 300`); document.getElementById('chart-svg').innerHTML = g;
  current = key;
  document.getElementById('saverace').hidden = false;
  const who = document.getElementById('savewho');            // team races: pick the player the image is about
  who.hidden = !!r.full;
  if (!r.full) { const keep = who.value;
    const list = r.pool || r.today;
    who.innerHTML = list.map((p) => `<option value="${esc(p.name)}">${esc(p.name)}</option>`).join('');
    if (list.some((p) => p.name === keep)) who.value = keep; }
  document.getElementById('chart-svg').setAttribute('aria-label', `${r.label} ${r.what}, ${r.labels[0]} to ${r.labels[r.labels.length - 1]}`);
  document.getElementById('chart-title').textContent = `${r.label} · ${r.what}, day by day`;
  const gaps = r.days.some((t, i) => i && t - r.days[i - 1] > 2);
  document.getElementById('chart-legend').innerHTML = r.series.slice(0, 2).map((s, j) =>
      `<span><span class="key" style="background:${colors[j]}"></span>${esc(lastName(s.name))}</span>`).join('')
    + (r.series.length > 2 ? `<span><span class="key" style="background:#5B616B;height:1px"></span>${r.series.length > 7 ? 'Everyone else' : 'Next ' + ['', 'one', 'two', 'three', 'four', 'five'][r.series.length - 2]}</span>` : '')
    + (gaps ? '<span><svg width="16" height="4" style="vertical-align:middle;margin-right:6px" aria-hidden="true"><line x1="0" y1="2" x2="16" y2="2" stroke="#A3A8B2" stroke-width="2" stroke-dasharray="3 3"/></svg>No update those days</span>' : '');
  const barTop = Math.max(.5, r.today[0] ? r.today[0].v : .5);
  document.getElementById('today-title').innerHTML = `<span class="mark" style="background:${r.accent}"></span>${esc(r.label)} · today`;
  document.getElementById('today-sub').textContent = r.what[0].toUpperCase() + r.what.slice(1);
  document.getElementById('today-bars').innerHTML = r.today.map((p) =>
    `<div class="bar"><div class="barline"><span>${esc(p.name)} <span style="color:#969CA7;font-size:12px">${esc(p.team)}</span></span><span class="num" style="font-size:13px">${pc(p.v)}</span></div>`
    + `<div style="height:2px;background:#23262D" aria-hidden="true"><div style="height:2px;background:${r.accent};width:${Math.max(1, Math.round(p.v / barTop * 100))}%"></div></div></div>`).join('')
    + ((() => { const rest = 1 - r.today.reduce((a, p) => a + p.v, 0);      // winner races: the rest of the field
        return r.what === 'chance of winning' && rest >= 0.005 ? `<div class="barline" style="font-size:13px;color:#969CA7"><span>Everyone else</span><span class="num" style="font-size:13px">${pc(rest)}</span></div>` : ''; })());
  document.getElementById('track').innerHTML = r.track ? `Track record: <a href="method.html#${key}">${esc(r.track)}</a>` : '';
  const m = r.moves, mrow = (p, c) => `<div class="barline" style="font-size:13px"><span>${esc(p.name)} <span style="color:#969CA7;font-size:12px">${esc(p.team)}</span></span>`
    + `<span class="num" style="font-size:12px;color:#A3A8B2">${pc(p.was)} → <span style="color:${c}">${pc(p.now)}</span></span></div>`;
  document.getElementById('movers').innerHTML = !m || !(m.up.length + m.down.length) ? '' :
    `<div style="display:flex;flex-direction:column;gap:3px"><h2 style="font-size:13px">Since ${esc(m.since)}</h2><div class="sub">${esc(r.label)} · ${esc(((t) => t && r.label.includes(t[1] + " Team") ? r.what.replace(t[0], "it") : r.what)(r.what.match(/the (\w+) Team$/)))}, biggest moves in a week</div></div>`
    + (m.up.length ? `<div class="mv"><span class="mvh" style="color:#4ADE80">▲ Rising</span>${m.up.map((p) => mrow(p, '#4ADE80')).join('')}</div>` : '')
    + (m.down.length ? `<div class="mv"><span class="mvh" style="color:#F87171">▼ Falling</span>${m.down.map((p) => mrow(p, '#F87171')).join('')}</div>` : '');
  tabsOn(key); fitMovers();
}
// hover: a guide at the nearest saved day and a box with every line's value then
let current = 'mvp';
// Save image: the race on screen as a picture (award_image.js), with each player's move over the last week
// the Most deserving view: five ranks (around the player picked, in a team race) and two rank lines
function desCanvas() {
  const r = view, base = RACES[current], short = (nm) => lastName(nm).replace(/ (Jr\.|Sr\.|II|III|IV)$/, '');
  const list = r.today, nm = r.cut ? document.getElementById('savewho').value : list[0].name;
  const i = Math.max(0, list.findIndex((p) => p.name === nm)), lo = r.cut ? Math.max(0, Math.min(i - 2, list.length - 5)) : 0;
  const me = list[i], moved = (p) => p.was == null ? 0 : Math.abs(p.was - p.rank);
  const mate = r.cut ? list[i ? i - 1 : 1]                    // the one-winner line beside the leader: the week's biggest mover
    : list.slice(1, 5).reduce((a, p) => moved(p) > moved(a) ? p : a, list[1]);
  const left = me.rank - r.cut;
  const head = !r.cut ? `${me.name} deserves it most`
    : `${me.name} is ${ord(me.rank)}${r.label.includes(' · ') ? ' in the ' + r.label.split(' · ').pop() : ''}, `
      + (left <= 0 ? `inside the top ${r.cut}` : `${left} spot${left > 1 ? 's' : ''} out of the top ${r.cut}`);
  return desImage({race: base.full || r.label, accent: r.accent, through: 'Games through __THROUGH__', head,
    label: 'Rank by our deserving model, not a vote forecast', since: r.moves ? r.moves.since : r.labels[0], cut: r.cut, ymax: r.ymax,
    days: r.days, start: r.start, rows: list.slice(lo, lo + 5).map((p) => ({name: p.name, team: p.team, rank: p.rank, was: p.was, focus: r.cut ? p.name === me.name : false})),
    series: [me, mate].filter((p) => p && p.vals).map((p) => ({short: short(p.name), vals: p.vals}))});
}
function raceCanvas() {
  if (view.rank) return desCanvas();
  const r = view, n = r.days.length - 1, ago = r.days.reduce((a, t, i) => t <= r.days[n] - 7 ? i : a, 0), was = {};
  r.series.forEach((s) => { was[s.name] = s.vals[ago]; });
  if (!r.full) {                                             // a team race: five around the player picked, him in the lead
    const list = r.pool || r.today, nm = document.getElementById('savewho').value || list[0].name;
    (r.pool || []).forEach((p) => { was[p.name] = p.vals[ago]; });
    const i = Math.max(0, list.findIndex((p) => p.name === nm)), lo = Math.max(0, Math.min(i - 2, list.length - 5));
    const me = list[i], d = Math.round(me.v * 100) - Math.round((was[me.name] || 0) * 100);
    const star = r.label.startsWith('All-Star'), mate = list[i ? i - 1 : 1];
    const goal = star ? 'to make the All-Star team' : 'to make the ' + r.label;
    const ser = (name) => (r.pool || []).find((s) => s.name === name) || r.series.find((s) => s.name === name);
    return awardImage({race: star ? r.label.replace(/ (starters|reserves)$/, '') : r.label, accent: r.accent, through: 'Games through __THROUGH__',
      head: `${me.name} ${d >= 3 ? 'climbs to' : d <= -3 ? 'slips to' : 'is at'} ${pc(me.v)} ${goal}`,
      label: r.what[0].toUpperCase() + r.what.slice(1) + ', by our model', market: false, since: r.labels[ago], start: r.start, days: r.days,
      rows: list.slice(lo, lo + 5).map((p) => ({name: p.name, team: p.team, v: p.v, was: was[p.name], market: null, focus: p.name === me.name})),
      series: [me, mate].filter((p) => p && ser(p.name)).map((p) => ({name: p.name, short: lastName(p.name).replace(/ (Jr\.|Sr\.|II|III|IV)$/, ''), vals: ser(p.name).vals}))});
  }
  return awardImage({race: r.full, head: r.h, accent: r.accent, through: 'Games through __THROUGH__', market: !!r.mk, since: r.labels[ago], start: r.start, days: r.days,
    rows: r.today.slice(0, 5).map((p) => ({name: p.name, team: p.team, v: p.v, was: was[p.name], market: r.mk ? r.mk[p.name] : null})),
    series: r.series.slice(0, 2).map((s) => ({name: s.name, short: lastName(s.name).replace(/ (Jr\.|Sr\.|II|III|IV)$/, ''), vals: s.vals}))});
}
document.getElementById('saverace').onclick = (ev) => saveButton(ev.currentTarget, 'award', () => [raceCanvas(), current + (view.rank && !view.cut || !view.rank && view.full ? '' : '-' + (document.getElementById('savewho').value || '').toLowerCase().replace(/[^a-z]+/g, '-')) + (view.rank ? '-deserving.png' : '-race.png')]);
const svgEl = document.getElementById('chart-svg'), tip = document.getElementById('tip');
function hover(ev) {
  const r = view; if (!r) return;
  const box = svgEl.getBoundingClientRect(), wrap = svgEl.closest('.chartwrap').getBoundingClientRect();
  const vx = (ev.clientX - box.left) / box.width * W;
  const span = Math.max(1, r.days[r.days.length - 1]);
  const xs = r.days.map((d) => X0 + d / span * (X1 - X0));
  let i = 0; xs.forEach((v, j) => { if (Math.abs(v - vx) < Math.abs(xs[i] - vx)) i = j; });
  const peak = Math.max(...r.series.flatMap((s) => s.vals));
  const top = [.1, .2, .4, .6, .8, 1].find((t) => t >= peak * 1.08) || 1;
  const yv = r.rank ? r.y : (v) => 260 - v / top * 240;
  const fmt = r.rank ? ord : pc;
  const col = (j) => j === 0 ? r.accent : j === 1 ? '#E4E7EC' : '#969CA7';
  const guide = document.getElementById('guide'); guide.setAttribute('x1', xs[i]); guide.setAttribute('x2', xs[i]); guide.setAttribute('opacity', '.6');
  document.getElementById('dots').innerHTML = r.series.map((s, j) => s.vals[i] == null ? '' :
    `<circle cx="${xs[i]}" cy="${yv(s.vals[i])}" r="${j < 2 ? 3.5 : 2.5}" fill="${col(j)}" stroke="#0C0D10" stroke-width="1.5"/>`).join('');
  const rows = r.series.map((s, j) => [s, j]).filter(([s]) => s.vals[i] != null)
    .sort((a, b) => r.rank ? a[0].vals[i] - b[0].vals[i] : b[0].vals[i] - a[0].vals[i]);
  tip.innerHTML = `<div class="tipd">${esc(r.labels[i])}</div>` + rows.map(([s, j]) =>
    `<div class="tipr"><span><span class="tipk" style="background:${col(j)}"></span>${esc(s.name)}</span><span class="num">${fmt(s.vals[i])}</span></div>`).join('');
  tip.hidden = false;
  const px = box.left - wrap.left + xs[i] / W * box.width, py = ev.clientY - wrap.top;
  const w = tip.offsetWidth, h = tip.offsetHeight;
  tip.style.left = (px + 14 + w > wrap.width ? px - 14 - w : px + 14) + 'px';
  tip.style.top = Math.max(0, Math.min(py - h / 2, wrap.height - h)) + 'px';
}
function unhover() {
  tip.hidden = true; const g = document.getElementById('guide'); if (g) g.setAttribute('opacity', '0');
  const d = document.getElementById('dots'); if (d) d.innerHTML = '';
}
svgEl.addEventListener('pointermove', hover);
svgEl.addEventListener('pointerdown', hover);
svgEl.addEventListener('pointerleave', unhover);

function show(key) {
  document.querySelectorAll('.view').forEach((v) => { v.hidden = v.dataset.view !== key; });
}
// the address keeps the race and, when it's on, the Most deserving view (#allstar-deserving), so a shared link opens there
const setHash = (key) => history.replaceState(null, '', '#' + key + (mode === 'des' && RACES[key].des ? '-deserving' : ''));
document.querySelectorAll('#modeseg .segb').forEach((b) => b.addEventListener('click', () => { mode = b.dataset.m; draw(current); setHash(current); }));
document.querySelectorAll('.tab').forEach((b) => b.addEventListener('click', () => {
  show(b.dataset.race);
  draw(b.dataset.race); setHash(b.dataset.race); }));
const hash0 = location.hash.slice(1), hashKey = hash0.replace(/-deserving$/, '');
if (hashKey !== hash0) mode = 'des';
const start = RACES[hashKey] ? hashKey : 'mvp';
draw(start); show(start);
// a link to one race (#allstar-deserving, #dpoy) opens with that race's headline instead of the MVP one
function setLead(key) {
  const r = RACES[key], award = key !== 'mvp' && r.full ? r.full : r.label;     // "Defensive Player of the Year", not "Defensive Player"
  let h = r.h && r.label !== award ? r.h.replace(r.label, award) : r.h, s = r.sub;
  if (mode === 'des' && r.des) {
    if (r.deslead) [h, s] = r.deslead[desPick[key] || 'East'] || r.deslead.East || [h, s];
    else if (r.des.today && r.des.today.length) { h = `${r.des.today[0].name} deserves ${award} most`; s = 'Ranked by our deserving model, which ignores what voters will do.'; }
  }
  if (h) { document.getElementById('headline').textContent = h; document.getElementById('headsub').textContent = s || ''; }
}
if (RACES[hashKey] && (hashKey !== 'mvp' || mode === 'des')) setLead(start);

// All-NBA: one team at a time (who deserves it, and who voters put there)
function tier(box, t) {
  box.querySelectorAll('.segb').forEach((b) => b.classList.toggle('on', b.dataset.tier === t));
  const all = [...box.querySelectorAll('.tan .trow.body')];
  all.forEach((r, i) => { if (r.dataset.i == null) r.dataset.i = i; });
  // a team's chance is "this team or better" (Dec 31, user): 2nd = 1st + 2nd, so a projected Second Teamer's number
  // isn't split with the First Team he narrowly misses; players projected for a better team leave that team's list
  const ORD = ['1st', '2nd', '3rd'], upto = (ch) => ORD.slice(0, ORD.indexOf(t) + 1).reduce((s, k) => s + (ch[k] || 0), 0);
  const chOf = (r) => !r.dataset.ch ? 0 : t === 'all' ? (JSON.parse(r.dataset.ch).all || 0) : upto(JSON.parse(r.dataset.ch));
  const above = (r) => r.dataset.v && ORD.indexOf(r.dataset.v) < ORD.indexOf(t);
  const byTeam = t !== 'all' && all.some((r) => r.dataset.ch);
  // one team: the players likeliest to make that team or better (5 spots and the next two), highest first, plus whoever deserves it
  const top = byTeam ? new Set([...all].filter((r) => !above(r)).sort((a, b) => chOf(b) - chOf(a)).slice(0, 7)) : null;
  all.forEach((r) => {
    r.hidden = byTeam ? !(top.has(r) || r.dataset.d === t)
      : !(t === 'all' || r.dataset.d === t || r.dataset.v === t || r.dataset.c === t);
    if (r.dataset.ch) {                       // chance of making the team shown (any team under "All")
      const v = chOf(r), c = r.querySelectorAll('[role=cell]:not(.pstat)'), last = c[c.length - 1];
      last.dataset.v = v || 0;                // so Chance sorts by the team shown
      const acc = RACES[box.closest('.view').dataset.view].accent, a = .10 + .55 * Math.pow(Math.min(v, 1), .6);
      const rgb = [1, 3, 5].map((i) => parseInt(acc.slice(i, i + 2), 16)).join(',');
      last.innerHTML = v >= .01 ? `<span class="heat" style="background:rgba(${rgb},${a.toFixed(2)})">${pc(v)}</span>` : pc(v);
      // under the name, every outcome ("1st 43% · 2nd 41% · 3rd <1% · no team 16%"), adding to 100%,
      // so two middling numbers don't read as "then he lands on 3rd"
      const who = r.querySelector('.who'), ch = JSON.parse(r.dataset.ch);
      const tiers = ['1st', '2nd', '3rd'].filter((k) => k in ch);
      if (who && tiers.length > 1 && !who.querySelector('.split')) {
        const none = Math.max(0, 1 - (ch.all || 0));
        const bits = tiers.map((k) => `${k} ${pc(ch[k] || 0)}`).concat(`no team ${pc(none)}`)
          .map((b) => `<span style="white-space:nowrap">${b}</span>`);   // breaks only between items
        who.insertAdjacentHTML('beforeend', `<span class="dsub split">${bits.join(' · ')}</span>`); } } });
  const hd = box.querySelectorAll('.tan .thead [role=columnheader]');
  if (box.querySelector('[data-ch]') && hd.length) { const b = hd[hd.length - 1].querySelector('button.sort');
    b.firstChild.textContent = t === 'all' ? 'Any team' : t === '1st' ? 'This team' : 'This team or better'; }
  box.querySelectorAll('.tbl.sortable').forEach(resort);          // keep the order you picked
}
// put a sortable table in the order its header shows; blanks last both ways
function resort(t) {
  const b = t.querySelector('button.sort.on'); if (!b) return;
  const col = +b.dataset.col, up = b.classList.contains('up');
  const at = (r) => { const c = r.querySelectorAll('[data-v]')[col];
    return !c || c.textContent.trim() === '—' || +c.dataset.v <= -999 ? null : +c.dataset.v; };
  [...t.querySelectorAll('.trow.body')].map((r) => [r, at(r)])
    .sort(([, a], [, c]) => (a === null) - (c === null) || (a === null ? 0 : up ? a - c : c - a)).forEach(([r]) => t.appendChild(r));
}
document.querySelectorAll('.seg:not(.cseg)').forEach((g) => { const box = g.parentElement;
  const key = box.closest('.view') ? box.closest('.view').dataset.view : null;
  g.querySelectorAll('.segb').forEach((b) => b.addEventListener('click', () => {
    tier(box, b.dataset.tier);
    const views = key && RACES[key] && RACES[key].teams ? Object.keys(RACES[key].teams) : [];
    const to = views.includes(b.dataset.tier) ? b.dataset.tier
      : (pick[key] && pick[key].split(' ')[0] === b.dataset.tier) ? pick[key] : views.find((k) => k.split(' ')[0] === b.dataset.tier);
    if (to) { pick[key] = to; if (current === key) draw(key); } }));
  tier(box, g.querySelector('.segb.on').dataset.tier); });
function syncTable(key) {
  const v = document.querySelector(`.view[data-view="${key}"] .seg`);
  if (v) tier(v.parentElement, pick[key].split(' ')[0]);          // "East reserves" -> the table's East
}

// sortable tables: best first on the first click, the other way on the second
document.querySelectorAll('.tbl.sortable').forEach((t) => {
  const btns = t.querySelectorAll('button.sort');
  btns.forEach((b) => b.addEventListener('click', () => {
    const flip = b.classList.contains('on') && !b.classList.contains('up');
    btns.forEach((o) => o.classList.remove('on', 'up')); b.classList.add('on'); if (flip) b.classList.add('up');
    resort(t);
  }));
});

// tap a player's row in any awards table: his season line opens under it (it lives in the row, so it moves with a sort)
const PSTATS = __PSTATS__, PHEAD = ['Games', 'Minutes', 'Points', 'Rebounds', 'Assists', 'Steals', 'Blocks', 'FG', '3P'];
document.querySelectorAll('.view .trow.body[data-p]').forEach((r) => {
  const st = PSTATS[r.dataset.p]; if (!st) return;
  const b = document.createElement('button'), name = r.querySelector('.who').firstElementChild.textContent;
  b.type = 'button'; b.className = 'more'; b.setAttribute('aria-expanded', 'false'); b.setAttribute('aria-label', `${name}: season stats`);
  const w = r.querySelector('.who'), keep = document.createElement('span'), tag = w.children[1];   // the arrow stays beside the team
  keep.style.whiteSpace = 'nowrap'; if (tag) { tag.before(keep); keep.append(tag, ' ', b); } else w.append(' ', b);
  r.classList.add('tap');
  r.addEventListener('click', (ev) => {
    if (ev.target.closest('a, .pstat') || String(getSelection())) return;
    let box = r.querySelector('.pstat');
    if (!box) { box = document.createElement('div'); box.className = 'pstat'; box.setAttribute('role', 'cell'); box.hidden = true;
      box.innerHTML = st.map((v, i) => `<div><b class="num">${v}</b><span>${PHEAD[i]}</span></div>`).join('');
      const a = r.querySelector('.who a.plink');               // the rest is on his page
      if (a) box.insertAdjacentHTML('beforeend', `<a class="allst" href="${a.getAttribute('href')}#all-stats">See all his stats →</a>`);
      r.appendChild(box); }
    box.hidden = !box.hidden; b.setAttribute('aria-expanded', String(!box.hidden));
    if (!box.hidden && !window._ps) { window._ps = 1; if (window.goatcounter && goatcounter.count) goatcounter.count({path: 'awards/stats', title: 'awards/stats', event: true}); }
  });
});
"""


def headline(wide, lead, label="MVP"):
    """The headline for a one-winner race, from its saved days: who leads, by how much, since when."""
    a, b = lead
    va, vb = wide[a].iloc[-1], wide[b].iloc[-1]
    leader = wide.idxmax(axis=1)
    since = leader[leader != a].index.max()
    led_from = wide.index[0] if pd.isna(since) else leader[leader.index > since].index.min()
    rest = wide.iloc[-1].drop([a, b]).max() if wide.shape[1] > 2 else 0.0
    # the week's story first (who moved), then where things stand. A week = the nearest saved day 7+ days back.
    back = wide.index[wide.index <= wide.index[-1] - pd.Timedelta(days=7)]
    wk = wide.loc[back.max()] if len(back) else wide.iloc[0]
    gap, gap_wk = va - vb, wk[a] - wk[b]
    rise = (wide.iloc[-1] - wk).drop(a)
    riser = rise.idxmax() if len(rise) else None
    new_lead = led_from > wide.index[0] and (wide.index[-1] - led_from).days <= 7
    A_, B_ = last_name(a), last_name(b)
    if new_lead and va >= 0.15:
        h = f"{A_} takes over the {label} race" if gap >= 0.1 else f"{A_} edges past {B_} for the {label} lead"
    elif va < 0.25:
        if riser is not None and rise[riser] >= 0.05:
            h = f"{last_name(riser)} is the riser in a wide-open {label} race"
        elif gap < 0.03:
            h = f"{A_} and {B_} share the lead in a wide-open {label} race"
        else:
            h = f"{A_} leads a crowded {label} field"
    elif gap_wk - gap >= 0.1 and gap < 0.3:
        h = f"{B_} is closing in on {A_}"
    elif wk[a] - va >= 0.1:
        h = f"{A_} still leads the {label} race, but it's tightening"
    elif gap - gap_wk >= 0.1:
        h = f"{A_} is pulling away"
    elif gap >= 0.3:
        if va >= 0.75:
            h = f"{A_} is running away with {label}"
        elif (wide.index[-1] - led_from).days >= 21:
            h = f"It's {A_}'s {label} race to lose"
        else:
            h = f"{A_} has pulled away"
    elif gap >= 0.1:
        h = f"{A_} leads the {label} race"
    else:
        h = f"{A_} and {B_} are neck and neck"
    if led_from > wide.index[0] and (wide.index[-1] - led_from).days <= 10:
        led = f"{a} took the lead on {day(led_from)}"
    elif led_from > wide.index[0]:
        led = f"{a} has led every day since {day(led_from)}"
    else:
        led = f"{a} has led every day since we started tracking on {day(led_from)}"
    sub = f"{led} and sits at {short(va)}, with {b} at {short(vb)} and nobody else above {max(1, math.ceil(rest * 100))}%."
    return h, sub


def wins_line(des, col, n=3):
    """"Wembanyama 6.8, Dončić 4.5, ...": the numbers behind a deserving ranking's top names."""
    return ", ".join(f"{last_name(show(r['Player']))} {r[col]:.1f}" for _, r in des.sort_values("RANK").head(n).iterrows())


def mvp_table(d):
    now = d["now"]
    voters = now[now["AWARD"] == "MVP"].sort_values("CHANCE", ascending=False).head(8)
    tracker = lookup(now[now["AWARD"] == "MVP (B-Ref tracker)"], "CHANCE")
    market = d["markets"]["mvp"][0]
    des = lookup(d["mvp_des"], "RANK")
    val = lookup(d["mvp_des"], "VALUE")
    rows, views = [], []
    for _, r in voters.iterrows():
        k = A.norm_name(r["Player"])
        t = tracker.get(k) or None
        rows.append((r["Player"], r["TEAM"], [pct(r["CHANCE"]), pct(market.get(k)), pct(t), with_sub(ordinal(des.get(k)), wins_sub(val.get(k)))], "", "#1A1C21"))
        views.append(dict(name=r["Player"], voters=r["CHANCE"], market=market.get(k, 0), tracker=t or 0, des=des.get(k)))
    v = pd.DataFrame(views)
    paras = []
    firsts = {c: v.loc[v[c].idxmax(), "name"] for c in ("voters", "market", "tracker")}
    firsts["des"] = v.loc[v["des"].idxmin(), "name"]
    if len(set(firsts.values())) == 1:
        seconds = {c: v.sort_values(c, ascending=(c == "des")).iloc[1]["name"] for c in ("voters", "market", "tracker", "des")}
        same2 = len(set(seconds.values())) == 1
        paras.append(("Everyone has the same top two." if same2 else "Everyone has the same leader.",
                      f"{firsts['voters']} is first in all four" + (f", and {seconds['voters']} second." if same2 else ".")))
    else:
        paras.append(("The four disagree at the top.", "First: " + "; ".join(
            f"{n} ({lab})" for lab, n in zip(("our voters", "market", "B-Ref", "deserving"), firsts.values())) + "."))
    sources = v[["voters", "market", "tracker"]]
    spread = sources.max(axis=1) - sources.min(axis=1)
    o = spread.iloc[2:].idxmax() if len(v) > 2 else None             # the biggest split outside the top two
    if o is not None and spread[o] >= 0.05:
        r = v.loc[o]
        hi = sources.loc[o].idxmax()
        name = {"voters": "our voter model", "market": "the market", "tracker": "Basketball-Reference’s tracker"}
        others = [name[c] for c in ("voters", "market", "tracker") if c != hi]
        paras.append((f"{last_name(r['name'])} is the outlier.",
                      f"{name[hi][0].upper() + name[hi][1:]} gives him {short(r[hi])}; "
                      + (lambda a, b: f"{others[0]} and {others[1]} both have him at {a}." if a == b else f"{others[0]} and {others[1]} have him at {a} and {b}.")(
                          short(r[[c for c in ('voters', 'market', 'tracker') if c != hi][0]]), short(r[[c for c in ('voters', 'market', 'tracker') if c != hi][1]]))))
    return table("MVP", "t4", "minmax(0, 1fr) 64px 64px 72px 76px", ["Voters", "Market", "B-Ref", "Deserving"], rows,
                 sortable=True, accent=ACCENT["mvp"]), notes(
        paras, "Click a column to sort by it. Deserving ranks wins added so far, averaged over two ratings: ours and a second version "
               "trained on BPM (" + wins_line(d["mvp_des"], "VALUE") + "). The Players page uses ours alone, so its wins differ a little. A dash means that source doesn’t list him.")


# ---------------------------------------------------------------- MIP, DPOY

def mip_table(d):
    p = d["mip"].copy()
    saved = d["now"][d["now"]["AWARD"] == "Most Improved (win)"]
    if len(saved):
        p["WIN_PCT"] = p["Player"].map(saved.set_index("Player")["CHANCE"] * 100).fillna(0.0)
    full = p.sort_values("WIN_PCT", ascending=False)
    p = full.head(8)                     # as many as the list by the chart
    market = d["markets"]["mip"][0]
    des = lookup(d["mip_des"], "RANK")
    climb = {A.norm_name(r.Player): f"{ordinal(r.STATURE_BEFORE)[0]} → {ordinal(r.STATURE_NOW)[0]}" for r in d["mip_des"].itertuples()
             if pd.notna(r.STATURE_BEFORE) and pd.notna(r.STATURE_NOW)}
    # the notes name the market's favorite and the most improved player: both get a row, even outside the voters' top six
    named = {max(market, key=market.get) if market else None, A.norm_name(d["mip_des"].iloc[0]["Player"])}
    extra = full[full["Player"].map(A.norm_name).isin(named) & ~full["Player"].isin(p["Player"])]
    p = pd.concat([p, extra])
    rows = []
    for _, r in p.iterrows():
        k = A.norm_name(r["Player"])
        rows.append((r["Player"], r["TEAM"], [pct(r["WIN_PCT"] / 100)] + ([pct(market.get(k))] if market else []) + [with_sub(ordinal(des.get(k)), climb.get(k))], "", "#1A1C21"))
    ours, = p["Player"].head(1)
    mk = max(market, key=market.get) if market else None
    mk_name = next((n for n in d["mip"]["Player"] if A.norm_name(n) == mk), mk)
    best = d["mip_des"].iloc[0]["Player"]
    if not market:
        paras = [("Same answer twice.", f"{ours} leads both our voter model and the deserving ranking.")] if ours == best else [
            ("Two different answers.", f"Our voter model favors {ours}, but {best} has improved most.")]
    elif ours == mk_name == best:
        paras = [("Everyone agrees on the favorite.", f"{ours} leads our voter model, the market and the deserving ranking.")]
    elif ours == mk_name:
        paras = [("Voters and the market agree.", f"Both favor {ours}, but {best} has improved most.")]
    else:
        paras = [("Three different questions.", f"Our voter model favors {ours}, the market {mk_name}, and {best} has improved most.")]
    if best not in set(full["Player"]):     # left out of the voter model's field, so he has no row: say why
        paras[0] = (paras[0][0], paras[0][1] + f" {last_name(show(best))} isn't in the table because voters almost never pick "
                    "a second-year player or a past All-NBA pick, so the voter model leaves them out.")
    paras.append(("How improvement is measured.",
                  "Both of our models compare a player with his best of the last three seasons, not just last season, "
                  "so a bounce-back from a down or short year doesn’t count as a breakout."))
    return table("Most Improved", "t3", "minmax(0, 1fr) 64px 64px 76px" if market else "minmax(0, 1fr) 64px 76px",
                 ["Voters"] + (["Market"] if market else []) + ["Deserving"], rows,
                 sortable=True, accent=ACCENT["mip"]), notes(
        paras, "Under each deserving rank: where his rating ranked in the league before, and now. "
        "A dash under Deserving: under 1,000 minutes in his last full season, so there’s nothing to measure from.")


def roy_table(d):
    """Rookie of the Year: the voter model's chance (the chart's), his scoring, and wins added among rookies."""
    p = d["now"][d["now"]["AWARD"] == "Rookie of the Year"].sort_values("CHANCE", ascending=False)
    des = d["rook_des"]
    rank, val = lookup(des, "RANK"), lookup(des, "VALUE")
    m = season_rows()
    pts = dict(zip(m["K"], m["PTS"]))
    best = des.iloc[0]
    shown = [(r.Player, r.TEAM, r.CHANCE) for r in p.head(8).itertuples()]
    if A.norm_name(best["Player"]) not in {A.norm_name(x[0]) for x in shown}:      # the notes name him: he gets a row
        chance = dict(zip(p["Player"].map(A.norm_name), p["CHANCE"]))
        shown.append((best["Player"], best["TEAM"], chance.get(A.norm_name(best["Player"]), 0.0)))
    rows = []
    for name, team, ch in shown:
        k = A.norm_name(name)
        ppg = pts.get(k)
        rows.append((name, team, [pct(ch), ("—", DIM, -999) if ppg is None or pd.isna(ppg) else (f"{ppg:.1f}", INK, float(ppg)),
                                  with_sub(ordinal(rank.get(k)), wins_sub(val.get(k)))], "", "#1A1C21"))
    ours = shown[0][0]
    if A.norm_name(ours) == A.norm_name(best["Player"]):
        paras = [("Same answer twice.", f"{show(ours)} leads both our voter model and the deserving ranking.")]
    else:
        k = A.norm_name(ours)
        paras = [("Two different answers.", f"Our voter model favors {show(ours)}, but {show(best['Player'])} has added the most wins"
                  + (f" ({show(ours)} is {ordinal(rank[k])[0]})" if k in rank else "") + ".")]
    paras.append(("Why they can differ.", "Rookie voters reward scoring most, then minutes and games played. Wins added also counts his "
                  "shooting efficiency, passing and defense."))
    return table("Rookie of the Year", "t3", "minmax(0, 1fr) 64px 64px 76px", ["Voters", "Points", "Deserving"], rows,
                 sortable=True, accent=ACCENT["roy"]), notes(
        paras, "The eight likeliest winners. Points is per game. Deserving ranks rookies by wins added so far.")


def smoy_table(d):
    p = d["smoy"].copy()
    p["CHANCE"] = p["WIN_PCT"].astype(float) / 100
    saved = d["now"][d["now"]["AWARD"] == "Sixth Man of the Year"]              # what the chart shows, when saved
    if len(saved):
        p["CHANCE"] = p["Player"].map(saved.set_index("Player")["CHANCE"]).fillna(0.0)
    p = p.sort_values("CHANCE", ascending=False).head(8)
    market = d["markets"]["smoy"][0]
    des = d["smoy_des"]
    rank = lookup(des, "RANK")
    val = lookup(des, "BENCH_VALUE")
    rows = []
    for _, r in p.iterrows():
        k = A.norm_name(r["Player"])
        bench = (f'{int(r["BENCH_GP"])}/{int(r["GP"])}', INK if r["BENCH_GP"] > r["GP"] / 2 else DIM, float(r["BENCH_GP"] / max(r["GP"], 1)), None)
        rows.append((r["Player"], r["TEAM"], [pct(r["CHANCE"])] + ([pct(market.get(k))] if market else []) + [with_sub(ordinal(rank.get(k)), wins_sub(val.get(k))), bench], "", "#1A1C21"))
    ours = p["Player"].iloc[0]
    mk = max(market, key=market.get) if market else None
    mk_name = next((n for n in d["smoy"]["Player"] if A.norm_name(n) == mk), mk)
    best = des.iloc[0]["Player"]
    if not market:
        paras = [("Same answer twice.", f"{ours} leads both our voter model and the deserving ranking.")] if ours == best else [
            ("Two different answers.", f"Our voter model favors {ours}, but {best} has done the most off the bench.")]
    elif ours == mk_name == best:
        paras = [("Everyone agrees on the favorite.", f"{ours} leads our voter model, the market and the deserving ranking.")]
    elif ours == mk_name:
        paras = [("Voters and the market agree.", f"Both favor {ours}, but {best} has done the most off the bench.")]
    elif mk_name == best:
        paras = [("The market sides with the numbers.", f"Our voter model favors {ours}; the market and the deserving ranking favor {best}.")]
    else:
        paras = [("Three different answers.", f"Our voter model favors {ours}, the market {mk_name}, and {best} has done the most off the bench.")]
    top = p["CHANCE"].iloc[0]
    if top < 0.25:
        paras.append(("Nobody has a grip on it.", f"The favorite is at {short(top)}. Sixth Man voters lean on scoring and team "
                      "record, and both are still noisy a month in."))
    if not market:
        paras.append(("No betting market yet.", "Almost nobody is betting on this award, so there’s no real price to compare with."))
    return table("Sixth Man", "t4", "minmax(0, 1fr) 64px 64px 76px 64px" if market else "minmax(0, 1fr) 64px 76px 64px",
                 ["Voters"] + (["Market"] if market else []) + ["Deserving", "Bench"], rows,
                 sortable=True, accent=ACCENT["smoy"]), notes(
        paras, "Bench is games off the bench of games played; to qualify he has to come off the bench more often than he "
               "starts. Deserving ranks wins added in bench minutes, averaged over our rating and a second version trained on BPM (" + wins_line(des, "BENCH_VALUE") + ").")


def dpoy_table(d):
    p = d["dpoy"].copy()
    saved = d["now"][d["now"]["AWARD"] == "Defensive Player of the Year"]        # what the chart shows, when saved
    if len(saved):
        p["WIN_CHANCE"] = p["Player"].map(saved.set_index("Player")["CHANCE"]).fillna(0.0)
    p = p.sort_values("WIN_CHANCE", ascending=False).head(8)      # as many as the list by the chart
    market = d["markets"]["dpoy"][0]
    des = d["dpoy_des"]
    rank, asg = lookup(des, "RANK"), lookup(des, "ASSIGNMENT_RANK")
    val = lookup(des, "DVALUE")
    rows = []
    for _, r in p.iterrows():
        k = A.norm_name(r["Player"])
        rows.append((r["Player"], r["TEAM"], [pct(r["WIN_CHANCE"])] + ([pct(market.get(k))] if market else []) + [with_sub(ordinal(rank.get(k)), wins_sub(val.get(k), nd=2)), ordinal(asg.get(k))], "", "#1A1C21"))
    top = des.iloc[0]
    leads = [lab for c, lab in (("ADVANCED_RANK", "advanced numbers"), ("DEFENDED_RANK", "opponent shooting"),
                                ("ACTIVITY_RANK", "activity"), ("ASSIGNMENT_RANK", "assignment")) if top[c] == 1]
    paras = [("What assignment means.",
              f"How good the scorers he guards are, ranked among {len(des)} rotation players. It counts toward the deserving "
              "rank, at half weight for centers: they rank low on it because their team puts them on other centers or the "
              "weakest scorer so they can roam and protect the rim.")]
    if market and any(market.get(A.norm_name(n)) is None for n in p["Player"]):
        paras.append(("A dash under Market", "means no real betting behind that player's price yet, so we leave it out."))
    if leads:
        paras.append((f"{top['Player']} deserves it most.",
                      "He leads the league in " + (", ".join(leads[:-1]) + " and " + leads[-1] if len(leads) > 1 else leads[0]) + "."))
    return table("Defensive Player of the Year", "t4", "minmax(0, 1fr) 56px 56px 72px 80px" if market else "minmax(0, 1fr) 56px 72px 80px",
                 ["Voters"] + (["Market"] if market else []) + ["Deserving", "Assignment"], rows, sortable=True, accent=ACCENT["dpoy"]), notes(paras)


# ---------------------------------------------------------------- Coach of the Year

def coy_table(d):
    """Voters' chance (the chart's, when today is saved), the record against the preseason forecast, and the
    deserving rank: how far the team has outplayed its players' ratings (coaches.deserving_coy)."""
    p = d["coy"].copy()
    saved = d["now"][d["now"]["AWARD"] == "Coach of the Year"]
    if len(saved):
        p["WIN_CHANCE"] = p["COACH"].map(saved.set_index("Player")["CHANCE"]).fillna(0.0)
    p = p.sort_values("WIN_CHANCE", ascending=False).head(8)
    des = d["coy_des"]
    rank = dict(zip(des["COACH"], des["RANK"]))
    cval = dict(zip(des["COACH"], des["VALUE"]))
    gp = d["coy_gp"]
    rows = []
    for _, r in p.iterrows():
        g = int(gp.get(r["TEAM"], 0))
        w = int(round(r["W_PCT"] * g))
        over = r["OVER_EXPECT"] * 82
        rows.append((r["COACH"], r["TEAM"], [(f"{w}–{g - w}", INK, float(r["W_PCT"])),
                                             (f"{over:+.0f}", INK if over > 0 else DIM, float(over)),
                                             pct(r["WIN_CHANCE"]), with_sub(ordinal(rank.get(r["COACH"])), None if pd.isna(cval.get(r["COACH"], np.nan)) else (lambda v: f"{v:+.1f} wins" if abs(v) < 0.95 else f"{v:+.0f} win" + ("" if abs(round(v)) == 1 else "s"))(cval[r['COACH']]))], "", "#1A1C21"))
    lead, top = p.iloc[0], des.iloc[0]
    paras = [(f"Why voters like {lead['COACH']}.", f"{lead['TEAM']} is on pace for {lead['W_PCT'] * 82:.0f} wins against a "
              f"preseason betting line of {lead['EXP_W_PCT'] * 82:.1f}, and is the {ordinal(lead['SEED'])[0]} seed in its conference. "
              "Voters reward beating the line most, then a high seed."),
             (f"{top['COACH']} has earned it most.", f"{top['TEAM']} is {top['EXCESS']:+.1f} points a game better than its "
              f"players’ ratings from before the season say it should be, worth about {top['VALUE']:+.0f} win{'' if abs(round(top['VALUE'])) == 1 else 's'} over a season "
              "after allowing for luck this early."),
             ("Read the deserving rank loosely.", "Outplaying your players’ past ratings is partly coaching and partly young "
              "players improving, health and luck. It barely repeats from one season to the next, even under the same coach.")]
    return table("Coach of the Year", "t4", "minmax(0, 1fr) 64px 72px 56px 72px", ["Record", "vs line", "Voters", "Deserving"],
                 rows, sortable=True, accent=ACCENT["coy"], sorted_by=2), notes(paras, "vs line: wins above the preseason over/under "
                 "over 82 games, at the current pace. Early in the season the voter chances are pulled toward each other: the "
                 "leader after 22 games went on to win in 2 of the last 10 seasons.")


# ---------------------------------------------------------------- All-NBA

def allnba_table(d):
    return teams_table(d, "allnba", d["nba"], d["nba_des"], "All-NBA", ("1st", "2nd", "3rd"), "wins added",
                       "Chance is his chance of making the team shown or a better one (any team under All teams, which also lists the closest others). It comes from simulating "
                       "the vote 20,000 times, so each team's chances add up to its five spots; even the top players stop "
                       "near 80% for some team, because they still have to play 65 games.")


def allrookie_table(d):
    return teams_table(d, "allrookie", d["rook"], d["rook_des"], "All-Rookie", ("1st", "2nd"), "wins added",
                       "Chance is his chance of making the team shown or a better one (either team under All teams, which also lists the closest others). There is no games minimum "
                       "for this one. Early in the season the chances are pulled toward each other: in past seasons a "
                       "rookie's first weeks said much less about his spring than the model's full-season fit assumes.")


def reputation_line(d):
    """The two players past All-Defensive picks help most: chance with the voter model against the same model fitted
    without past selections (only players with 40%+ either way, gaps of 15+ points). "" if there's no such pair."""
    r, n = d.get("def"), d.get("def_norep")
    if r is None or n is None:
        return ""
    try:
        m = r[["Player", "CHANCE"]].merge(n[["Player", "CHANCE"]], on="Player", how="left", suffixes=("", "_N")).fillna({"CHANCE_N": 0.0})
        m = m[(m["CHANCE"] >= 0.4) & (m["CHANCE"] - m["CHANCE_N"] >= 0.15)].assign(G=lambda z: z["CHANCE"] - z["CHANCE_N"]).sort_values("G", ascending=False).head(2)
    except Exception:
        return ""
    if not len(m):
        return ""
    pc = lambda v: f"{v * 100:.0f}%"
    bits = [f"{show(x.Player)} ({pc(x.CHANCE)} to make a team, {pc(x.CHANCE_N)} on this season alone)" if i == 0
            else f"{show(x.Player)} ({pc(x.CHANCE)} vs {pc(x.CHANCE_N)})" for i, x in enumerate(m.itertuples())]
    return f"Voters lean on reputation: past All-Defensive picks help {' and '.join(bits)} most. "


def alldef_table(d):
    rep = reputation_line(d) or "Voters lean on reputation here, so a first-timer needs better numbers than a past pick. "
    return teams_table(d, "alldef", d["def"], d["def_des"], "All-Defensive", ("1st", "2nd"), "defensive wins added",
                       "Chance is his chance of making the team shown or a better one (either team under All teams, which also lists the closest others). " + rep.strip())


def teams_table(d, key, voters, des, award, tiers, measure, foot):
    """Who deserves each team next to where voters will put him, one team at a time. voters: the voter model's
    predictions (CHANCE, PROJECTED); des: the deserving list (RANK, DESERVES)."""
    spots = 5 * len(tiers)
    vote = voters[voters["PROJECTED"] != ""]
    team_of = lookup(vote, "PROJECTED")
    chance = lookup(voters, "CHANCE")
    saved = d["now"][d["now"]["AWARD"] == award]                      # match the chart when today was saved
    if len(saved):
        chance.update(lookup(saved, "CHANCE"))
    per_team = {t: lookup(voters, f"CHANCE_{t.upper()}") for t in tiers if f"CHANCE_{t.upper()}" in voters}
    for t in per_team:
        saved_t = d["now"][d["now"]["AWARD"] == f"{award} ({t})"]
        if len(saved_t):
            per_team[t].update(lookup(saved_t, "CHANCE"))
    gp = lookup(voters, "GP")
    team_games = lookup(voters, "TEAM_GAMES") if "TEAM_GAMES" in voters else {}
    deserving = des[des["RANK"] <= spots]
    extra = vote[~vote["Player"].map(A.norm_name).isin(deserving["Player"].map(A.norm_name))]
    rank_all = lookup(des, "RANK")
    dcol = "DVALUE" if "DVALUE" in des else "VALUE"
    dval = lookup(des, dcol)
    rows, ups, downs = [], [], []
    entries = [(r.RANK, r.Player, r.TEAM, r.DESERVES) for r in deserving.itertuples()]
    entries += [(rank_all.get(A.norm_name(r.Player)), r.Player, r.TEAM, "") for r in extra.itertuples()]
    for rank, name, team, deserves in entries:
        k = A.norm_name(name)
        v = team_of.get(k, "")
        dn, vn = TEAM_ORDER.get(deserves), TEAM_ORDER.get(v)
        arrow = "" if dn == vn else (" ↑" if vn and (not dn or vn < dn) else " ↓")
        if dn and vn and vn < dn:
            ups.append((name, v))
        elif dn and vn and vn > dn:
            downs.append((name, v))
        rows.append((name, team, [with_sub(("@chip:" + deserves if deserves else "—", DIM, -99999 if rank is None or pd.isna(rank) else -int(rank)), wins_sub(dval.get(k), nd=2 if dcol == "DVALUE" else 1)),
                                  (("@chip:" + v if v else "—") + ("@arrow:" + arrow if arrow else ""), INK if arrow else "#5B616B",
                                   -99999 if vn is None else round(float(chance.get(k) or 0) - 10 * vn, 4)),    # by team, then chance
                                  pct(chance.get(k))],
                     f'<span role="cell" class="num r" style="font-size: 12px; color: {DIM}">{"—" if rank is None or pd.isna(rank) else int(rank)}</span>',
                     "#1A1C21", f' data-d="{deserves}" data-v="{v}"'
                     + (" data-ch='" + json.dumps({**{t: round(float(per_team[t].get(k, 0) or 0), 4) for t in per_team},
                                                   "all": round(float(chance.get(k, 0) or 0), 4)}) + "'" if per_team else "")))
    by_rank = lambda names: sorted(names, key=lambda n: rank_all.get(A.norm_name(n), 99))
    firsts_d = set(deserving.loc[deserving["DESERVES"] == "1st", "Player"])
    firsts_v = set(vote.loc[vote["PROJECTED"] == "1st", "Player"])
    paras = []
    if firsts_d == firsts_v:
        paras.append(("Both lists agree on the First Team.", _join(by_rank(firsts_d)) + " make it on both, for now."))
    else:
        paras.append(("The First Team is up for grabs.", f"The two lists share {len(firsts_d & firsts_v)} of five: voters pick "
                      f"{_join(by_rank(firsts_v - firsts_d))}, the numbers {_join(by_rank(firsts_d - firsts_v))}."))
    moved = []
    if ups:
        moved.append("voters lift " + _join([n for n, _ in ups]) + " a team")
    if downs:
        moved.append("drop " + _join([n for n, _ in downs]) + " one")
    if moved:
        paras.append(("The edges are where they split.", (moved[0][0].upper() + moved[0][1:] + (", and " + moved[1] if len(moved) > 1 else "")) + "."))
    out_d = [r for r in deserving.itertuples() if A.norm_name(r.Player) not in team_of]
    if out_d or len(extra):
        bits = []
        swaps = max(len(out_d), len(extra))                     # one out, one in: a swap
        more = max(0, swaps - 2)
        out_d, extra = out_d[:2], extra.head(2)
        for r in out_d:
            bits.append(f"{r.Player} is {ordinal(r.RANK)[0]} in {measure}, but voters give him {short(chance.get(A.norm_name(r.Player), 0))} to make {'either' if len(tiers) == 2 else 'any'} team")
        for r in extra.itertuples():
            k = A.norm_name(r.Player)
            rk = rank_all.get(k)
            bits.append(f"they take {r.Player} instead, {ordinal(rk)[0] if rk else 'well down'} in {measure}"
                        + (f" after playing {int(gp[k])} of his team’s {int(team_games[k])} games" if gp.get(k, 99) < 0.8 * team_games.get(k, 0) else ""))
        tail = f"; and {more} more like these" if more else ""
        paras.append((f"Swaps in the {spots}." if swaps > 1 else f"One swap in the {spots}.", _cap("; ".join(bits)) + tail + "."))
    word = {"1st": "First", "2nd": "Second", "3rd": "Third"}
    picker = ('<div class="seg" role="group" aria-label="Team shown">'
              + "".join(f'<button class="segb{" on" if t == "1st" else ""}" data-tier="{t}" style="--tc: {TIER[t][0]}; --tb: {TIER[t][1]}">'
                        f'{word[t]} Team</button>' for t in tiers)
              + f'<button class="segb" data-tier="all" style="--tc: #EEF0F3; --tb: rgba(238,240,243,.08)">All teams</button></div>')
    html_out = picker + table(award, "tan", "28px minmax(0, 1fr) 76px 76px 64px", ["Deserves", "Voters", "Chance"], rows,
                              lead='<span role="columnheader" class="r">#</span>', accent=ACCENT[key], sortable=True, sorted_by=2 if per_team else 0)
    agree = len(set(vote["Player"].map(A.norm_name)) & set(deserving["Player"].map(A.norm_name)))
    inn, out_ = vote, voters[voters["PROJECTED"] == ""]           # in the voter model's own order (if he plays enough games)
    h = f"The {award} First Team " + ("looks settled" if firsts_d == firsts_v else "is up for grabs")
    sub = f"Voters and {measure} agree on {agree} of {spots} spots."
    if len(inn) and len(out_):
        sub += f" Last one in: {inn.nsmallest(1, 'CHANCE').iloc[0]['Player']}; first one out: {out_.iloc[0]['Player']}."
    return _chips(html_out), notes(paras, f"Click a column to sort by it. The # column is his rank in {measure}. An arrow by his team marks a disagreement: ↑ voters put him on a higher team, ↓ lower or off. " + foot), (h, sub)


def allstar_table(d):
    """Each conference's 12: where voters put him (starter or reserve) next to his rank in wins added."""
    vote, des = d["star"], d["star_des"]
    chance = lookup(vote, "PICK_CHANCE")             # live, with the teammate tax, so it follows the ranking
    team_games = lookup(d["nba"], "TEAM_GAMES")
    played = dict(zip(d["standings"]["TEAM"], d["standings"]["W"] + d["standings"]["L"]))
    rows, paras, hurt, bubble, shared = [], [], [], {}, 0
    for conf in ("East", "West"):
        v = vote[(vote["CONF"] == conf) & (vote["SPOT"] != "next")]
        de = des[des["CONF"] == conf]
        rank = lookup(de, "RANK")
        sval = lookup(de, "VALUE")
        top = de[de["RANK"] <= 12]
        extra = top[~top["Player"].map(A.norm_name).isin(v["Player"].map(A.norm_name))]
        entries = [(r.RANK, r.Player, r.TEAM, r.SPOT, r.AVAILABLE, r.GP) for r in v.itertuples()]
        entries += [(None, r.Player, r.TEAM, "", None, r.GP) for r in extra.itertuples()]
        shown_k = {A.norm_name(x[1]) for x in entries}
        entries += [(r.RANK, r.Player, r.TEAM, "", None, r.GP) for r in vote[(vote["CONF"] == conf) & (vote["RANK"] == 13)].itertuples()
                    if A.norm_name(r.Player) not in shown_k]
        for vr, name, team, spot, avail, gp in entries:
            k = A.norm_name(name)
            dr = rank.get(k)
            rows.append((name, team, [with_sub(ordinal(dr, good=12), wins_sub(sval.get(k))) if dr is not None else ("—", DIM, -999),
                                      ("@spot:" + spot.title() if spot else "—", INK if spot else "#5B616B", -(int(vr) if vr is not None else 999)),
                                      pct(chance.get(k))],
                         f'<span role="cell" class="num r" style="font-size: 12px; color: {DIM}">{"—" if vr is None else int(vr)}</span>',
                         "#1A1C21", f' data-c="{conf}"'))
            if avail is not None and avail < 0.8 and k in team_games:
                hurt.append(f"{name} has played {int(gp)} of {int(played.get(team, team_games[k]))}")
        allv = vote[vote["CONF"] == conf]
        bubble[conf] = (allv[allv["RANK"] == 12]["Player"].iloc[0] if (allv["RANK"] == 12).any() else None,
                        allv[allv["RANK"] == 13]["Player"].iloc[0] if (allv["RANK"] == 13).any() else None)
        shared += 12 - len(extra)
        snubbed = [r.Player for r in extra.itertuples()]
        lifted = [r.Player for r in v.itertuples() if (rank.get(A.norm_name(r.Player)) or 99) > 12]
        same = 12 - len(snubbed)
        line = f"Voters and wins added share {same} of 12."
        if snubbed:
            line += f" The numbers would add {_join(snubbed[:3])}" + (f" (and {len(snubbed) - 3} more)" if len(snubbed) > 3 else "")
            line += f"; voters take {_join(lifted[:3])}" + (f" (and {len(lifted) - 3} more)" if len(lifted) > 3 else "") + " instead."
        paras.append((f"The {conf}.", line))
        # a link to the All-Star deserving view leads with this (#allstar-deserving): who the numbers would add
        lead = d.setdefault("star_des_lead", {})
        if snubbed:
            lead[conf] = [f"{_join(snubbed[:3])} {'have' if len(snubbed) > 1 else 'has'} earned {conf} All-Star spots voters won’t give them"
                          if len(snubbed) > 1 else f"{snubbed[0]} has earned an {conf} All-Star spot voters won’t give him",
                          f"The {conf}’s 12 most deserving, ranked by wins added so far. Voters’ likely picks take {_join(lifted[:3])} instead."]
        else:
            lead[conf] = [f"Voters and the numbers agree on the {conf} All-Stars", f"The {conf}’s 12 most deserving, by wins added so far, match voters’ likely picks."]
    if hurt:
        paras.append(("Games missed.", _cap(_join(hurt)) + " of their teams’ games. Voters forgive about a dozen missed "
                      "by the vote; past that, each game cuts the odds by about a third."))
    picker = ('<div class="seg" role="group" aria-label="Conference shown">'
              + "".join(f'<button class="segb{" on" if c == "East" else ""}" data-tier="{c}" style="--tc: {ACCENT["allstar"]}; '
                        f'--tb: rgba(244,114,182,.14)">{c}</button>' for c in ("East", "West")) + "</div>")
    html_out = picker + table("All-Star", "tan", "28px minmax(0, 1fr) 76px 76px 64px", ["Deserves", "Voters", "Chance"], rows,
                              lead='<span role="columnheader" class="r">#</span>', accent=ACCENT["allstar"], sortable=True, sorted_by=1)
    import re
    html_out = re.sub(r"@spot:(Starter|Reserve)", lambda m: f'<span class="chip" style="color: {ACCENT["allstar"] if m.group(1) == "Starter" else MUTED}; '
                      f'background: {"rgba(244,114,182,.14)" if m.group(1) == "Starter" else "rgba(163,168,178,.10)"}">{m.group(1)}</span>', html_out)
    h = "Voters and the numbers mostly agree" if shared >= 20 else "Voters and the numbers split on the All-Star bubble"
    bits = [f"in the {c}, {i} is the last one in and {o} the first one out" for c, (i, o) in bubble.items() if i and o]
    sub = f"They share {shared} of 24 spots. " + (_cap("; ".join(bits)) + "." if bits else "")
    return html_out, (h, sub), notes(paras, "Click a column to sort by it. The # column is where voters rank him in his conference (five starters, then seven reserves); Deserves "
                                  "ranks him by wins added. Chance also counts games missed and the teammate tax (coaches rarely pick two from "
                                  "a middling team), which the chart above leaves out, so the two can differ, most for Stephen Curry.")


def _cap(t):
    return t[:1].upper() + t[1:]


def _chips(text):
    """Turn the @chip:1st / @arrow: markers in the All-NBA table into tier chips: gold, silver, bronze."""
    import re

    def chip(m):
        tier, arrow = m.group(1), m.group(2) or ""
        fg, bg = TIER[tier]
        a = f'<span class="arr">{e(arrow.strip())}</span>' if arrow else ""
        return f'<span class="chip" style="color: {fg}; background: {bg}">{tier}</span>{a}'
    text = re.sub(r"@chip:(1st|2nd|3rd)(?:@arrow:([^<]+))?", chip, text)
    return re.sub(r"—@arrow:([^<]+)", lambda m: f'—<span class="arr">{e(m.group(1).strip())}</span>', text)


def _join(names):
    names = list(names)
    if not names:
        return "nobody"
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


# ---------------------------------------------------------------- track record

def clutch_table(d):
    """Voters' chance (the chart's, when today is saved) with the clutch numbers behind it."""
    p = d["clutch"].copy()
    saved = d["now"][d["now"]["AWARD"] == "Clutch Player of the Year"]
    if len(saved):
        p["CHANCE"] = p["Player"].map(saved.set_index("Player")["CHANCE"]).fillna(0.0)
    p = p.sort_values("CHANCE", ascending=False)
    pts_rank = p["PTS"].rank(ascending=False, method="min")
    add_rank = p["PTS_ADDED"].rank(ascending=False, method="min")
    des = d["clutch_des"]
    des_rank = lookup(des, "RANK")
    shown = list(p.head(8).index) + [i for i in p.index if des_rank.get(A.norm_name(p.at[i, "Player"]), 99) <= 3 and i not in p.head(8).index]
    rows = []
    for i, r in p.loc[shown].iterrows():
        dr = des_rank.get(A.norm_name(r["Player"]))
        rows.append((show(r["Player"]), r["TEAM"], [(f"{r['PTS']}", INK, float(r["PTS"])),
                                                    (f"{round(r['PTS_ADDED']) or 0:+d}", INK if r["PTS_ADDED"] > 0 else DIM, float(r["PTS_ADDED"])),
                                                    ordinal(dr, good=3),
                                                    pct(r["CHANCE"])], "", "#1A1C21"))
    lead = p.iloc[0]
    top_des = des.iloc[0]
    lead_des = des_rank.get(A.norm_name(lead["Player"]))
    paras = [(f"Why voters like {show(lead['Player'])}.",
              f"{int(lead['PTS'])} clutch points, {ordinal(int(pts_rank[lead.name]))[0]} in the league, on {lead['TS_PCT']:.0%} "
              f"true shooting: {lead['PTS_ADDED']:+.0f} points above what average clutch shooting would score on the same shots "
              f"({ordinal(int(add_rank[lead.name]))[0]}). Voters weigh the volume about three times as much as the efficiency."),
             (("Voters and the numbers agree." if top_des["Player"] == lead["Player"] else f"{show(top_des['Player'])} has earned it most."),
              f"{show(top_des['Player'])}: {top_des['PTS_ADDED']:+.0f} points above average shooting on {int(top_des['PTS'])} clutch points"
              + (" without a turnover." if top_des["TOV"] == 0 else f", {top_des['VALUE']:+.0f} after his {int(top_des['TOV'])} turnover"
                 + ("s." if top_des["TOV"] > 1 else "."))
              + ("" if top_des["Player"] == lead["Player"] else
                 f" {show(lead['Player'])} is {ordinal(lead_des)[0] if lead_des else 'outside the pool'} by that measure: voters reward his volume.")),
             ("Small numbers.", "Clutch time is the last five minutes with the score within five: a few minutes a game, so a "
              "hot week moves the board. Early in the season the chances are pulled toward each other.")]
    return table("Clutch Player of the Year", "t4", "minmax(0, 1fr) 56px 64px 72px 72px", ["Points", "vs avg", "Deserves", "Voters"],
                 rows, sortable=True, accent=ACCENT["clutch"], sorted_by=3), notes(paras, "Deserves: rank by points above average shooting "
                 "minus turnovers (each worth the league's clutch points per possession); it ignores voters and volume. "
                 "vs avg: clutch points minus what the league's clutch true shooting would score on his shots "
                 "and free throws. There's no 65-game minimum for this award. The award "
                 "started in 2023-24, so the model learns from three votes.")


# how each model is scored on past seasons (every season predicted by a model fitted without that season's votes):
# kind "winner": the real winner's rank by the model; "spots": how many of the real team spots it filled.
# rules: simple yardsticks to beat, as (plain words, check column, how a column counts as a hit)
SCORE = {
    "mvp": ("winner", "WINNER_RANK", [("the best impact rating on a top-three team", "TOP_TEAM_RATING"), ("the top scorer", "TOP_SCORER")]),
    "roy": ("winner", "WINNER_RANK", [("the top-scoring rookie", "TOP_SCORER_RANK")]),
    "mip": ("winner", "WINNER_RANK", [("the biggest scoring jump", "BIGGEST_SCORING_JUMP_RANK")]),
    "dpoy": ("winner", "WINNER_RANK", [("the best defensive impact rating", "BEST_D_RATING"), ("the most blocks", "MOST_BLOCKS"),
                                       ("the most defensive win shares", "MOST_DEF_WS")]),
    "smoy": ("winner", "WINNER_RANK", [("the top-scoring bench player", "TOP_SCORER_RANK")]),
    "allstar": ("spots", "RIGHT_OF_24", [("each conference's 12 top scorers", "BY_POINTS"), ("each conference's 12 best impact ratings", "BY_RATING")]),
    "allnba": ("spots", "RIGHT_OF_15", [("the top 15 in wins added", "BY_WINS"), ("the top 15 in BPM", "BY_BPM"), ("the top 15 scorers", "BY_POINTS")]),
    "coy": ("winner", "WINNER_RANK", [("the best record", "BEST_RECORD"), ("the biggest improvement", "MOST_IMPROVED")]),
    "clutch": ("winner", "WINNER_RANK", [("the top clutch scorer", "TOP_SCORER_RANK"),
                                         ("the most clutch points above average shooting", "MOST_ADDED_RANK")]),
    "allrookie": ("spots", "RIGHT_OF_10", [("the 10 top-scoring rookies", "BY_POINTS"), ("the 10 rookies playing the most minutes", "BY_MINUTES")]),
    "alldef": ("spots", "RIGHT_OF_10", [("the top 10 in defensive impact rating", "BY_D_RATING"), ("the top 10 in defensive BPM", "BY_DBPM"),
                                         ("the top 10 in steals plus blocks", "BY_STOCKS")]),
}


def track_record(key, m):
    """(one-line summary, per-season cells [(season, text, good)], best rule's line) for a model's held-out seasons."""
    kind, col, rules = SCORE[key]
    c = m.check
    n = len(c)
    if kind == "winner":
        hits = int((c[col] == 1).sum())
        score = lambda r: int((c[r] == 1).sum()) if r.endswith("_RANK") else int((c[r] == c["WINNER"]).sum())
        best = max(rules, key=lambda r: score(r[1]))
        line = f"Picked the winner in {hits} of {n} past seasons, and had him in its top three in {int((c[col] <= 3).sum())}."
        rule = f"Going by {best[0]} picks {score(best[1])} of {n}."
        cells = [(s, ordinal(v)[0], v == 1) for s, v in zip(c["SEASON"], c[col])]
        short_line = f"Picked the winner {hits} of {n} past seasons"
    else:
        spots = int(col.rsplit("_", 1)[1])
        avg = c[col].mean()
        best = max(rules, key=lambda r: c[r[1]].mean())
        line = f"Named {avg:.1f} of the {spots} real picks a season, on average, over {n} past seasons."
        rule = f"Taking {best[0]} gets {c[best[1]].mean():.1f}; the model beat that in {int((c[col] > c[best[1]]).sum())} of {n} seasons."
        cells = [(s, f"{v}/{spots}", v > r) for s, v, r in zip(c["SEASON"], c[col], c[best[1]])]
        short_line = f"Named {avg:.1f} of {spots} real picks a season"
    return line, rule, cells, short_line


def label(k):
    if k == "PRIOR":
        return "past votes"
    import coaches as C
    if k in COY_LABELS:
        return COY_LABELS[k]
    if k in C.COY_FEATURES:
        return C.COY_FEATURES[k]
    return A.LABELS.get(k) or {"MINUTES_PG": "minutes", "GAMES": "games played"}.get(k, k.replace("_", " ").lower())


COY_LABELS = {"SEED": "a high seed", "OVER_EXPECT": "beating the preseason expectation", "WIN_CHANGE": "improving on last season",
              "W_PCT": "the team's record", "NET": "net rating", "PART_SEASON": "coaching only part of the season",
              "FIRST_YEAR": "a first season with the team", "PAST_WINS": "having won it before", "LAST_W_PCT": "a bad team last season",
              "NET_CHANGE": "net rating improvement", "RETURNING": "a returning roster", "EXP_W_PCT": "a high preseason expectation"}


def rewards(m, n=5):
    w = m.weights[m.weights.abs() > 1e-6]
    if isinstance(m, A.ClutchModel):
        return [A.CLUTCH_FEATURES[k] for k, v in w.items() if v > 0], [A.CLUTCH_FEATURES[k] for k, v in w.items() if v < 0]
    if "SEED" in w:                                           # a lower seed number is better: say it the right way round
        w = w.copy(); w["SEED"] = -w["SEED"]
    if "LAST_W_PCT" in w:                                     # a low record last season helps: a turnaround
        w = w.copy(); w["LAST_W_PCT"] = -w["LAST_W_PCT"]
    w = w.head(n)
    up = [label(k) for k, v in w.items() if v > 0]
    down = [label(k) for k, v in w.items() if v < 0]
    return up, down


def read_method(path=ROOT / "site" / "method.md"):
    """Your words for the method page: '## key' sections (intro, voters, deserving, mvp, roy, ...), paragraphs split by
    blank lines, <!-- comments --> ignored. A section left empty doesn't show."""
    import re
    if not path.exists():
        return {}
    text = re.sub(r"<!--.*?-->", "", path.read_text(), flags=re.S)
    out = {}
    for part in re.split(r"^## +", text, flags=re.M)[1:]:
        key, _, body = part.partition("\n")
        paras = [" ".join(p.split()) for p in re.split(r"\n\s*\n", body) if p.strip()]
        if paras:
            out[key.strip().lower()] = paras
    return out


# The rest of the site, on the How it works page. Numbers are from each model's own test (team/README.md,
# player_ranking.fit_rating_model's held-out season); keep them in step when a model changes.
OTHER_METHODS = """
<section class="mcard" id="m-players">
<h2>Player ratings</h2>
<p class="prose">A player's <b>rating</b> is how many points per 100 possessions his team is better with him than with an
average player, split into offense and defense. It's built to match LEBRON, a published impact metric that needs
lineup data and only comes out after the season, using hundreds of box-score and tracking stats that update every
night. Stats are taken per 36 minutes and against each season's league, so playing time doesn't inflate a rating and
the three-point boom doesn't skew the scale.</p>
<p class="prose"><b>Wins added</b> turns that into a total: rating above a replacement-level player, times the minutes he has
actually played: a great 15 minutes a night adds less than a good 35. The Players page ranks by wins added
per game played (shown per 82), so minutes count but games missed don't.
The "deserving" rankings on the awards page average two versions of it, this one and one trained on BPM, another published
metric, so no award rests on a single rating; those wins differ a little from the Players page.</p>
<p><span style="color: #EEF0F3">On 2025-26, a season it never saw, the rating matched LEBRON with a correlation of 0.93</span>
(Basketball-Reference's BPM manages 0.86), and 17 of its top 20 were LEBRON's top 20. It learns to imitate LEBRON, so it
shares LEBRON's blind spots, most of all defense that doesn't show up in the numbers.</p>
</section>
<section class="mcard" id="m-lineups">
<h2>Lineups</h2>
<p class="prose">A group's <b>net rating</b> is its points scored minus points allowed per 100 possessions together. Over a few
hundred minutes that is still mostly luck, so the Lineups page ranks by an <b>adjusted</b> rating: what the players' own ratings and
their team's results predict, moved toward the group's own net rating as its possessions pile up.</p>
<p><span style="color: #EEF0F3">We tested it on the five seasons from 2021-22 to 2025-26, using each group's numbers through Dec 15,
and its players' ratings from the season before, to predict the rest of its season.</span> The adjusted rating did better than raw net rating at every size: a correlation of 0.60 against
0.53 for pairs, 0.53 against 0.42 for trios, 0.45 against 0.28 for 4-man groups and 0.37 against 0.25 for 5-man lineups. Even so, a
5-man lineup's future is hard to call.</p>
<p class="prose"><b>Vs. expected</b> is how far a group's results have been from that prediction. Little of it lasts: the tenth of groups
furthest above expectations by Dec 15, by 9 to 18 points, were only 1.5 to 5 points above them the rest of the way.</p>
</section>
<section class="mcard" id="m-skills">
<h2>Skill rankings</h2>
<p class="prose">Each skill list ranks players by the <b>points a game they add over an average player on the same shots
or plays</b>: catch-and-shoot threes, pull-up jumpers, drives, transition, isolation, pick-and-roll (ball handler and roll man),
post-ups and cuts on offense, and shots at the rim on defense (points saved, with him as the nearest defender). That's how much better than
average he is at it, times how often he does it, so a list needs both efficiency and volume.</p>
<p class="prose">Early in a season a few hot games on a handful of shots can look like a skill, so each player's rate is
pulled toward the league's by a set number of league-average attempts (more for threes, which take longest to settle,
fewer for cuts). Offensive rebounding is ranked by rate instead: the share of his team's misses he grabs while on the
floor. The numbers are NBA.com's tracking and play-type stats; a play only counts as his when he finishes it with a
shot, free throws or a turnover.</p>
<p class="prose">Shot making is measured against the shots themselves: points scored above what an average player
would score on the same shots, using NBA.com's expected field goal percentage for each shot (from player tracking),
twos and threes each against their own. It covers the shooters NBA.com qualifies, about 130 of them, and each player's
total counts as if he'd also taken 150 shots at the expected rate.</p>
<p class="prose">Defensive playmaking estimates takeaways, steals plus charges drawn, the two ways a defender ends the
other team's possession himself, as a rate over his minutes against the league's, pulled toward average for small
samples. Deflections count as evidence of the skill: players who deflect more passes get more steals the next season,
and steals and deflections together predict next season's steals better than either alone, with about two deflections
as telling as one steal. They shape the rating rather than add to it, because across 300 team-seasons a deflection that
didn't become a steal made no measurable difference to points allowed, while each steal was worth about 1.2 points.
Defensive speed is shown beside it but not counted.</p>
<p class="prose">Gravity is NBA.com's own score, shown as it is: how much defensive attention a player draws beyond what the
spacing on the floor predicts, measured when all ten players and the ball are in the frontcourt. 0 is what the spacing
predicts. NBA.com doesn't publish the scale or the full method, so it isn't converted to points, and a player needs 80
tracked minutes to be ranked.</p>
<p>They measure one skill each, not how good a player is: that's the Players page. Rim protection can't see shots a
defender scares off, and some of it is the team's scheme: a center in drop coverage faces more shots at the rim.</p>
</section>
<section class="mcard" id="m-standings">
<h2>Projected standings</h2>
<p class="prose">Each team's strength starts from its point margins, adjusted for opponents and home court. Early in the
season that is pulled toward what the roster says: every player's rating, weighted by his minutes. How hard to pull
was set by freezing past seasons at the same point and checking which setting best predicted the final records.</p>
<p class="prose">Then the rest of the schedule is played out 10,000 times. Each player is expected to play his usual
minutes times how often he has been available in recent seasons, and players on the injury report sit out the games
they're expected to miss. Each run draws the ratings a little differently, because they're estimates, which is where
the win range and the playoff and title odds come from.</p>
<p><span style="color: #EEF0F3">About 20 games in, it misses teams' final win totals by 5.0 wins on average, against 6.3 for
"they'll keep their current pace" and 5.9 for point differential alone</span>, tested on past seasons frozen at that
point. The injury part can't be tested the same way: there are no saved injury reports from past seasons. It can't see
injuries nobody has reported, or trades before they happen.</p>
</section>
<section class="mcard" id="m-contracts">
<h2>Contract value</h2>
<p class="prose"><b>Worth</b> is what the player should produce over the rest of his deal, in dollars: his projected wins each
season (his rating, aged by how players at his age have changed, times expected minutes and games) at the price
teams pay veterans for a win, about 3.8% of the cap per win. Wins that make a contender more likely to win a title
count extra, and a player worth more than the most he can be paid adds the value of holding his rights when the deal
ends. <b>Value</b> is worth minus what he's owed. Options count only when they'd be used: a player option when it
overpays him, a team option when it's a bargain. Age is his age on Feb 1, the usual way to give one for a season.</p>
<p><span style="color: #EEF0F3">Tested on six past seasons (2,405 contract forecasts), its values tracked what players went on
to produce with a correlation of 0.67, against 0.57 for "he'll repeat last season", and it beat that baseline in every
one of the six years.</span> It undersells breakouts and stars, because it expects average growth, and its biggest
misses are players who then barely played.</p>
</section>
<section class="mcard" id="m-trades">
<h2>Trade machine</h2>
<p class="prose">Every player is valued as on the contracts page, from today to the end of his deal. Picks are valued by
what each draft slot has historically produced, with each team's chance of landing each slot simulated from the
projected standings, protections and swaps included. The verdict adds up what each side gets, and the projected
wins move with the players.</p>
<p class="prose">It checks the main CBA rules: salary matching (teams under the cap can absorb salary; teams over the first
apron can't take back more than they send), the hard cap a team takes on by using certain exceptions, the second apron's limits (no combining salaries,
and its future first frozen), and the Stepien rule (no team without a first-round pick in two drafts in a row). It
doesn't model trade exceptions, cap holds, sign-and-trades or no-trade clauses.</p>
<p class="prose"><b>Payroll</b> is this season's salaries, money owed to waived players included; the cap and the tax go by it. The
aprons and hard caps also count bonuses a player isn't expected to earn, so a team's number for the aprons can be higher.</p>
<p><span style="color: #EEF0F3">Priced the way it would have been at the time, 348 real trades from 2020 to 2026 came out even
on average: no lean toward either side.</span> But a single verdict is typically off by about $20M, so read close
calls as close. It values picks above what teams pay for them, by about $9M in a pick-heavy deal.</p>
</section>
<section class="mcard" id="m-ask">
<h2>Ask (beta)</h2>
<p class="prose">Ask answers NBA questions from this site's own data, back to 2015-16. Claude, an AI model made by Anthropic,
reads your question and picks which table and stat answer it; it never writes a number itself. Code checks that choice
against the data, then your browser draws the answer from the same files the pages use, with the date of the latest
games and a link to the page it came from. Ask doesn't do betting, news, quotes or rumors.</p>
<p class="prose"><b>What Ask keeps.</b> The question you typed, the answer it chose and the words of the answer it showed (so we can check it was right and fix it when it wasn't), the page you asked from, and whether
you typed the question or tapped a suggestion, plus when the panel is opened and when an answer's link is tapped. Questions and answers are kept to improve Ask, with emails and phone numbers removed before anything is saved. To count how
many readers come back, your browser stores a random ID made on your device (in local storage, not a cookie), plus a
second one that ends when you close the tab. Once a day it also notes the name of the site that sent you (like x.com or
google), never the full link. There's no account and nothing that identifies you: no name, email, IP
address or device fingerprint. Clearing this site's data in your browser removes the ID. To limit how many questions
one person can ask, a scrambled code made from your connection's address and the date is kept for about a day and
then deleted; the address itself is never stored. Your question is sent to Anthropic to be read, so please don't type
anything personal into the box.</p>
</section>
"""


def _with_scorecard(html):
    """The weekly-copies scorecard (scorecard.py) at the end of the method page's projected-standings section."""
    try:
        import scorecard
        from team_projection import load_games
        sc = scorecard.card(load_games(SEASON), team_name, team_file, section_head, INK, MUTED, DIM, LINE, STANDINGS_ACCENT)
    except Exception as ex:
        print(f"⚠️ method page: projections scorecard skipped ({type(ex).__name__}: {ex})")
        return html
    a = html.find('<section class="mcard" id="m-standings">')
    b = html.find("</section>", a)
    return html if a < 0 or b < 0 or not sc else html[:b] + sc + html[b:]


def method_page(d):
    mine = read_method()
    say = lambda k: "".join(f'<p class="prose">{_md(p)}</p>' for p in mine.get(k, []))
    cards = []
    for key, lab, _, _, accent in RACES:
        m = d["models"][key]
        line, rule, cells, _ = track_record(key, m)
        up, down = rewards(m)
        strip = "".join(f'<div class="sc{" hit" if good else ""}" style="--a: {accent}" title="{e(s)}"><span class="scy">’{s[-2:]}</span>'
                        f'<span class="num">{e(t)}</span></div>' for s, t, good in cells)
        cards.append(f"""<section class="mcard" id="{key}">
<h2><span class="mark" style="background: {accent}"></span>{e(lab)}</h2>
{say(key)}
<p><span style="color: {INK}">{e(line)}</span> {e(rule)}</p>
<div class="strip">{strip}</div>
<p class="foot">What voters reward most: {e(", ".join(up))}{(". Counts against: " + e(", ".join(down))) if down else ""}.</p>
</section>""")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
{share_meta("How it works · Nothing But Numbers", "How the award models, player ratings, projected standings, contract values and trade machine work, and how each was tested on seasons it never saw.", "method.html", eyebrow="How it works", card={"head": "How the numbers work, and how often they've been right"})}
<title>How it works · Nothing But Numbers</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&amp;family=JetBrains+Mono:wght@500&amp;display=swap" rel="stylesheet">
<style>{CSS}</style>
</head>
<body>
<div class="page"><div class="wrap" style="max-width: 880px">
{nav("method")}
<header class="hero" style="display: flex; flex-direction: column; gap: 14px">
<div style="font-size: 12px; letter-spacing: 0.12em; text-transform: uppercase; color: {DIM}">How it works</div>
<h1>How the numbers work</h1>
<p style="margin: 0; font-size: 19px; line-height: 1.5; color: {MUTED}">Who voters will pick for each award and who has earned
it, how good every player is, where every team finishes, and what every contract is worth. Every model here is checked
against seasons it never saw.</p>
<p style="margin: 0; font-size: 14px; color: {DIM}">Jump to: <a href="method.html#awards" style="color: {MUTED}; text-decoration: underline">awards</a> ·
<a href="method.html#m-players" style="color: {MUTED}; text-decoration: underline">player ratings</a> ·
<a href="method.html#m-lineups" style="color: {MUTED}; text-decoration: underline">lineups</a> ·
<a href="method.html#m-skills" style="color: {MUTED}; text-decoration: underline">skills</a> ·
<a href="method.html#m-standings" style="color: {MUTED}; text-decoration: underline">standings</a> ·
<a href="method.html#m-contracts" style="color: {MUTED}; text-decoration: underline">contracts</a> ·
<a href="method.html#m-trades" style="color: {MUTED}; text-decoration: underline">trades</a></p>
</header>
{('<section class="mcard">' + say("intro") + "</section>") if mine.get("intro") else ""}
{('<section class="mcard"><h2>What voters will do</h2>' + say("voters") + "</section>") if mine.get("voters") else ""}
{('<section class="mcard"><h2>Who has earned it</h2>' + say("deserving") + "</section>") if mine.get("deserving") else ""}
<section class="mcard" style="gap: 8px" id="awards">
<h2>The track record</h2>
<p>Each past season is predicted by a model trained on every <em>other</em> season’s votes, so it never sees the answer.
It does see that season’s final stats, so this is how well it reads a finished season, not what it said in March.
Each square is a season: the real winner’s rank by the model, or how many real team spots it named.
Lit squares are winners picked, or seasons where it beat the best simple rule.</p>
<p>The day-by-day charts count the injury report from Dec 9, 2026 on. There are no saved reports from before, so on earlier days a player sitting out a few games still counts as available.</p>
</section>
{"".join(cards)}
{_with_scorecard(OTHER_METHODS)}
<footer style="font-size: 12px; color: {DIM}; line-height: 1.6; border-top: 1px solid {LINE}; padding-top: 20px">
Votes since 2015-16 from Basketball-Reference (Coach of the Year since 2005-06). Games through {day(d['today'])}.</footer>
</div></div>
</body>
</html>
"""


def about_page(d):
    """Who's behind the site, in brand terms only: what it is, what's on it, where the numbers come from, what it isn't."""
    link = lambda href, t: f'<a href="{href}" style="color: {INK}; text-decoration: underline">{t}</a>'
    pages = [("./", "Awards race", "every major NBA award, each player's chance today, and a chart of how each race has moved"),
             ("standings.html", "Teams", "the projected standings (records, playoff and title odds), how every defense guards ball screens, and a page for each team"),
             ("players.html", "Players", "every rotation player, ranked by the wins he adds per game played"),
             ("stats.html", "Stats", "the league leaders in 60 stats, with every ranked player behind each one"),
             ("compare.html", "Compare", "any two players side by side: ratings, stats, shooting, skills, award chances and contracts"),
             ("lineups.html", "Lineups", "the best and worst pairs, trios, 4-man groups and 5-man lineups, and which beat expectations"),
             ("skills.html", "Skills", "who's best at one thing: rim protection, catch-and-shoot threes, isolation and eight more, ranked"),
             ("contracts.html", "Contracts", "every contract in the league, valued against what the player is expected to produce"),
             ("trade.html", "Trade machine", "build a trade, check it against the salary cap rules, and see who comes out ahead"),
             ("method.html", "How it works", "how the award models, player ratings, projected standings, contract values and trade machine are built, and how each held up on seasons it never saw")]
    items = "".join(f'<li>{link(h, t)}: {e(w)}.</li>' for h, t, w in pages)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
{share_meta("About · Nothing But Numbers", "An independent NBA stats site: the awards race, standings, contracts and trades, updated every night.", "about.html", eyebrow="About", card={"head": "The NBA season, in numbers"})}
<title>About · Nothing But Numbers</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&amp;family=JetBrains+Mono:wght@500&amp;display=swap" rel="stylesheet">
<style>{CSS}
.mcard ul{{margin:0;padding-left:20px;display:flex;flex-direction:column;gap:6px;color:#C9CDD4;font-size:15px}}</style>
</head>
<body>
<div class="page"><div class="wrap" style="max-width: 760px">
{nav("about")}
<header class="hero" style="display: flex; flex-direction: column; gap: 14px">
<div style="font-size: 12px; letter-spacing: 0.12em; text-transform: uppercase; color: {DIM}">About</div>
<h1>The NBA season, in numbers</h1>
<p style="margin: 0; font-size: 19px; line-height: 1.5; color: {MUTED}">Nothing But Numbers is an independent NBA stats site.
Every night after the games, it works out who is winning each award race, where every team is headed, and what every
contract is worth.</p>
</header>
<section class="mcard">
<h2>What's here</h2>
<ul>{items}</ul>
<p class="prose">Every player under contract has his own page too: find him with the search box at the top of any page.</p>
</section>
<section class="mcard">
<h2>How it stays current</h2>
<p class="prose">Everything updates at 11:30pm Pacific, once the night's games are final, with a backup run early the next
morning. Each page says which night's games it counts. The award chances come from models trained on every vote since
2015-16. They estimate what voters will do, which isn't always who has played best, so the awards page shows both.</p>
</section>
<section class="mcard">
<h2>Where the numbers come from</h2>
<p class="prose">Games and stats from NBA.com. Past award votes, the injury report and advanced stats from
Basketball-Reference. Contracts from public contract data, draft pick ownership from RealGM, and betting market prices
from Polymarket. The models, projections and contract values are this site's own.</p>
</section>
<section class="mcard">
<h2>What it isn't</h2>
<p class="prose">Nothing But Numbers is not affiliated with the NBA, its teams or its players. Team and player names are
used only to say who the numbers are about. Nothing here is betting advice: a 30% chance means it fails seven times in ten.</p>
</section>
<section class="mcard">
<h2>Get in touch</h2>
<p class="prose">The easiest way is the weekly email: sign up below, and reply to any issue. Found a number that looks wrong?
That's the most useful thing you can send.</p>
</section>
<footer style="font-size: 12px; color: {DIM}; line-height: 1.6; border-top: 1px solid {LINE}; padding-top: 20px">
Games through {day(d['today'])}.</footer>
</div></div>
</body>
</html>
"""


TEAM_NAMES = None


def team_name(abbr):
    global TEAM_NAMES
    if TEAM_NAMES is None:
        from nba_api.stats.static import teams as _t
        TEAM_NAMES = {t["abbreviation"]: t["nickname"] for t in _t.get_teams()}
    return TEAM_NAMES.get(abbr, abbr)


STANDINGS_ACCENT = "#4ADE80"


def standings_script(specs):
    """Save image for each conference's projected standings (top_image.js, all fifteen teams)."""
    t = json.dumps(specs, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    return (f"<script>{top_js()}\nconst CONF_IMG = {t};\n"
            "['East', 'West'].forEach((c) => { const b = document.getElementById('save' + c); if (b) b.onclick = function () { "
            "saveButton(this, 'standings', () => [topImage(CONF_IMG[c]), c.toLowerCase() + '-projected-standings.png']); }; });\n"
            "</script>")


def conf_toggle(s):
    """Phones only: East / West buttons so a West fan doesn't scroll past fifteen East teams. It opens on the followed
    team's conference the first time, then on the last one picked; with no script both conferences show, as on desktop."""
    import json
    conf = json.dumps(dict(zip(s["TEAM"], s["CONF"])))
    b = lambda c: f'<button type="button" data-c="{c}">{c}</button>'
    return (f'<div class="conftog" role="group" aria-label="Conference">{b("East")}{b("West")}</div>'
            f'<style>.conftog{{display:none}}@media (max-width:1015px){{.conftog{{display:flex;gap:6px;margin-bottom:-24px}}'
            f'.conftog button{{flex:1;cursor:pointer;font:inherit;font-size:14px;font-weight:600;color:{MUTED};background:transparent;'
            f'border:1px solid {LINE};border-radius:999px;padding:8px 0}}.conftog button.on{{color:{INK};border-color:#6EA8FF;background:rgba(110,168,255,0.12)}}'
            f'#confs.cf-East [data-conf="West"],#confs.cf-West [data-conf="East"]{{display:none}}}}</style>'
            f'<script>(() => {{ const C = {conf};'
            f' const set = c => {{ const g = document.getElementById("confs"); g.classList.remove("cf-East", "cf-West"); g.classList.add("cf-" + c);'
            f' document.querySelectorAll(".conftog button").forEach(x => x.classList.toggle("on", x.dataset.c === c));'
            f' try {{ localStorage.setItem("nbn_conf", c); }} catch (e) {{}} }};'
            f' let c = null; try {{ c = localStorage.getItem("nbn_conf") || C[localStorage.getItem("{FOLLOW_KEY}")]; }} catch (e) {{}}'
            f' document.querySelectorAll(".conftog button").forEach(x => x.addEventListener("click", () => set(x.dataset.c)));'
            f' document.addEventListener("DOMContentLoaded", () => set(c === "West" ? "West" : "East")); }})();</script>')


def odds_note(s):
    """Why the odds columns don't always follow the order, with today's clearest example in each (Muse, Dec 22: "OKC 7th,
    8% title"). Title: a team ranked below at least two teams with lower title odds, the biggest such chance. Playoffs: a
    team with better playoff odds than the one right above it, the biggest gap. "" when neither shows up."""
    title, play = None, None
    for conf in ("East", "West"):
        c = s[s["CONF"] == conf].sort_values(["PROJ_W", "PLAYOFFS"], ascending=False).reset_index(drop=True)
        for i, r in c.iterrows():
            lower = int((c.loc[:i - 1, "TITLE"] < r["TITLE"]).sum()) if i else 0
            if lower >= 2 and r["TITLE"] >= 0.02 and (title is None or r["TITLE"] > title[0]["TITLE"]):
                title = (r, i + 1, lower, conf)
            if i and r["PLAYOFFS"] - c.loc[i - 1, "PLAYOFFS"] >= 0.02 and (play is None or r["PLAYOFFS"] - c.loc[i - 1, "PLAYOFFS"] > play[2]):
                play = (r, c.loc[i - 1], r["PLAYOFFS"] - c.loc[i - 1, "PLAYOFFS"], i + 1, conf)
    if title is None and play is None:
        return ""
    out = (f'<p><span style="color: {INK}">Why the odds don’t always follow the order.</span> Teams are ranked by projected wins, '
           "which count the games already played. Title odds depend on how strong a team is from here on, ")
    if title is not None:
        r, rk, lower, conf = title
        out += (f"so the {team_name(r['TEAM'])}, {ordinal(rk)[0]} in the {conf} at {int(r['W'])}–{int(r['L'])}, are "
                f"{pct(r['TITLE'])[0]} to win it all, higher than {lower} of the {rk - 1} teams above them. ")
    else:
        out += "so a team that started slowly can still have good title odds. "
    if play is not None:
        r, up, gap, rk, conf = play
        out += (f"Playoff odds can cross too: the {team_name(r['TEAM'])} ({ordinal(rk)[0]}) are {pct(r['PLAYOFFS'])[0]} to make it and "
                f"the {team_name(up['TEAM'])} one spot above {pct(up['PLAYOFFS'])[0]}, because a stronger team is likelier to win its play-in games.")
    return out + "</p>"


def standings_page(d):
    """Each conference in projected order: record now, projected final record (wins rounded, losses to 82), the 80%
    range of wins, and the chance of the playoffs (top six or through the play-in) and the title."""
    s = d["standings"].copy()
    _ALL_TEAMS[:] = list(s["TEAM"])
    s["PW"] = np.floor(s["PROJ_W"] + 0.5).astype(int)                 # halves round up (60.5 -> 61; Python's round gives 60)
    s["PL"] = 82 - s["PW"]
    blocks, heads, specs = [], {}, {}
    cols = "20px minmax(0, 1fr) 50px 66px 70px 60px 40px"
    for conf in ("East", "West"):
        c = s[s["CONF"] == conf].sort_values(["PROJ_W", "PLAYOFFS"], ascending=False).reset_index(drop=True)
        heads[conf] = c.iloc[0]
        top = c.iloc[0]
        specs[conf] = dict(race=f"{conf} · projected standings", accent=STANDINGS_ACCENT, through=f"Games through {day(d['today'])}",
                           head=f"The {team_name(top['TEAM'])} are headed for the {conf}'s best record",
                           sub="Projected final record, from how each team has played and who it has. "
                               "Playoffs: the chance of a top-six seed or getting through the play-in.",
                           unit="Projected", cols=["Now", "Playoffs"], flat=False,
                           rows=[dict(name=team_name(r["TEAM"]), team="", v=f"{r['PW']}–{r['PL']}", val=round(float(r["PROJ_W"]), 2),
                                      more=[f"{r['W']}–{r['L']}", pct(r["PLAYOFFS"])[0]]) for _, r in c.iterrows()])
        rows = ""
        for i, r in c.iterrows():
            seed = i + 1
            line = "#3A3F48" if seed in (6, 10) else "#1A1C21"
            tag = ('<span class="sub" style="margin-left: 6px">play-in</span>' if seed == 7 else "")
            rows += (f'<div role="row" class="trow body" style="grid-template-columns: {cols}; border-bottom-color: {line}">'
                     f'<span role="cell" class="num" style="color: {DIM}; font-size: 12px">{seed}</span>'
                     f'<span role="cell" class="who"><a href="{team_file(r["TEAM"])}" class="tlink">{e(team_name(r["TEAM"]))}</a>{tag}</span>'
                     f'<span role="cell" class="num r" style="color: {MUTED}">{r["W"]}–{r["L"]}</span>'
                     f'<span role="cell" class="num r" style="font-weight: 600">{r["PW"]}–{r["PL"]}</span>'
                     f'<span role="cell" class="num r" style="color: {MUTED}">{r["LOW_80"]} to {r["HIGH_80"]}</span>'
                     f'<span role="cell" class="num r">{pct(r["PLAYOFFS"])[0]}</span>'
                     f'<span role="cell" class="num r" style="color: {MUTED}">{pct(r["TITLE"])[0]}</span></div>')
        head = (f'<div role="row" class="trow thead" style="grid-template-columns: {cols}"><span role="columnheader">#</span>'
                f'<span role="columnheader">Team</span>' + "".join(f'<span role="columnheader" class="r">{h}</span>'
                for h in ("Now", "Pro&shy;jected", '<span title="Wins: the 80% range for the final total">Win range</span>', "Play&shy;offs", "Title")) + "</div>")   # &shy;: breaks in two on phones
        blocks.append(f'<div class="card" data-conf="{conf}"><div style="display: flex; justify-content: space-between; align-items: flex-start; gap: 12px">'
                      f'{section_head(conf, "Projected order: a line after 6th (straight to the playoffs) and 10th (the play-in)")}'
                      f'{save_button("save" + conf)}</div>'
                      f'<div role="table" class="tbl tst" aria-label="{conf} projected standings">{head}{rows}</div></div>')
    ck = d.get("standings_check") or {}
    check_p = (f'<p><span style="color: {INK}">How good is it.</span> Frozen at this point of past seasons, it missed teams\' final '
               f'win totals by {ck["MODEL"]:.1f} on average, against {ck["PACE"]:.1f} for going by the current pace and '
               f'{ck["LAST_SEASON"]:.1f} for last season\'s record, over {ck["SEASONS"]} seasons; {ck["IN_80"]:.0%} of teams finished inside '
               f'their 80% range. The playoff rounds are simulated the same way but '
               f'haven\'t been tested against past playoffs.</p>') if {"MODEL", "PACE", "LAST_SEASON"} <= set(ck) else ""
    try:                                                # the weekly frozen copies, graded against the games since
        import scorecard
        from team_projection import load_games
        score_card = scorecard.card(load_games(SEASON), team_name, team_file, section_head, INK, MUTED, DIM, LINE, STANDINGS_ACCENT)
    except Exception as ex:
        print(f"⚠️ projections scorecard skipped ({type(ex).__name__}: {ex})")
        score_card = ""
    # the full table lives on the method page now (Dec 27, the user: "this should be a separate page"); here, one line
    sm = getattr(scorecard.card, "summary", None) if score_card else None
    score_line = (f'<p class="foot" style="margin: 0">Since {sm["saved"]} our projections have missed by {sm["model"]:.1f} wins a team, '
                  + (f'closer than going by the record ({sm["record"]:.1f}).' if sm["model"] < sm["record"] else f'no closer than going by the record ({sm["record"]:.1f}).')
                  + f' <a href="method.html#scorecard" style="color: {INK}; text-decoration: underline">How they’re tested →</a></p>') if sm else ""
    best = s.sort_values("PROJ_W", ascending=False).iloc[0]
    fav = s.sort_values("TITLE", ascending=False).iloc[0]
    h = f"The {team_name(best['TEAM'])} are headed for the best record"
    sub = (f"Projected {best['PW']}–{best['PL']}. "
           + (f"They're the title favorite too, at {pct(fav['TITLE'])[0]}." if fav["TEAM"] == best["TEAM"]
              else f"The title favorite is the {team_name(fav['TEAM'])}, at {pct(fav['TITLE'])[0]}."))
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
{share_meta(h, sub, "standings.html", eyebrow="Projected standings")}
<title>NBA Projected Standings {SEASON} · Nothing But Numbers</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&amp;family=JetBrains+Mono:wght@500&amp;display=swap" rel="stylesheet">
<style>{CSS}</style>
</head>
<body>
<div class="page"><div class="wrap">
{nav("teams")}
<header class="hero" style="display: flex; flex-direction: column; gap: 14px">
<div style="font-size: 12px; letter-spacing: 0.12em; text-transform: uppercase; color: {DIM}">Projected standings · {SEASON} · games through {day(d['today'])}</div>
<h1>{e(h)}</h1>
<p style="margin: 0; font-size: 19px; line-height: 1.5; max-width: 720px; color: {MUTED}">{e(sub)}</p>
<div style="display: flex; gap: 14px; align-items: center; flex-wrap: wrap">{share_button()}{team_jump()}</div>
{teams_subnav("standings")}
</header>
{conf_toggle(s)}
<section class="grid2" id="confs">{"".join(blocks)}</section>
<div id="proj-moves" style="scroll-margin-top: 80px">{changes_card(d, "standings")}</div>
<p class="foot" style="margin: 0"><a href="play-types.html#style" style="color: {INK}; text-decoration: underline">Who plays differently this year →</a> The biggest changes in style since last season.</p>
{score_line}
<section class="side" style="max-width: 760px">
<p><span style="color: {INK}">How it works.</span> Each team's rating is its scoring margin adjusted for opponents and home court,
pulled toward its roster (last season's player ratings at this season's minutes; a player who has been traded is rated on
both seasons). Every remaining game is then played out
10,000 times, with known injuries and each player's history of missing games moving a team's strength game by game.
Projected is the average finish, wins rounded and the losses to 82; Win range is the wins it lands between eight times out of ten.
Playoffs counts the top six and the play-in winners. Click a team for its own page: roster, contracts, picks and award candidates.</p>
{odds_note(s)}
{check_p}
</section>
<footer style="font-size: 12px; color: {DIM}; line-height: 1.6; border-top: 1px solid {LINE}; padding-top: 20px">
Games from NBA.com; injuries from Basketball-Reference's injury report. Games through {day(d['today'])}.</footer>
</div></div>
{standings_script(specs)}
</body>
</html>
"""


# ---------------------------------------------------------------- team pages

TEAM_AWARD_MIN = 0.05       # award chances under 5% aren't listed on a team page
TEAM_RACES = ["MVP", "Defensive Player of the Year", "Rookie of the Year", "Most Improved (win)", "Sixth Man of the Year",
              "Clutch Player of the Year", "All-NBA", "All-Defensive", "All-Star", "All-Rookie"]


def team_file(t):
    """grizzlies.html, trail-blazers.html, 76ers.html: easy to say in a video and put in a caption."""
    return team_name(t).lower().replace(" ", "-") + ".html"


# Two colors per team for its page (the stripe, the swatch and the glow behind the title): the main team color, or its
# brightest official one where the main color is too dark to see on this background (navy, black, deep purple). Colors only, no logos (NBA trademarks).
# From memory of the teams' palettes: a fan who knows better should correct them.
TEAM_COLORS = {          # (main, accent); where a main color is too dark to see here it's the accent's partner
    "ATL": ("#E03A3E", "#C1D32F"), "BOS": ("#007A33", "#FFFFFF"), "BKN": ("#E5E5E5", "#707271"), "CHA": ("#00788C", "#A1A1A4"),
    "CHI": ("#CE1141", "#E5E5E5"), "CLE": ("#FDBB30", "#860038"), "DAL": ("#0064B1", "#B8C4CA"), "DEN": ("#FEC524", "#1D428A"),
    "DET": ("#C8102E", "#1D42BA"), "GSW": ("#FFC72C", "#1D428A"), "HOU": ("#CE1141", "#C4CED4"), "IND": ("#FDBB30", "#1D4F91"),
    "LAC": ("#C8102E", "#1D428A"), "LAL": ("#FDB927", "#552583"), "MEM": ("#5D76A9", "#F5B112"), "MIA": ("#98002E", "#F9A01B"),
    "MIL": ("#EEE1C6", "#00471B"), "MIN": ("#78BE20", "#236192"), "NOP": ("#0C2340", "#B4975A"), "NYK": ("#F58426", "#006BB6"),
    "OKC": ("#007AC1", "#EF3B24"), "ORL": ("#0077C0", "#C4CED4"), "PHI": ("#006BB6", "#ED174C"), "PHX": ("#E56020", "#5B3A9E"),
    "POR": ("#E03A3E", "#E5E5E5"), "SAC": ("#7A4CB0", "#63727A"), "SAS": ("#C4CED4", "#707271"), "TOR": ("#CE1141", "#A1A1A4"),
    "UTA": ("#753BBD", "#E5E5E5"), "WAS": ("#E31837", "#1D4F91"),
}
IMAGE_COLORS = {**TEAM_COLORS, "GSW": TEAM_COLORS["GSW"][::-1]}     # the trade picture: the Warriors in blue


def team_tag(abbr, style=None):
    """A team abbreviation beside a player's name, linked to the team's page when it's one of the 30."""
    st = style or f"color: {DIM}; font-size: 12px"
    if abbr in _ALL_TEAMS:
        return f'<a href="{team_file(abbr)}" class="ttag" style="{st}">{e(abbr)}</a>'
    return f'<span style="{st}">{e(abbr)}</span>'


FOLLOW_KEY = "nbn_team"     # the browser's local storage key for the followed team (no account: this device only)


def follow_data(d):
    """What the homepage's "Your team" card needs for every team, small enough to embed."""
    st = d["standings"].set_index("TEAM")
    moves = (d.get("changes") or {}).get("teams") or {}
    hist = d["hist"]
    now = hist[(hist["DATE"] == hist["DATE"].max()) & hist["AWARD"].isin(TEAM_RACES) & (hist["CHANCE"] >= TEAM_AWARD_MIN)]
    now = now.assign(K=now["Player"].map(_fold))
    best = now.assign(A=now["Player"].map(lambda x: sum(ord(c) > 127 for c in x))).sort_values("A", ascending=False)
    now = now.assign(Player=now["K"].map(best.drop_duplicates("K").set_index("K")["Player"]))
    out = {}
    for t in st.index:
        r = st.loc[t]
        mine = now[now["TEAM"] == t]
        players = []
        for n in mine.groupby("Player")["CHANCE"].max().sort_values(ascending=False).index[:3]:
            g = mine[mine["Player"] == n].sort_values("CHANCE", ascending=False).head(2)
            players.append([show(n), [[CHANGE_RACES[a], round(float(c), 3)] for a, c in zip(g["AWARD"], g["CHANCE"])],
                            PLAYER_FILES.get(A.norm_name(n), "")])
        mv = moves.get(t)
        c1, c2 = TEAM_COLORS.get(t, (LINE, LINE))
        out[t] = dict(name=team_name(t), page=team_file(t), w=int(r["W"]), l=int(r["L"]), pw=int(np.floor(r["PROJ_W"] + 0.5)),
                      po=round(float(r["PLAYOFFS"]), 3), title=round(float(r["TITLE"]), 3),
                      mv=None if not mv else [round(mv["before"], 1), round(mv["after"], 1), mv["why"]],
                      c=[_lift(c1), _lift(c2)], players=players)
    return out


def your_team(d):
    """The homepage's "Your team" card, filled in the browser from the followed team; when none is followed, a
    one-line picker that follows a team right there."""
    if d.get("standings") is None:
        return ""
    data = json.dumps(follow_data(d), separators=(",", ":"), ensure_ascii=False)
    opts = "".join(f'<option value="{x}">{e(team_name(x))}</option>' for x in sorted(d["standings"]["TEAM"], key=team_name))
    return f"""<section id="yourteam" style="display: none; flex-direction: column; gap: 8px"></section>
<div id="pickteam" class="sub" style="display: none; align-items: center; gap: 10px; flex-wrap: wrap">
<span id="picklabel">Follow your team to see it at the top of this page</span>
<select id="followpick" aria-label="Follow a team" style="background:#15171C;color:#EEF0F3;border:1px solid #23262D;border-radius:6px;padding:6px 10px;font:inherit;font-size:13px"><option value="">Pick a team</option>{opts}</select></div>
<script>
(function () {{
  const T = {data}, KEY = "{FOLLOW_KEY}";
  const pc = v => v < 0.01 ? "<1%" : v >= 0.995 ? ">99%" : Math.round(v * 100) + "%";          // as pct() rounds everywhere else
  const esc = s => String(s).replace(/[&<>"]/g, c => ({{"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}})[c]);
  function ev(p) {{ if (window.goatcounter && goatcounter.count) goatcounter.count({{path: p, title: p, event: true}}); }}
  const pick0 = document.getElementById("pickteam"), home = pick0.parentNode, homeNext = pick0.nextSibling;
  const phone = () => !!(window.matchMedia && matchMedia("(max-width:600px)").matches);
  // phones: the picker sits right under the headline, not three screens down (user, Dec 26: "way too hidden")
  function place(top) {{ const h1 = document.querySelector(".hero h1"), lede = h1 && h1.nextElementSibling;
    if (!top && phone() && !lede && document.readyState === "loading") {{ document.addEventListener("DOMContentLoaded", () => {{ if (pick0.style.display !== "none") place(false); }}, {{ once: true }}); return; }}
    if (!top && phone() && lede) lede.after(pick0); else if (pick0.parentNode !== home) home.insertBefore(pick0, homeNext); }}
  function draw() {{
    {{ const uf = document.getElementById("unfollow"); if (uf) uf.remove(); }}
    let t = null; try {{ t = localStorage.getItem(KEY); }} catch (e) {{}}
    const box = document.getElementById("yourteam"), pick = document.getElementById("pickteam");
    if (!t || !T[t]) {{ box.style.display = "none"; pick.style.display = "flex"; pick.style.order = ""; document.getElementById("picklabel").textContent = phone() ? "Follow your team:" : "Follow your team to see it at the top of this page"; place(false);
      document.getElementById("followpick").value = ""; return; }}
    const x = T[t]; pick.style.display = "none"; box.style.display = "flex";
    // two lines (user, Dec 27: "less info also makes the user have to go to the team page"): record, playoff odds and the
    // day's change; one player's most notable award chance (a near-lock is less news than 87%); title odds only for a contender
    const dot = '<span style="color:#5B616B"> · </span>';
    const mv = x.mv && Math.abs(x.mv[1] - x.mv[0]) >= 0.05 ? (() => {{ const dw = x.mv[1] - x.mv[0], up = dw > 0;   // 0.0 says nothing
      return dot + `<span style="color:${{up ? "#34D399" : "#F6AD55"}};white-space:nowrap">${{up ? "▲" : "▼"}} ${{Math.abs(dw).toFixed(1)}} wins</span> since yesterday`; }})() : "";
    let star = null;
    x.players.forEach(p => p[1].forEach(r => {{ const s = r[1] < 0.95 ? r[1] : 0.5; if (!star || s > star.s) star = {{s: s, p: p, r: r}}; }}));
    const edit = '<button id="changeteam" style="all:unset;cursor:pointer;color:#969CA7;text-decoration:underline">Edit</button>';
    const who = star ? (star.p[2] ? `<a href="${{star.p[2]}}" class="plink" style="color:#EEF0F3">${{esc(star.p[0])}}</a>` : `<span style="color:#EEF0F3">${{esc(star.p[0])}}</span>`)
      + `: ${{esc(star.r[0])}} ${{pc(star.r[1])}}` + dot : "";
    box.innerHTML = `<div style="display:flex;gap:12px;align-items:stretch">
<div aria-hidden="true" style="flex:0 0 4px;border-radius:2px;background:linear-gradient(180deg, ${{x.c[0]}} 0 55%, ${{x.c[1]}} 55% 100%)"></div>
<div style="flex:1;min-width:0;display:flex;flex-direction:column;gap:3px">
<div style="font-size:15px;color:#A3A8B2;line-height:1.45"><a href="${{x.page}}" class="tlink" style="font-size:17px;font-weight:700;color:#EEF0F3">${{esc(x.name)}}</a> <span class="num" style="color:#EEF0F3">${{x.w}}–${{x.l}}</span>${{dot}}<span class="num" style="color:#EEF0F3">${{pc(x.po)}}</span> playoffs${{x.title >= 0.05 ? dot + `<span class="num" style="color:#EEF0F3">${{pc(x.title)}}</span> title` : ""}}${{mv}}</div>
<div style="font-size:13px;color:#A3A8B2;line-height:1.45">${{who}}${{edit}}</div>
</div></div>`;
    document.getElementById("changeteam").onclick = () => {{ place(true); pick.style.display = "flex"; pick.style.order = -1; document.getElementById("picklabel").textContent = "Switch to"; document.getElementById("followpick").value = t;
      if (!document.getElementById("unfollow")) {{ const u = document.createElement("button"); u.id = "unfollow"; u.textContent = "Unfollow";
        u.style.cssText = "all:unset;cursor:pointer;font-size:12px;color:#969CA7;text-decoration:underline"; pick.appendChild(u);
        u.onclick = () => {{ try {{ localStorage.removeItem(KEY); }} catch (e) {{}} ev("unfollow/" + t); draw(); }}; }}
      document.getElementById("followpick").focus(); }};
  }}
  document.getElementById("followpick").onchange = function () {{
    if (!this.value) return; try {{ localStorage.setItem(KEY, this.value); }} catch (e) {{}} ev("follow/" + this.value); draw(); }};
  draw();
}})();
</script>"""


def follow_button(t):
    """The ★ Follow button on a team page: saves the team in this browser; the homepage then leads with it."""
    nm = e(team_name(t))
    return f"""<button id="follow" class="pill" style="cursor:pointer;font-size:13px">★ Follow the {nm}</button>
<script>
(function () {{
  const b = document.getElementById("follow"), KEY = "{FOLLOW_KEY}", T = "{t}";
  function ev(p) {{ if (window.goatcounter && goatcounter.count) goatcounter.count({{path: p, title: p, event: true}}); }}
  const on = () => {{ try {{ return localStorage.getItem(KEY) === T; }} catch (e) {{ return false; }} }};
  const draw = () => {{ b.textContent = on() ? "★ Following the {nm} · on your homepage" : "☆ Follow the {nm}";
    b.style.borderColor = on() ? "#FEC524" : ""; }};
  b.onclick = () => {{ try {{ if (on()) localStorage.removeItem(KEY); else localStorage.setItem(KEY, T); }} catch (e) {{}}
    ev((on() ? "follow/" : "unfollow/") + T); draw(); }};
  draw();
}})();
</script>"""


def team_jump(current=None, label="Team page"):
    """A select that opens a team's page: on the standings and on every team page."""
    st = sorted(TEAM_NAMES_ALL(), key=team_name)
    opts = "".join(f'<option value="{team_file(x)}"{" selected" if x == current else ""}>{e(team_name(x))}</option>' for x in st)
    return (f'<label class="sub" style="display: inline-flex; gap: 8px; align-items: center">{label} '
            f'<select onchange="if(this.value)location.href=this.value" style="background:#15171C;color:#EEF0F3;border:1px solid #23262D;'
            f'border-radius:6px;padding:6px 10px;font:inherit;font-size:13px">'
            + ("" if current else '<option value="">Pick a team</option>') + f'{opts}</select></label>')


_ALL_TEAMS = []
EAST_TEAMS = {"ATL", "BOS", "BKN", "CHA", "CHI", "CLE", "DET", "IND", "MIA", "MIL", "NYK", "ORL", "PHI", "TOR", "WAS"}


def TEAM_NAMES_ALL():
    return _ALL_TEAMS


# Ball screens on team pages: NBA.com's coverage tags (pipeline/ball_screens.py), fetched once a day
BS_COLORS = {"Drop": "#6EA8FF", "Switch": "#F6AD55", "Blitz": "#F472B6", "Level": "#2DD4BF", "Other": "#5B616B"}
ZONE_MIN = 100        # zone possessions before points allowed in zone are shown
ACT_COLORS = {"SC_ROLL": "#A78BFA", "SC_POP": "#FBBF24", "SC_SLIP": "#34D399", "SC_GHOST": "#E879F9", "SC_OTHER": "#5B616B"}
BS_NAMES = {"Drop": "Drop", "Switch": "Switch", "Blitz": "Blitz", "Level": "Up to touch, show or contain", "Other": "Other"}
_BS = []


def _ball_screens():
    """(team coverage table, bigs table, offense pairs or None) for this season, or None if the data can't be had."""
    if not _BS:
        try:
            import ball_screens as BS
            p = BS.load_pairs(SEASON)
            o = BS.load_pairs(SEASON, side="offense")
            _BS.append(None if p is None or p.empty else (BS.team_coverage(p), BS.big_coverage_tags(p),
                                                          None if o is None or o.empty else o))
        except Exception as ex:
            print(f"⚠️ ball screens left out ({type(ex).__name__}: {ex})")
            _BS.append(None)
    return _BS[0]


def bs_bar(shares, order=None, colors=None, names=None):
    """A stacked bar of shares (percent): ball-screen coverage by default, or any order/colors/names."""
    import ball_screens as BS
    order, colors, names = order or BS.GROUP_ORDER, colors or BS_COLORS, names or BS_NAMES
    segs = ""
    for g in order:
        v = float(shares[g])
        if v < 0.5:
            continue
        lab = f"{v:.0f}%" if v >= 9 else ""
        segs += (f'<span title="{e(names[g])}: {v:.0f}%" style="flex: {v:.2f} 1 0; min-width: 2px; height: 22px; background: {colors[g]}; '
                 f'border-radius: 4px; display: flex; align-items: center; justify-content: center; font-size: 11px; font-weight: 600; '
                 f'color: #0C0D10; overflow: hidden">{lab}</span>')
    return f'<div class="bsbar" style="display: flex; gap: 2px; min-width: 0">{segs}</div>'


def league_ball_screens_card():
    """The standings page's card: every team's ball-screen coverage mix, sortable, so they can be compared at once."""
    got = _ball_screens()
    if not got:
        return ""
    tm = got[0]
    import ball_screens as BS
    order = ["Switch", "Drop", "Blitz", "Level", "Other"]
    lg = tm[BS.GROUP_ORDER].mean()
    grid = "grid-template-columns: minmax(96px, 170px) minmax(0, 1fr) 46px"
    def row(name, shares, ppp, attrs="", strong=False):
        return (f'<div class="trow body tbs" {attrs} style="{grid}; align-items: center"><span class="who" style="{"font-weight: 600" if strong else ""}">{name}</span>'
                f'{bs_bar(shares, order)}<span class="num r" style="color: {MUTED}">{ppp:.2f}</span></div>')
    rows = ""
    for t, r in tm.sort_values("Switch", ascending=False).iterrows():
        attrs = " ".join(f'data-{k.lower()}="{float(r[k]):.3f}"' for k in ("Switch", "Drop", "Blitz")) + f' data-ppp="{-float(r["PPP"]):.4f}"'
        rows += row(f'<a href="{team_file(t)}#s-ball-screens">{e(team_name(t))}</a>', r, float(r["PPP"]), attrs)
    lgrow = row("League average", lg, float(tm["PPP"].mean()), 'data-avg="1"', True)
    legend = "".join(f'<span><span class="key" style="background: {BS_COLORS[g]}"></span>{e(BS_NAMES[g])}</span>' for g in order)
    btn = lambda k, lab, on="": (f'<button type="button" class="bss{on}" data-k="{k}" style="cursor: pointer; font: inherit; font-size: 13px; '
                                 f'color: {INK}; background: transparent; border: 1px solid {LINE}; border-radius: 999px; padding: 4px 11px">{lab}</button>')
    sorts = (f'<div style="display: flex; gap: 6px; flex-wrap: wrap; align-items: center; font-size: 13px; color: {DIM}">Sort by '
             + btn("switch", "Switch", " on") + btn("drop", "Drop") + btn("blitz", "Blitz") + btn("ppp", "Fewest points allowed") + "</div>")
    head = (f'<div class="trow thead tbs" style="{grid}"><span>Team</span><span class="bsh">Coverage, share of ball screens</span>'
            f'<span class="r" title="Points per possession allowed on these ball screens">PPP</span></div>')
    script = """<script>
(() => {
  const box = document.getElementById("lbs-rows"), avg = box.querySelector("[data-avg]");
  document.querySelectorAll(".bss").forEach(b => b.addEventListener("click", () => {
    document.querySelectorAll(".bss").forEach(x => x.classList.toggle("on", x === b));
    const k = b.dataset.k, rows = [...box.querySelectorAll(".trow[data-switch]")];
    rows.sort((a, c) => parseFloat(c.dataset[k]) - parseFloat(a.dataset[k]));
    avg.remove(); rows.forEach(r => box.appendChild(r));
    // the league average sits where it falls in this order
    const v = parseFloat(avg.dataset[k] || "NaN"), at = rows.find(r => parseFloat(r.dataset[k]) < v);
    box.insertBefore(avg, at || null);
  }));
})();
</script>"""
    # the average's own sort keys, so it lands in place under any order
    keys = {"switch": lg["Switch"], "drop": lg["Drop"], "blitz": lg["Blitz"], "ppp": -float(tm["PPP"].mean())}
    lgrow = lgrow.replace('data-avg="1"', 'data-avg="1" ' + " ".join(f'data-{k}="{v:.4f}"' for k, v in keys.items()))
    # place it in the default (switch) order
    lines = rows.split('<div class="trow body tbs" ')[1:]
    out, placed = "", False
    for ln in lines:
        v = float(ln.split('data-switch="')[1].split('"')[0])
        if not placed and v < lg["Switch"]:
            out += lgrow; placed = True
        out += '<div class="trow body tbs" ' + ln
    rows = out + ("" if placed else lgrow)
    return (f'<section class="card" id="ball-screens" style="scroll-margin-top: 80px">'
            f'{section_head("Every team", "What the screener’s defender does on each ball screen, from NBA.com’s tracking tags this season. Click a team for its bigs and how it runs them")}'
            f'<div class="legend" style="display: flex; flex-wrap: wrap; gap: 6px 14px; font-size: 12px; color: {MUTED}">{legend}</div>'
            f'{sorts}<div class="tbl" id="lbs-rows">{head}{rows}</div>'
            f'<p class="foot">In NBA.com’s words: switch, the screener’s defender took the ball handler; drop, sat back toward the basket; '
            f'blitz, left the screener to trap the ball handler above the screen; up to touch, show and contain stay level with it. '
            f'PPP: points allowed per possession with at least one ball screen.</p>'
            f'<style>.bss.on{{border-color:#6EA8FF !important;background:rgba(110,168,255,0.12) !important}}'
            f'@media (max-width:600px){{.tbs{{grid-template-columns:minmax(0,1fr) 46px !important;row-gap:6px !important}}'
            f'.tbs .bsbar{{grid-column:1/-1;grid-row:2}}.tbs .bsh{{display:none}}}}</style>{script}</section>')


def teams_subnav(here):
    """The link row on the Teams pages (hub, standings, ball screens), as the Skills pages have."""
    items = [("standings.html", "Projected standings", "standings"),
             ("ball-screens.html", "Ball-screen coverage", "ball-screens"),
             ("play-types.html", "Play types", "play-types"), ("shots.html", "Shot profile", "shots")]
    a = lambda h, t, on: (f'<a href="{h}"' + (' aria-current="page" class="on"' if on else "") + f'>{t}</a>')
    return (f'<div class="teamnav" role="navigation" aria-label="Teams" style="display: flex; flex-wrap: wrap; gap: 6px">'
            + "".join(a(h, t, k == here) for h, t, k in items) + "</div>"
            f'<style>.teamnav a{{font-size:13px;border:1px solid {LINE};border-radius:999px;padding:4px 11px;color:{MUTED}}}'
            f'.teamnav a.on{{color:{INK};border-color:#6EA8FF;background:rgba(110,168,255,0.12)}}</style>')


PLAYER_NAV = [("players.html", "All players", "players"), ("compare.html", "Compare", "compare"),
              ("skills.html", "Skills", "skills"), ("contracts.html", "Contracts", "contracts")]


def players_subnav(here):
    """The same row on the Players pages: a phone can't hover the menu open, so this is its way between them."""
    return ('<div class="teamnav" role="navigation" aria-label="Players">'
            + "".join(f'<a href="{h}"' + (' aria-current="page" class="on"' if k == here else "") + f">{t}</a>" for h, t, k in PLAYER_NAV) + "</div>"
            f'<style>.teamnav{{display:flex;flex-wrap:wrap;gap:6px}}.teamnav a{{font-size:13px;border:1px solid #3A3F4A;border-radius:999px;padding:4px 11px;color:{MUTED}}}'
            f'.teamnav a.on{{color:{INK};border-color:#6EA8FF;background:rgba(110,168,255,0.12)}}</style>')


def _page_shell(d, here, title_tag, share_h, share_sub, path, eyebrow, h, sub, body, foot):
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
{share_meta(share_h, share_sub, path, eyebrow=eyebrow)}
<title>{title_tag} · Nothing But Numbers</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&amp;family=JetBrains+Mono:wght@500&amp;display=swap" rel="stylesheet">
<style>{CSS}</style>
</head>
<body>
<div class="page"><div class="wrap">
{nav("games" if here == "latest-games" else "players" if here in ("players2", "players3") else "teams")}
<header class="hero" style="display: flex; flex-direction: column; gap: 14px">
<div style="font-size: 12px; letter-spacing: 0.12em; text-transform: uppercase; color: {DIM}">{eyebrow} · {SEASON} · games through {day(d['today'])}</div>
<h1>{e(h)}</h1>
<p style="margin: 0; font-size: 19px; line-height: 1.5; max-width: 720px; color: {MUTED}">{e(sub)}</p>
<div style="display: flex; gap: 14px; align-items: center; flex-wrap: wrap">{share_button()}{team_jump()}</div>
{span_toggle(here[-1] + "yr") if here in ("players2", "players3") else "" if here == "latest-games" else teams_subnav(here)}
</header>
{body}
<footer style="font-size: 12px; color: {DIM}; line-height: 1.6; border-top: 1px solid {LINE}; padding-top: 20px">
{foot} Games through {day(d['today'])}.</footer>
</div></div>
</body>
</html>
"""


def _bs_lead():
    got = _ball_screens()
    if not got:
        return None
    sw = got[0].sort_values("Switch", ascending=False)
    a, b = sw.index[0], sw.index[1]
    lg = got[0]["Switch"].mean()
    return (f"{team_name(a)} and {team_name(b)} switch the most ball screens",
            f"The {team_name(a)} switch on {sw['Switch'].iloc[0]:.0f}% of ball screens and the {team_name(b)} on "
            f"{sw['Switch'].iloc[1]:.0f}%; the league average is {lg:.0f}%. Sort by any coverage, or click a team for its bigs.")


def ball_screens_page(d):
    """Every team's ball-screen coverage side by side, on a page of its own under Teams."""
    lead = _bs_lead()
    if not lead:
        return None
    h, sub = lead
    return _page_shell(d, "ball-screens", f"How every NBA team guards ball screens {SEASON}", h, sub, "ball-screens.html",
                       "Ball-screen coverage", h, sub, league_ball_screens_card(),
                       "Ball-screen tags from NBA.com's tracking data.")


TEAMS_REDIRECT = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="robots" content="noindex">
<link rel="canonical" href="https://nothingbutnumbers.net/standings.html">
<meta http-equiv="refresh" content="0; url=standings.html"><title>Teams · Nothing But Numbers</title></head>
<body><p><a href="standings.html">Teams: the projected standings</a></p></body></html>
"""


def teams_page(d):
    """The Teams hub: the team-level pages, then every team's own page by conference with its projected record."""
    s = d["standings"].copy()
    s["PW"] = np.floor(s["PROJ_W"] + 0.5).astype(int)
    best = s.sort_values("PROJ_W", ascending=False).iloc[0]
    card = lambda href, title, line: (f'<a href="{href}" class="tcard" style="display: flex; flex-direction: column; gap: 6px; padding: 18px 20px; '
                                      f'border: 1px solid {LINE}; border-radius: 12px; background: #111318">'
                                      f'<span style="font-size: 17px; font-weight: 600; color: {INK}">{title} →</span>'
                                      f'<span style="font-size: 14px; line-height: 1.5; color: {MUTED}">{e(line)}</span></a>')
    cards = card("standings.html", "Projected standings",
                 f"Projected records, playoff and title odds for all 30 teams. The {team_name(best['TEAM'])} are headed for the best record, "
                 f"{best['PW']}–{82 - best['PW']}.")
    lead = _bs_lead()
    if lead:
        cards += card("ball-screens.html", "Ball-screen coverage", lead[0] + ": how every defense guards the pick-and-roll, sortable.")
    ptd = _team_play_types()
    if ptd is not None and not ptd.empty:
        cards += card("play-types.html", "Play types", _pt_lead(ptd)[0] + ". Every team on ten types of play, at both ends.")
    zz, cc = _team_table("zones"), _team_table("contest")
    if zz is not None and cc is not None:
        cards += card("shots.html", "Shot profile", _shots_lead(zz[zz["ZONE"].isin(ZONES)], cc[cc["CONTEST"].isin(CONTESTS)])[0]
                      + ". Where every team shoots from, and how open, at both ends.")
    cols = ""
    for conf in ("East", "West"):
        c = s[s["CONF"] == conf].sort_values("PROJ_W", ascending=False)
        rows = "".join(f'<a href="{team_file(r.TEAM)}" style="display: flex; justify-content: space-between; padding: 9px 0; border-top: 1px solid {LINE}">'
                       f'<span style="color: {INK}">{e(team_name(r.TEAM))}</span><span class="num" style="color: {MUTED}">{r.PW}–{82 - r.PW}</span></a>'
                       for r in c.itertuples())
        cols += (f'<div style="flex: 1 1 300px; min-width: 0"><div style="display: flex; justify-content: space-between; font-size: 11px; letter-spacing: 0.1em; '
                 f'text-transform: uppercase; color: {DIM}; padding-bottom: 8px"><span>{conf}</span><span>Projected</span></div>{rows}</div>')
    body = (f'<section style="display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 16px; border-top: 0; padding-top: 0">{cards}</section>'
            f'<section>{section_head("Team pages", "Roster, lineups, ball screens, draft picks, award candidates and how each team’s style changed")}'
            f'<div style="display: flex; flex-wrap: wrap; gap: 24px 48px; margin-top: 16px">{cols}</div></section>'
            f'<style>.tcard:hover{{border-color:#3A3F48 !important}}</style>')
    h = "Teams"
    sub = "Every team-level ranking on the site, and a page for each of the 30 teams."
    return _page_shell(d, "hub", f"NBA Teams {SEASON}", "NBA teams, by the numbers", sub, "teams.html", "Teams", h, sub, body,
                       "Games from NBA.com.")


PT_ORDER = ["Spot up", "Transition", "P&R handler", "Cut", "Isolation", "P&R roll man", "Putback", "Handoff", "Off screen", "Post up"]
PT_LABEL = {"Spot up": "Spot-up", "Transition": "Transition", "P&R handler": "P&R ball handler", "Cut": "Cut", "Isolation": "Isolation",
            "P&R roll man": "P&R roll man", "Putback": "Putback", "Handoff": "Handoff", "Off screen": "Off screen", "Post up": "Post-up"}


def _team_play_types():
    """NBA.com's play-type numbers per team, offense and defense (pipeline/team_stats.py, refreshed nightly)."""
    f = ROOT / "data" / f"team_play_types_{SEASON.replace('-', '_')}_regular_season.parquet"
    if not f.exists():
        return None
    pt = pd.read_parquet(f)
    return pt[pt["PLAY_TYPE"].isin(PT_ORDER)]


def _pt_lead(pt):
    o = pt[pt["SIDE"] == "offense"]
    dd = pt[pt["SIDE"] == "defense"]
    tr = o[o["PLAY_TYPE"] == "Transition"].sort_values("PPP", ascending=False).iloc[0]
    iso = o[o["PLAY_TYPE"] == "Isolation"].sort_values("PPP", ascending=False).iloc[0]
    dtr = dd[dd["PLAY_TYPE"] == "Spot up"].sort_values("PPP").iloc[0]
    h = f"The {team_name(tr['TEAM'])} score the most per transition play"
    sub = (f"{tr['PPP']:.2f} points a play, ahead of every team. The {team_name(iso['TEAM'])} are best in isolation ({iso['PPP']:.2f}); "
           f"the {team_name(dtr['TEAM'])} give up the least on spot-ups ({dtr['PPP']:.2f}). Every team, every type of play, both ends.")
    return h, sub


_NIGHT = None
WP_CACHE = ROOT / "data" / "wp_stories.pkl"       # each game's story, kept between builds (rebuilt if the model changes)


def _night():
    """Win-probability stories for every game this season with play-by-play.
    Returns ({date: [stories, comebacks and upsets first]} oldest night first, {team: its latest game's story}), or None."""
    global _NIGHT
    if _NIGHT is not None:
        return _NIGHT or None
    _NIGHT = False
    try:
        import pickle
        import win_prob as W
        from team_projection import load_games
        g = W._pre(SEASON)[1].reset_index()                 # standings games plus the NBA Cup final
        folder = W.PBP / SEASON
        g = g[g["GAME_ID"].map(lambda x: (folder / f"{x}.parquet").exists())].sort_values("DATE")
        if g.empty:
            return None
        stamp = (W.MODEL.stat().st_mtime, W.STORY_VERSION) if W.MODEL.exists() else None
        cache = pickle.load(open(WP_CACHE, "rb")) if WP_CACHE.exists() else {}
        got = cache.get("stories", {}) if cache.get("model") == stamp and stamp else {}
        need = [x for x in g["GAME_ID"] if x not in got]
        if need:
            got.update({s_["game"]: s_ for s_ in W.stories(need, SEASON)})
            stamp = (W.MODEL.stat().st_mtime, W.STORY_VERSION)
            pickle.dump({"model": stamp, "stories": got}, open(WP_CACHE, "wb"))
        nights = {}
        for dt, x in g.groupby("DATE", sort=True):
            ss = [got[k] for k in x["GAME_ID"] if k in got]
            if ss:
                nights[dt] = sorted(ss, key=lambda s_: s_["low_winner"])
        latest = {}
        for r in g.itertuples():
            if r.GAME_ID in got:
                latest[r.HOME] = latest[r.AWAY] = got[r.GAME_ID]
        _NIGHT = (nights, latest)
    except Exception as ex:
        print(f"latest games not built ({type(ex).__name__}: {ex})")
    return _NIGHT or None


def _low_left(s):
    """Seconds left when the winner's chance was lowest."""
    hw = s["winner"] == s["home"]
    return min(s["curve"], key=lambda c: c[1] if hw else 1 - c[1])[0]


def _comeback(s):
    # a real comeback: under 25% in the second half. An early low mostly echoes the pre-game odds (user, Dec 26: the 76ers'
    # 9% came in the 2nd quarter, as 27% underdogs), so it isn't the story
    return s["low_winner"] < 0.25 and _low_left(s) <= 1440


def _night_streak(dt, night):
    """The night's longest streak, kept going or ended (3+ games): (line, story) or None."""
    try:
        import win_prob as W
        g = W._pre(SEASON)[1].reset_index()
        g = g[(g["DATE"] <= dt) & g["GAME_ID"].astype(str).str.startswith("002")].sort_values("DATE")   # regular season only: the NBA Cup final doesn't count
    except Exception:
        return None
    res = {}
    for r in g.itertuples():
        hw = r.HOME_PTS > r.AWAY_PTS
        res.setdefault(r.HOME, []).append("W" if hw else "L"); res.setdefault(r.AWAY, []).append("L" if hw else "W")
    best = None
    for st in night:
        w, l = st["winner"], st["loser"]
        def run(t):
            x = res.get(t, [])[::-1]; n = 0
            while n < len(x) and x[n] == x[0]: n += 1
            m = 0
            while n + m < len(x) and x[n + m] == x[n]: m += 1
            return n, m
        wn, wprev = run(w); ln, lprev = run(l)
        cands = [(wn, f"The {team_name(w)} won their {ordinal(wn)[0]} straight, beating the {team_name(l)}"),
                 (ln, f"The {team_name(l)} lost their {ordinal(ln)[0]} straight, to the {team_name(w)}"),
                 (lprev if ln == 1 else 0, f"The {team_name(w)} ended the {team_name(l)}\u2019s {lprev}-game winning streak"),
                 (wprev if wn == 1 else 0, f"The {team_name(w)} ended a {wprev}-game losing streak against the {team_name(l)}")]
        for n, line in cands:
            if n >= 3 and (best is None or n > best[0]):
                best = (n, line, st)
    return (best[1], best[2]) if best else None


def _night_headline(dt, night):
    """(line, link) for a night: its biggest real comeback, else its longest streak, else None."""
    top = min(night, key=lambda s_: s_["low_winner"])
    cb = [s_ for s_ in night if _comeback(s_)]
    if cb:
        top = min(cb, key=lambda s_: s_["low_winner"])
        return f'The {team_name(top["winner"])} beat the {team_name(top["loser"])} after falling to {_a_pct(top["low_winner"])} chance', game_file(top)
    try:                                   # a headline never sinks the page
        st = _night_streak(dt, night)
    except Exception as ex:
        print(f"night streak skipped ({type(ex).__name__}: {ex})"); st = None
    return (st[0], game_file(st[1])) if st else None


def _night_teaser():
    """One line for the homepage: the latest night's biggest comeback or streak (or every game), linking to it."""
    n = _night()
    if not n or not n[0]:
        return ""
    dt = list(n[0])[-1]
    hl = _night_headline(dt, n[0][dt])
    line, link = hl if hl else ("Every game, with the stretch that swung it", "latest-games.html")
    return (f'<div class="nteaser" style="font-size: 15px; color: {MUTED}"><span style="color: #6EA8FF">●</span> {dt:%a}: '
            f'<a href="{link}" class="tlink" style="color: {INK}; font-weight: 600">{e(line)} →</a></div>')


def night_file(dt):
    return f"games/{dt:%Y-%m-%d}.html"


def _wpct(x):
    if x >= 0.9995 or x <= 0.0005:                    # only at the final buzzer
        return "100%" if x > 0.5 else "0%"
    return f"{min(99, max(1, int(round(x * 100))))}%"


def _a_pct(x):
    """'a 10%' / 'an 8%' / 'an 18%'."""
    v = _wpct(x)
    return ("an " if v[0] == "8" or v in ("11%", "18%") else "a ") + v


def _big_play(s, min_move=0.08, as_play=False):
    """The winner's biggest single play, as a sentence, or "" when none moved the odds by min_move."""
    pl = [p for p in (s.get("plays") or []) if p["team"] == s["winner"] and p["after"] - p["before"] >= min_move]
    if not pl:
        return ""
    p = pl[0]
    if as_play:
        return p
    mine, theirs = (p["home"], p["away"]) if p["team"] == s["home"] else (p["away"], p["home"])
    nm = team_name(p["team"])
    where = (f"puts the {nm} up {mine}–{theirs}" if mine > theirs else f"ties it {mine}–{theirs}" if mine == theirs
             else f"cuts it to {theirs - mine}")
    return f'{p["desc"]}, {p["clock"]}: {where}, {nm} {_wpct(p["before"])} → {_wpct(p["after"])}'


def _side_head(s, t):
    """A game's score from one team's side: "W 121–109 vs Hornets" or "L 109–121 at Hornets"."""
    won = s["winner"] == t
    own, opp = (s["home_pts"], s["away_pts"]) if s["home"] == t else (s["away_pts"], s["home_pts"])
    other = s["away"] if s["home"] == t else s["home"]
    where = "vs." if s["home"] == t or s.get("city") else "at"
    return (f'<span style="font-size: 18px; font-weight: 600; color: {INK}"><span style="color: {"#4ADE80" if won else "#F87171"}">{"W" if won else "L"}</span> '
            f'<span class="num">{own}–{opp}</span> <span style="color: {MUTED}; font-weight: 500">{where} {e(team_name(other))}</span>{" (OT)" if s["ot"] else ""}</span>')


def game_card(s, link_teams=True, page=False, side=None):
    """One game: final score, pregame chance, the win-probability chart with the swing marked, and the swing in words.
    side: a team page's team. The score is then from its side (W/L, its points first) and the date is on the card, so a
    screenshot of the card stands alone (Muse, Dec 19: winner-first read oddly on the losing team's page)."""
    import json
    W_, L_ = team_name(s["winner"]), team_name(s["loser"])
    wp_, lp_ = (s["home_pts"], s["away_pts"]) if s["winner"] == s["home"] else (s["away_pts"], s["home_pts"])
    fav = s["home"] if s["pre_home"] >= 0.5 else s["away"]
    fav_p = max(s["pre_home"], 1 - s["pre_home"])
    cup = (f'<span style="font-size: 11px; letter-spacing: 0.08em; text-transform: uppercase; color: #6EA8FF; border: 1px solid rgba(110,168,255,0.45); '
           f'border-radius: 999px; padding: 1px 8px">{e(s["label"])}</span>') if s.get("label") else ""
    tag = (f'<span style="font-size: 11px; letter-spacing: 0.08em; text-transform: uppercase; color: #FBBF24; border: 1px solid rgba(251,191,36,0.4); '
           f'border-radius: 999px; padding: 1px 8px">Upset</span>') if s["pre_winner"] < 0.35 else ""
    # the chart: the home team's chance, top = home wins
    X0, X1, Y0, Y1 = 62, 594, 10, 150
    x = lambda t: X0 + (2880 - t) / 2880 * (X1 - X0)
    y = lambda p: Y0 + (1 - p) * (Y1 - Y0)
    pts = s["curve"]
    path = " ".join(("M" if i == 0 else "L") + f"{x(t):.1f},{y(p):.1f}" for i, (t, p, _, _) in enumerate(pts))
    sw = [q for q in pts if s["t1"] <= q[0] <= s["t0"]]
    swp = " ".join(("M" if i == 0 else "L") + f"{x(t):.1f},{y(p):.1f}" for i, (t, p, _, _) in enumerate(sw))
    qs = "".join(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{Y0}" y2="{Y1}" stroke="{LINE}" stroke-width="1"/>' for t in (2160, 1440, 720))
    ql = "".join(f'<text x="{x(t - 360):.1f}" y="176" text-anchor="middle">Q{k}</text>' for k, t in enumerate((2880, 2160, 1440, 720), 1))
    team = team_name(s["team"])
    end = s["end"].split(" ", 1)[1] if s["end"].split(" ")[0] == s["start"].split(" ")[0] else s["end"]
    run = (f'{s["run_for"]}–{s["run_against"]} {e(team)} run' if s["run_for"] > s["run_against"]
           else f'{e(team)} stretch, outscored {s["run_for"]}–{s["run_against"]}')
    label = (f'{W_} {wp_}, {L_} {lp_}. Win probability chart: the swing was a {s["run_for"]}-{s["run_against"]} {team} stretch from '
             f'{s["start"]} to {s["end"]}, {_wpct(s["before"])} to {_wpct(s["after"])}.')
    svg = (f'<svg class="wpc" viewBox="0 0 600 182" role="img" aria-label="{e(label)}" data-c="{e(json.dumps(pts, separators=(",", ":")))}" '
           f'data-h="{s["home"]}" data-a="{s["away"]}" style="width: 100%; height: auto; display: block; overflow: visible; touch-action: pan-y">'
           f'<rect x="{x(s["t0"]):.1f}" y="{Y0}" width="{max(2, x(s["t1"]) - x(s["t0"])):.1f}" height="{Y1 - Y0}" fill="rgba(110,168,255,0.12)"/>'
           f'{qs}<line x1="{X0}" x2="{X1}" y1="{y(0.5):.1f}" y2="{y(0.5):.1f}" stroke="#3A3F4A" stroke-dasharray="3 4"/>'
           f'<g fill="{DIM}" font-size="17" font-family="Inter, sans-serif">{ql}'
           f'<text x="0" y="{Y0 + 14}">{s["home"]}</text><text x="0" y="{Y1}">{s["away"]}</text>'
           f'<text x="0" y="{y(0.5) + 6:.1f}">50%</text>'
           # 75% toward either team: the upper line is the home team's 75%, the lower the away team's (Muse #15)
           f'<text x="0" y="{y(0.75) + 6:.1f}" font-size="14">75%</text><text x="0" y="{y(0.25) + 6:.1f}" font-size="14">75%</text></g>'
           + "".join(f'<line x1="{X0}" x2="{X1}" y1="{y(q):.1f}" y2="{y(q):.1f}" stroke="#2A2E36" stroke-dasharray="1 5"/>' for q in (0.25, 0.75)) +
           f'<path d="{path}" fill="none" stroke="{MUTED}" stroke-width="2.5" stroke-linejoin="round"/>'
           f'<path d="{swp}" fill="none" stroke="#6EA8FF" stroke-width="4" stroke-linejoin="round" stroke-linecap="round"/>'
           f'<g class="wph" style="display: none"><line y1="{Y0}" y2="{Y1}" stroke="{DIM}"/><circle r="6" fill="{INK}" stroke="#111318" stroke-width="2"/></g></svg>')
    def _line(b):
        bits = [f"{b[k]} {k}" for k in ("pts", "ast", "stl", "blk") if b[k]]
        return f'{e(b["name"])} ({", ".join(bits)})'
    led = s.get("leaders") or []
    led = (" Led by " + (", ".join(_line(b) for b in led[:-1]) + " and " if len(led) > 1 else "") + _line(led[-1]) + ".") if led else ""
    bp = _big_play(s)
    low = (f' The {e(W_)} were down to {_a_pct(s["low_winner"])} chance.' if s["low_winner"] < 0.25 else "")
    ot = " The chart covers regulation; it went to overtime." if s["ot"] else ""
    tl = (lambda t: f'<a href="{team_file(t)}" style="color: {MUTED}; text-decoration: underline">{e(team_name(t))}</a>') if link_teams else (lambda t: e(team_name(t)))
    return (f'<article class="gcard" id="g{s["game"]}" style="scroll-margin-top: 80px; display: flex; flex-direction: column; gap: 10px; padding: 18px 20px; border: 1px solid {LINE}; '
            f'border-radius: 12px; background: #111318; min-width: 0">'
            f'<div style="display: flex; justify-content: space-between; align-items: baseline; gap: 10px; flex-wrap: wrap">'
            + (_side_head(s, side) if side else
               f'<span style="font-size: 18px; font-weight: 600; color: {INK}">{e(W_)} <span class="num">{wp_}</span>, '
               f'<span style="color: {MUTED}; font-weight: 500">{e(L_)} <span class="num">{lp_}</span></span>{" (OT)" if s["ot"] else ""}</span>')
            + f'<span style="display: flex; gap: 6px">{cup}{tag}</span></div>'
            f'<div style="font-size: 13px; color: {MUTED}">{(s["date"].strftime("%a, ") + day(s["date"]) + " · ") if side and s.get("date") is not None else ""}{tl(s["away"])} {"vs." if s.get("city") else "at"} {tl(s["home"])}{(" in " + e(s["city"])) if s.get("city") else ""} · before tip: {e(team_name(fav))} {_wpct(fav_p)}</div>'
            f'{svg}<div class="wpcap" style="font-size: 12px; color: {DIM}; min-height: 16px"><b style="color: {MUTED}; font-weight: 600">Win probability:</b> each team’s chance to win at every moment, from our model. Hover or tap for any point.</div>'
            f'<p style="font-size: 14px; line-height: 1.5; color: {INK}; margin: 0"><b>The swing:</b> {run}, {s["start"]} to {end}: '
            f'{e(team)} <span class="num">{_wpct(s["before"])} → {_wpct(s["after"])}</span>.{led}'
            f'<span style="color: {MUTED}">{low}{ot}</span></p>'
            + (f'<p style="font-size: 14px; line-height: 1.5; color: {INK}; margin: 0"><b>Biggest play:</b> {e(bp)}. '
               f'<a href="{nba_play_url(s, _big_play(s, as_play=True))}" target="_blank" rel="noopener" style="color: {MUTED}; text-decoration: underline; white-space: nowrap">Watch on NBA.com ↗</a></p>' if bp
               # no play moved it 8+ points (a favorite pulling away): still name the winner's biggest, or link the game,
               # so every card has something to watch (Muse, Dec 19: 5 of 12 cards had no Watch link)
               else (lambda p0: f'<p style="font-size: 14px; line-height: 1.5; color: {MUTED}; margin: 0"><b style="color: {INK}">Biggest play:</b> '
                     + (f'no single play moved the odds 8 points; the {e(W_)}’ biggest was {e(p0["desc"])}, {p0["clock"]}, <span class="num">{_wpct(p0["before"])} → {_wpct(p0["after"])}</span>. '
                        f'<a href="{nba_play_url(s, p0)}" target="_blank" rel="noopener" style="color: {MUTED}; text-decoration: underline; white-space: nowrap">Watch on NBA.com ↗</a></p>'
                        if p0 else f'no single play swung it. <a href="{nba_game_url(s)}" target="_blank" rel="noopener" style="color: {MUTED}; text-decoration: underline; white-space: nowrap">The game on NBA.com ↗</a></p>'))(
                   next((p for p in (s.get("plays") or []) if p["team"] == s["winner"] and p["after"] > p["before"]), None)))
            + ("" if page else f'<a href="{game_file(s)}" style="font-size: 14px; color: #6EA8FF; text-decoration: underline">Full game: every big play, run and lead →</a>')
            + '</article>')


GAME_JS = """<script>
document.querySelectorAll('svg.wpc').forEach(function (sv) {
  var c = JSON.parse(sv.dataset.c), h = sv.dataset.h, a = sv.dataset.a, hov = sv.querySelector('.wph'), cap = sv.parentNode.querySelector('.wpcap');
  var X0 = 62, X1 = 594, Y0 = 10, Y1 = 150, base = cap.textContent;
  function at(ev) {
    var r = sv.getBoundingClientRect(), px = (ev.clientX - r.left) / r.width * 600, t = 2880 - (px - X0) / (X1 - X0) * 2880, b = c[0];
    c.forEach(function (q) { if (Math.abs(q[0] - t) < Math.abs(b[0] - t)) b = q; });
    var x = X0 + (2880 - b[0]) / 2880 * (X1 - X0), y = Y0 + (1 - b[1]) * (Y1 - Y0);
    hov.style.display = ''; hov.querySelector('line').setAttribute('x1', x); hov.querySelector('line').setAttribute('x2', x);
    hov.querySelector('circle').setAttribute('cx', x); hov.querySelector('circle').setAttribute('cy', y);
    var p = Math.floor((2880 - b[0]) / 720) + 1, left = b[0] - (4 - Math.min(p, 4)) * 720; if (p > 4) { p = 4; left = 0; }
    var lead = b[1] >= 0.5 ? h : a, pw = b[1] >= 0.5 ? b[1] : 1 - b[1], pc = pw > 0.9995 ? 100 : Math.min(99, Math.max(1, Math.round(pw * 100)));
    cap.textContent = 'Q' + p + ' ' + Math.floor(left / 60) + ':' + String(Math.round(left % 60) % 60).padStart(2, '0') + ' · ' + a + ' ' + b[3] + ', ' + h + ' ' + b[2] + ' · ' + lead + ' ' + pc + '% to win';
  }
  sv.addEventListener('pointermove', at); sv.addEventListener('pointerdown', at);
  sv.addEventListener('pointerleave', function () { hov.style.display = 'none'; cap.textContent = base; });
});
</script>"""


def game_file(s):
    return f'games/{pd.Timestamp(s["date"]):%Y-%m-%d}-{s["away"].lower()}-{s["home"].lower()}.html'


def nba_game_url(s, period=None):
    """The game on NBA.com; with a period, its play-by-play for that quarter (each play there has its video)."""
    u = f'https://www.nba.com/game/{s["away"].lower()}-vs-{s["home"].lower()}-{s["game"]}'
    return u + (f"/play-by-play?period=Q{period}" if period else "")


def nba_play_url(s, p):
    """One play's video on NBA.com (its event number from the play-by-play); the quarter's play-by-play if we lack it."""
    if p.get("event") is None:
        return nba_game_url(s, int(p["clock"][1]))
    from urllib.parse import quote
    return (f'https://www.nba.com/stats/events?GameEventID={p["event"]}&GameID={s["game"]}&Season={SEASON}&flag=1'
            f'&title={quote(p["desc"])}')


def _clock_of(t):
    p = min(4, int((2880 - t) // 720) + 1)
    r = t - (4 - p) * 720
    return f"Q{p} {int(r // 60)}:{int(round(r % 60)) % 60:02d}"


def _runs(s, n=3, max_sec=360):
    """The n biggest moves in win probability over at most max_sec, not overlapping, from the saved curve."""
    c = s["curve"]
    found, used = [], []
    for _ in range(n):
        best = None
        for j in range(len(c)):
            for i in range(j - 1, -1, -1):
                if c[i][0] - c[j][0] > max_sec:
                    break
                if any(not (c[i][0] <= b or c[j][0] >= a) for a, b in used):
                    continue
                dv = c[j][1] - c[i][1]
                if best is None or abs(dv) > abs(best[0]):
                    best = (dv, i, j)
        if best is None or abs(best[0]) < 0.08:
            break
        dv, i, j = best
        a, b = c[i], c[j]
        home = dv > 0
        rf, ra = (b[2] - a[2], b[3] - a[3]) if home else (b[3] - a[3], b[2] - a[2])
        found.append(dict(team=s["home"] if home else s["away"], run_for=rf, run_against=ra, start=_clock_of(a[0]), end=_clock_of(b[0]),
                          before=a[1] if home else 1 - a[1], after=b[1] if home else 1 - b[1], t=a[0]))
        used.append((a[0], b[0]))
    return found


def game_page(d, s):
    """One game: the chart and swing, the plays and runs that moved it most, its shape, and what it changed."""
    dt = pd.Timestamp(s["date"])
    W_, L_ = team_name(s["winner"]), team_name(s["loser"])
    wp_, lp_ = (s["home_pts"], s["away_pts"]) if s["winner"] == s["home"] else (s["away_pts"], s["home_pts"])
    if _comeback(s):
        h = f"The {W_} came back from {_a_pct(s['low_winner'])} chance to beat the {L_}"
    elif s["pre_winner"] < 0.35:
        h = f"The {W_} beat the {L_} as {_wpct(s['pre_winner'])} underdogs"
    else:
        h = f"The {W_} beat the {L_} {wp_}–{lp_}"
    where = f' in {s["city"]}' if s.get("city") else ""
    sub = (f'{W_} {wp_}, {L_} {lp_}{" in overtime" if s["ot"] else ""}{where}, {dt:%a} {day(dt)}'
           + (f' ({s["label"]})' if s.get("label") else "") + ". Win probability through the game from our own model, and what moved it.")
    th = lambda cells, cols: (f'<div role="row" class="trow thead" style="grid-template-columns: {cols}">'
                              + "".join(f'<span role="columnheader"{" class=r" if k >= 3 else ""}>{c}</span>' for k, c in enumerate(cells)) + "</div>")
    blocks = [f'<section style="max-width: 760px">{game_card(s, page=True)}</section>']
    pl = s.get("plays") or []
    if pl:
        cols = "72px 110px minmax(0, 1fr) 70px 110px"
        rows = ""
        for p in pl:
            per = int(p["clock"][1])
            rows += (f'<div role="row" class="trow" style="grid-template-columns: {cols}"><span class="num" style="color: {MUTED}">{p["clock"]}</span>'
                     f'<span>{e(team_name(p["team"]))}</span><span>{e(p["desc"])} <a href="{nba_play_url(s, p)}" target="_blank" rel="noopener" '
                     f'style="color: {DIM}; text-decoration: underline; white-space: nowrap">Watch on NBA.com ↗</a></span>'
                     f'<span class="num r">{p["away"]}–{p["home"]}</span><span class="num r">{_wpct(p["before"])} → {_wpct(p["after"])}</span></div>')
        _ph = ("Each play’s change in the chance to win for the team it helped. Score is " + s["away"] + "–" + s["home"]
               + ". The NBA.com link opens the play’s video (NBA.com asks you to sign in, free)")
        blocks.append(f'<section class="card">{section_head("The plays that moved it most", _ph)}'
                      f'<div role="table" class="tbl gtbl" aria-label="Biggest plays">{th(["Clock", "Team", "Play", "Score", "Chance"], cols)}{rows}</div></section>')
    runs = s.get("runs") or _runs(s)
    if runs:
        cols = "minmax(0, 1fr) 70px 160px 110px"
        rows = "".join(f'<div role="row" class="trow" style="grid-template-columns: {cols}"><span>{e(team_name(r["team"]))}</span>'
                       f'<span class="num">{r["run_for"]}–{r["run_against"]}</span><span class="num" style="color: {MUTED}">{r["start"]} to {r["end"].split(" ", 1)[1] if r["end"][:2] == r["start"][:2] else r["end"]}</span>'
                       f'<span class="num r">{_wpct(r["before"])} → {_wpct(r["after"])}</span></div>' for r in runs)
        blocks.append(f'<section class="card">{section_head("The stretches that moved it most", "Up to six minutes each, biggest first: the points each side scored and the chance to win before and after")}'
                      f'<div role="table" class="tbl gtbl" aria-label="Biggest runs">{th(["Team", "Run", "When", "Chance"], cols)}{rows}</div></section>')
    sh = s.get("shape")
    if sh:
        lead = lambda t: (f'{e(team_name(t))}: <span class="num" style="color: {INK}">{sh[t]["lead"]}</span> ({sh[t]["clock"]})' if sh[t]["lead"] else f"{e(team_name(t))}: never led")
        blocks.append(f'<section class="card" style="gap: 8px">{section_head("Shape of the game", "Largest lead for each team, and how often it changed hands")}'
                      f'<p style="font-size: 15px; color: {MUTED}; margin: 0">Largest lead: {lead(s["away"])} · {lead(s["home"])}</p>'
                      f'<p style="font-size: 15px; color: {MUTED}; margin: 0"><span class="num" style="color: {INK}">{sh["lead_changes"]}</span> lead changes, '
                      f'<span class="num" style="color: {INK}">{sh["ties"]}</span> ties</p></section>')
    try:
        hist = pd.read_parquet(STANDINGS_HISTORY)
        days = sorted(hist["DATE"].unique())
        if dt in days and days.index(dt) > 0 and not s.get("label"):
            a = hist[hist["DATE"] == days[days.index(dt) - 1]].set_index("TEAM")["PROJ_W"]
            b = hist[hist["DATE"] == dt].set_index("TEAM")["PROJ_W"]
            items = "".join(f'<p style="font-size: 15px; color: {MUTED}; margin: 0"><a href="{team_file(t)}" style="color: {INK}; text-decoration: underline">{e(team_name(t))}</a> '
                            f'<span class="num" style="color: {INK}">{a[t]:.1f} → {b[t]:.1f}</span> projected wins</p>' for t in (s["winner"], s["loser"]) if t in a and t in b)
            if items:
                blocks.append(f'<section class="card" style="gap: 8px">{section_head("What it changed", "Each team’s projected wins before and after that night: this game, other results that night and injury news all count")}{items}</section>')
    except Exception:
        pass
    blocks.append(f'<p style="font-size: 14px; color: {MUTED}; margin: 0"><a href="{night_file(dt)}" style="color: {INK}; text-decoration: underline">Every game that night</a> · '
                  f'<a href="{nba_game_url(s)}" target="_blank" rel="noopener" style="color: {INK}; text-decoration: underline">Box score and video on NBA.com ↗</a></p>')
    body = ('<style>.gtbl .trow{display:grid;gap:10px;align-items:baseline;padding:8px 0;border-bottom:1px solid #1E2128;font-size:14px}'
            '.gtbl .r{text-align:right}@media (max-width: 640px){.gtbl .thead{display:none}.gtbl .trow{grid-template-columns:1fr 1fr !important}'
            '.gtbl .trow>:nth-child(3){grid-column:1/-1}.gtbl .r{text-align:left}}</style>' + "".join(blocks))
    foot = ("Play-by-play from NBA.com. The model reads the score, time left, who has the ball, and how both teams had played "
            "before tip; it was checked on the 2025-26 season, which it never saw. Overtime isn't charted.")
    eb = f'{s["away"]} at {s["home"]}' if not s.get("city") else f'{s["away"]} vs. {s["home"]}'
    page_ = _page_shell(d, "latest-games", f"{team_name(s['away'])} vs {team_name(s['home'])}, {dt:%B} {dt.day}, {dt.year}: Win Probability and Biggest Plays",
                        h, sub, game_file(s), eb, h, sub, body, foot)
    return page_.replace(f"{eb} · {SEASON} · games through {day(d['today'])}", f"{eb} · {dt:%a}, {dt:%b} {dt.day}, {dt.year}", 1)


def night_page(d, dt, latest=False):
    """Every game of one night: who was favored, the win-probability chart, and the stretch that swung it. latest: the
    newest night, at latest-games.html; every night also has its own page under games/."""
    n = _night()
    if not n or dt not in n[0]:
        return None
    nights, night = list(n[0]), n[0][dt]
    top = night[0]
    hl = _night_headline(dt, night)
    if hl:
        h = hl[0]
    else:
        h = f"{len(night)} game{'s' if len(night) != 1 else ''}, and the stretch that decided each"
    sub = f"Every game from {dt:%a}, {day(dt)}, and the run that swung it. Comebacks and upsets first."     # shorter (user, Dec 27)
    k = nights.index(dt)
    lk = lambda x, txt: f'<a href="{night_file(x)}" style="color: {INK}; text-decoration: underline">{txt}</a>'
    prev = lk(nights[k - 1], f"← {nights[k - 1]:%a}, {day(nights[k - 1])}") if k > 0 else ""
    nxt = lk(nights[k + 1], f"{nights[k + 1]:%a}, {day(nights[k + 1])} →") if k + 1 < len(nights) else ""
    opts = "".join(f'<option value="{night_file(x)}"{" selected" if x == dt else ""}>{x:%a}, {day(x)}, {x.year} ({len(n[0][x])} game{"s" if len(n[0][x]) != 1 else ""})</option>'
                   for x in reversed(nights))
    bar = (f'<nav aria-label="Other nights" style="display: flex; gap: 10px 22px; align-items: center; flex-wrap: wrap; font-size: 14px; color: {MUTED}">'
           f'{prev}<label style="display: flex; gap: 8px; align-items: center">Any night '
           f'<select class="nightpick" style="font: inherit; color: {INK}; background: #111318; border: 1px solid {LINE}; border-radius: 8px; padding: 5px 8px">{opts}</select></label>{nxt}</nav>'
           '<script>document.querySelector(".nightpick").onchange = function () { '
           'location.href = (location.pathname.indexOf("/games/") >= 0 ? "../" : "") + this.value; };</script>')
    how = (f'<style>.gcard:target{{border-color:#6EA8FF;box-shadow:0 0 0 1px #6EA8FF}}</style>'
           f'<p style="font-size: 13px; line-height: 1.55; color: {MUTED}; max-width: 860px; margin: 0"><b style="color: {INK}">How to read it:</b> '
           f"{GAME_HOW}</p>")
    body = (bar + how + f'<section style="display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 420px), 1fr)); gap: 16px">'
            + "".join(game_card(s) for s in night) + "</section>")
    foot = ("Play-by-play from NBA.com. The model reads the score, time left, who has the ball, and how both teams had played "
            "before tip. It learned from the 2022-23 to 2024-25 seasons and was checked on 2025-26, which it never saw: teams it gave "
            "75% won 76% of the time. Overtime isn't charted.")
    if latest:
        try:                                     # who's in form, under the newest night (user, Dec 28)
            import stats_page
            body += stats_page.hot_cold_html(sys.modules[__name__])
        except Exception as ex:
            print(f"⚠️ hot and cold left out ({type(ex).__name__}: {ex})")
        return _page_shell(d, "latest-games", f"NBA Latest Games: Win Probability for Every Game, {day(dt)}", h, sub, "latest-games.html",
                           "Latest games", h, sub, body, foot)
    page_ = _page_shell(d, "latest-games", f"NBA Games, {dt:%B} {dt.day}, {dt.year}: Win Probability and Swings", h, sub, night_file(dt),
                        f"Games of {dt:%b} {dt.day}", h, sub, body, foot)
    return page_.replace(f"Games of {dt:%b} {dt.day} · {SEASON} · games through {day(d['today'])}", f"Games of {dt:%a}, {dt:%b} {dt.day} · {SEASON}", 1)


LAST_NIGHT_REDIRECT = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="robots" content="noindex">
<link rel="canonical" href="https://nothingbutnumbers.net/latest-games.html">
<meta http-equiv="refresh" content="0; url=latest-games.html"><title>Latest games · Nothing But Numbers</title></head>
<body><a href="latest-games.html">Latest games</a></body></html>
"""


def play_types_page(d):
    """Every team on NBA.com's ten play types: how often it runs (or faces) each and the points per play, ranked."""
    pt = _team_play_types()
    if pt is None or pt.empty:
        return None
    import json
    teams = sorted(pt["TEAM"].unique(), key=team_name)
    data = {"order": PT_ORDER, "label": PT_LABEL, "teams": [], "lg": {}}
    for side in ("offense", "defense"):
        x = pt[pt["SIDE"] == side]
        lg = {}
        for k in PT_ORDER:
            y = x[x["PLAY_TYPE"] == k]
            lg[k] = [round(float((y["PPP"] * y["POSS"]).sum() / y["POSS"].sum()), 3), round(float(y["POSS_PCT"].mean()), 4)]
        data["lg"][side[0]] = lg
    for t in teams:
        row = {"t": team_name(t), "h": team_file(t)}
        for side in ("offense", "defense"):
            x = pt[(pt["SIDE"] == side) & (pt["TEAM"] == t)].set_index("PLAY_TYPE")
            row[side[0]] = {k: [round(float(x.at[k, "PPP"]), 3), round(float(x.at[k, "POSS_PCT"]), 4), round(float(x.at[k, "POSS"]), 1)]
                            for k in PT_ORDER if k in x.index}
        data["teams"].append(row)
    h, sub = _pt_lead(pt)
    btn = lambda grp, k, lab, on="": (f'<button type="button" class="ptb{on}" data-g="{grp}" data-k="{k}">{lab}</button>')
    controls = (f'<div style="display: flex; flex-wrap: wrap; gap: 10px 22px; align-items: center; font-size: 13px; color: {DIM}">'
                f'<span style="display: inline-flex; gap: 6px; align-items: center">Side {btn("side", "o", "Offense", " on")}{btn("side", "d", "Defense")}</span>'
                f'<span style="display: inline-flex; gap: 6px; align-items: center">Show {btn("m", "ppp", "Points per play", " on")}{btn("m", "freq", "How often")}</span></div>')
    script = """<script>
(() => {
  const D = %s, el = document.getElementById("pt-table"), note = document.getElementById("pt-note");
  let side = "o", m = "ppp", sortK = null, sortDir = 1;
  // phones: one play type at a time, every team ranked (the 11-column grid needed a sideways swipe; Dec 27)
  const mq = window.matchMedia("(max-width: 600px)"), pick = document.getElementById("pt-pick"); let pk = D.order[0];
  const val = (r, k) => { const v = r[side][k]; return v ? (m === "ppp" ? v[0] : v[1]) : null; };
  function ranks(k) {           // 1 = best (offense: most points; defense: fewest) or most often
    const vs = D.teams.map(r => val(r, k)).filter(v => v !== null);
    const good = m === "ppp" && side === "d" ? (a, b) => a - b : (a, b) => b - a;
    const sorted = vs.slice().sort(good);
    return v => v === null ? null : sorted.indexOf(v) + 1;
  }
  function tint(rank) {
    if (rank === null) return "";
    const t = (15.5 - rank) / 14.5;
    if (m === "freq") return "background: rgba(110,168,255," + (Math.max(t, -1) * 0.22 + 0.24).toFixed(3) + ")";
    return "background: " + (t >= 0 ? "rgba(52,211,153," : "rgba(248,113,113,") + (Math.abs(t) * 0.42).toFixed(3) + ")";
  }
  const fmt = v => v === null ? "–" : (m === "ppp" ? v.toFixed(2) : (v * 100).toFixed(1) + "%%");
  function drawPhone() {
    pick.style.display = "flex"; el.classList.add("ptph");
    pick.innerHTML = D.order.map(k => "<button type='button' class='ptb" + (k === pk ? " on" : "") + "' data-pk='" + k + "'>" + D.label[k] + "</button>").join("");
    pick.querySelectorAll("button").forEach(b => b.onclick = () => { pk = b.dataset.pk; draw(); });
    const R = ranks(pk), lg = D.lg[side];
    const rows = D.teams.slice().sort((a, b) => { const ra = R(val(a, pk)), rb = R(val(b, pk)); return ((ra === null) - (rb === null)) || (ra - rb); });
    let html = "<thead><tr><th class='ptn'>#</th><th class='ptt'>Team</th><th>" + D.label[pk] + "</th><th>A game</th></tr></thead><tbody>";
    html += "<tr class='ptlg'><td class='ptn'></td><td class='ptt'>League average</td><td>" + fmt(m === "ppp" ? lg[pk][0] : lg[pk][1]) + "</td><td></td></tr>";
    rows.forEach(r => { const v = val(r, pk), rk = R(v), p = r[side][pk];
      html += "<tr><td class='ptn'>" + (rk || "") + "</td><td class='ptt'><a href='" + r.h + "'>" + r.t + "</a></td><td style='" + tint(rk) + "'>" + fmt(v) + "</td><td class='ptg'>" + (p ? p[2].toFixed(1) : "–") + "</td></tr>"; });
    el.innerHTML = html + "</tbody>";
    note.textContent = (m === "freq" ? "Share of " + (side === "o" ? "its own" : "opponents'") + " plays that end in this type. Darker blue: more often."
      : (side === "o" ? "Points scored per play. Green: better than most teams; red: worse." : "Points allowed per play. Green: allows fewer than most teams; red: more.")) + " Tap a play type to rank every team by it. A game: plays like this per game.";
  }
  function draw() {
    if (mq.matches) return drawPhone();
    pick.style.display = "none"; el.classList.remove("ptph");
    const R = {}; D.order.forEach(k => R[k] = ranks(k));
    let rows = D.teams.slice();
    if (sortK) rows.sort((a, b) => { const ra = R[sortK](val(a, sortK)), rb = R[sortK](val(b, sortK));
      return ((ra === null) - (rb === null)) || sortDir * (ra - rb); });
    const lg = D.lg[side];
    let html = "<thead><tr><th class='ptt'>Team</th>" + D.order.map(k => "<th data-k='" + k + "' class='" + (k === sortK ? "on" : "") + "' title='Sort by " + D.label[k] + "'>" + D.label[k] + (k === sortK ? " ↓" : "") + "</th>").join("") + "</tr></thead><tbody>";
    html += "<tr class='ptlg'><td class='ptt'>League average</td>" + D.order.map(k => "<td>" + fmt(m === "ppp" ? lg[k][0] : lg[k][1]) + "</td>").join("") + "</tr>";
    rows.forEach(r => {
      html += "<tr><td class='ptt'><a href='" + r.h + "'>" + r.t + "</a></td>" + D.order.map(k => {
        const v = val(r, k), rk = R[k](v), p = r[side][k];
        return "<td style='" + tint(rk) + "' title='" + r.t + ", " + D.label[k] + ": " + fmt(v) + (rk ? " (" + rk + ordinal(rk) + ")" : "") + (p ? ", " + p[2] + " plays a game" : "") + "'>" + fmt(v) + "</td>";
      }).join("") + "</tr>";
    });
    el.innerHTML = html + "</tbody>";
    el.querySelectorAll("th[data-k]").forEach(th => th.onclick = () => { sortK = th.dataset.k; draw(); });
    note.textContent = m === "freq" ? "Share of " + (side === "o" ? "its own" : "opponents'") + " plays that end in each type. Darker blue: more often. Click a column to rank by it."
      : (side === "o" ? "Points scored per play. Green: better than most teams; red: worse." : "Points allowed per play. Green: allows fewer than most teams; red: more.") + " Click a column to rank by it.";
  }
  const ordinal = n => (n %% 100 >= 11 && n %% 100 <= 13) ? "th" : ({1: "st", 2: "nd", 3: "rd"}[n %% 10] || "th");
  document.querySelectorAll(".ptb").forEach(b => b.addEventListener("click", () => {
    document.querySelectorAll(".ptb[data-g='" + b.dataset.g + "']").forEach(x => x.classList.toggle("on", x === b));
    if (b.dataset.g === "side") side = b.dataset.k; else m = b.dataset.k;
    draw();
  }));
  mq.addEventListener("change", draw);
  draw();
})();
</script>""" % json.dumps(data, separators=(",", ":"))
    # "Who plays differently this year" (moved from the standings page Dec 27; below the main table since Dec 28)
    style_js = ("<script>" + top_js() + "\n{ const b = document.getElementById('saveStyle'); if (b && typeof STYLE_IMG !== 'undefined') b.onclick = function () { "
                "saveButton(this, 'play-types', () => [topImage(STYLE_IMG), 'play-style-changes.png']); }; }</script>")
    body = (f'<section class="card">{section_head("Every team, every type of play", "From NBA.com’s play-type tracking, this season")}'
            f'{controls}<p id="pt-note" class="sub" style="margin: 0"></p>'
            f'<div id="pt-pick" style="display: none; flex-wrap: wrap; gap: 6px; margin-top: 10px"></div><div class="ptwrap"><table id="pt-table" class="pttab num"></table></div>'
            f'<p class="foot">Each play is tagged by how it ended: a shot, a turnover or free throws. Spot-up: a catch-and-shoot or a quick move off the catch. '
            f'Transition: before the defense sets. P&amp;R ball handler and roll man: the two ends of a pick-and-roll. Cut: a move to the basket off the ball. '
            f'Handoff: from a teammate’s hand-off. Off screen: coming off a screen away from the ball. Putback: a shot right after an offensive rebound. '
            f'Post-ups, off-screen plays and handoffs are rare, so a few games move them a lot.</p>'
            f'<style>.ptb{{cursor:pointer;font:inherit;font-size:13px;color:{INK};background:transparent;border:1px solid {LINE};border-radius:999px;padding:4px 11px}}'
            f'.ptb.on{{border-color:#6EA8FF;background:rgba(110,168,255,0.12)}}'
            f'.ptwrap{{overflow-x:auto;-webkit-overflow-scrolling:touch;margin-top:6px}}'
            f'.pttab{{border-collapse:separate;border-spacing:2px;font-size:13px;width:100%;min-width:900px}}'
            f'.pttab th{{font-family:Inter,system-ui,sans-serif;font-size:11px;font-weight:500;letter-spacing:.04em;text-transform:uppercase;color:{DIM};text-align:right;padding:6px 8px;cursor:pointer;vertical-align:bottom;line-height:1.3}}'
            f'.pttab th.on{{color:#6EA8FF}}.pttab th.ptt{{text-align:left;cursor:default}}'
            f'.pttab td{{text-align:right;padding:7px 8px;border-radius:4px;color:{INK}}}'
            f'.pttab .ptt{{text-align:left;font-family:Inter,system-ui,sans-serif;position:sticky;left:0;background:#0C0D10;z-index:1;white-space:nowrap;padding-right:14px}}'
            f'.pttab.ptph{{min-width:0}}.pttab .ptn{{color:#969CA7;width:24px;text-align:right;padding-right:4px}}.pttab .ptg{{color:#969CA7}}.pttab.ptph .ptt{{position:static;white-space:normal}}.pttab .ptt a{{color:{INK}}}.pttab tr.ptlg td{{color:{MUTED};border-bottom:1px solid {LINE}}}.pttab tr.ptlg .ptt{{font-weight:600;color:{INK}}}</style>'
            f'{script}</section>' + style_card(d) + style_js)  # style changes go below the main table (user, Dec 28)
    return _page_shell(d, "play-types", f"NBA Team Play Types {SEASON}: Offense and Defense", h, sub, "play-types.html",
                       "Play types", h, sub, body, "Play types from NBA.com.")


HEAT_JS = """<script>
(() => {
  document.querySelectorAll(".heat").forEach(box => {
    const D = JSON.parse(box.querySelector("script[type='application/json']").textContent);
    const el = box.querySelector("table"), note = box.querySelector(".heatnote");
    let side = "o", mi = 0, sortK = null;
    // phones: one column at a time, every team ranked (the grid needed a sideways swipe; Dec 27)
    const mq = window.matchMedia("(max-width: 600px)"), wide = el.style.minWidth, pick = document.createElement("div");
    pick.style.cssText = "display: none; flex-wrap: wrap; gap: 6px; margin-top: 10px"; el.parentElement.before(pick);
    let pk = D.order[0];
    const M = () => D.metrics[mi];
    const val = (r, k) => { const v = r[side] && r[side][k]; return v ? v[M().i] : null; };
    const fmt = v => v === null || v === undefined ? "–" : (M().fmt === "pct" ? (v * 100).toFixed(1) + "%" : v.toFixed(2));
    const ordinal = n => (n % 100 >= 11 && n % 100 <= 13) ? "th" : ({1: "st", 2: "nd", 3: "rd"}[n % 10] || "th");
    function ranker(k) {
      const vs = D.teams.map(r => val(r, k)).filter(v => v !== null);
      const low = M().kind === "perf" && side === "d";
      const sorted = vs.slice().sort(low ? (a, b) => a - b : (a, b) => b - a);
      return v => v === null ? null : sorted.indexOf(v) + 1;
    }
    function tint(rank) {
      if (rank === null) return "";
      const t = (15.5 - rank) / 14.5;
      if (M().kind === "freq") return "background: rgba(110,168,255," + (t * 0.22 + 0.24).toFixed(3) + ")";
      return "background: " + (t >= 0 ? "rgba(52,211,153," : "rgba(248,113,113,") + (Math.abs(t) * 0.42).toFixed(3) + ")";
    }
    function drawPhone() {
      pick.style.display = "flex"; el.style.minWidth = "0"; el.classList.add("ptph");
      pick.innerHTML = D.order.map(k => "<button type='button' class='ptb" + (k === pk ? " on" : "") + "' data-pk='" + k + "'>" + D.label[k] + "</button>").join("");
      pick.querySelectorAll("button").forEach(b => b.onclick = () => { pk = b.dataset.pk; draw(); });
      const R = ranker(pk), lg = D.lg[side];
      const rows = D.teams.slice().sort((a, b) => { const ra = R(val(a, pk)), rb = R(val(b, pk)); return ((ra === null) - (rb === null)) || (ra - rb); });
      let h = "<thead><tr><th class='ptn'>#</th><th class='ptt'>Team</th><th>" + D.label[pk] + "</th></tr></thead><tbody>";
      h += "<tr class='ptlg'><td class='ptn'></td><td class='ptt'>League average</td><td>" + fmt(lg[pk] ? lg[pk][M().i] : null) + "</td></tr>";
      rows.forEach(r => { const v = val(r, pk), rk = R(v);
        h += "<tr><td class='ptn'>" + (rk || "") + "</td><td class='ptt'><a href='" + r.h + "'>" + r.t + "</a></td><td style='" + tint(rk) + "'>" + fmt(v) + "</td></tr>"; });
      el.innerHTML = h + "</tbody>";
      note.textContent = (M().note[side] || "") + " Tap a button above to rank every team by it.";
    }
    function draw() {
      if (mq.matches) return drawPhone();
      pick.style.display = "none"; el.style.minWidth = wide; el.classList.remove("ptph");
      const R = {}; D.order.forEach(k => R[k] = ranker(k));
      const rows = D.teams.slice();
      if (sortK) rows.sort((a, b) => { const ra = R[sortK](val(a, sortK)), rb = R[sortK](val(b, sortK)); return ((ra === null) - (rb === null)) || (ra - rb); });
      const lg = D.lg[side];
      let h = "<thead><tr><th class='ptt'>Team</th>" + D.order.map(k => "<th data-k='" + k + "' class='" + (k === sortK ? "on" : "") + "' title='Rank by " + D.label[k] + "'>" + D.label[k] + (k === sortK ? " ↓" : "") + "</th>").join("") + "</tr></thead><tbody>";
      h += "<tr class='ptlg'><td class='ptt'>League average</td>" + D.order.map(k => "<td>" + fmt(lg[k] ? lg[k][M().i] : null) + "</td>").join("") + "</tr>";
      rows.forEach(r => {
        h += "<tr><td class='ptt'><a href='" + r.h + "'>" + r.t + "</a></td>" + D.order.map(k => {
          const v = val(r, k), rk = R[k](v);
          return "<td style='" + tint(rk) + "' title='" + r.t + ", " + D.label[k] + ": " + fmt(v) + (rk ? " (" + rk + ordinal(rk) + ")" : "") + "'>" + fmt(v) + "</td>";
        }).join("") + "</tr>";
      });
      el.innerHTML = h + "</tbody>";
      el.querySelectorAll("th[data-k]").forEach(th => th.onclick = () => { sortK = th.dataset.k; draw(); });
      note.textContent = (M().note[side] || "") + " Click a column to rank by it.";
    }
    box.querySelectorAll(".ptb").forEach(b => b.addEventListener("click", () => {
      box.querySelectorAll(".ptb[data-g='" + b.dataset.g + "']").forEach(x => x.classList.toggle("on", x === b));
      if (b.dataset.g === "side") side = b.dataset.k; else mi = +b.dataset.k;
      draw();
    }));
    mq.addEventListener("change", draw);
    draw();
  });
})();
</script>"""

HEAT_CSS = (f'<style>.ptb{{cursor:pointer;font:inherit;font-size:13px;color:{INK};background:transparent;border:1px solid {LINE};border-radius:999px;padding:4px 11px}}'
            f'.ptb.on{{border-color:#6EA8FF;background:rgba(110,168,255,0.12)}}'
            f'.ptwrap{{overflow-x:auto;-webkit-overflow-scrolling:touch;margin-top:6px}}'
            f'.pttab{{border-collapse:separate;border-spacing:2px;font-size:13px;width:100%}}'
            f'.pttab th{{font-family:Inter,system-ui,sans-serif;font-size:11px;font-weight:500;letter-spacing:.04em;text-transform:uppercase;color:{DIM};text-align:right;padding:6px 8px;cursor:pointer;vertical-align:bottom;line-height:1.3}}'
            f'.pttab th.on{{color:#6EA8FF}}.pttab th.ptt{{text-align:left;cursor:default}}'
            f'.pttab td{{text-align:right;padding:7px 8px;border-radius:4px;color:{INK}}}'
            f'.pttab .ptt{{text-align:left;font-family:Inter,system-ui,sans-serif;position:sticky;left:0;background:#0C0D10;z-index:1;white-space:nowrap;padding-right:14px}}'
            f'.pttab .ptt a{{color:{INK}}}.pttab tr.ptlg td{{color:{MUTED};border-bottom:1px solid {LINE}}}.pttab .ptn{{color:#969CA7;width:24px;text-align:right;padding-right:4px}}.pttab.ptph .ptt{{position:static;white-space:normal}}.pttab tr.ptlg .ptt{{font-weight:600;color:{INK}}}</style>')


def heat_card(title, subtitle, data, metrics, foot, min_width=640):
    """A sortable team x column heatmap with Offense/Defense and metric toggles (play types, shot zones, contests).
    data: {order, label, teams: [{t, h, o: {col: [values]}, d: {...}}], lg: {o: {col: [values]}, d: {...}}};
    metrics: [{name, i (index into the values), kind ('perf' colors good/bad, 'freq' neutral), fmt ('pct'|'f2'), note: {o, d}}]."""
    import json
    payload = dict(data, metrics=metrics)
    btn = lambda grp, k, lab, on: f'<button type="button" class="ptb{" on" if on else ""}" data-g="{grp}" data-k="{k}">{lab}</button>'
    controls = (f'<div style="display: flex; flex-wrap: wrap; gap: 10px 22px; align-items: center; font-size: 13px; color: {DIM}">'
                f'<span style="display: inline-flex; gap: 6px; align-items: center">Side {btn("side", "o", "Offense", True)}{btn("side", "d", "Defense", False)}</span>'
                f'<span style="display: inline-flex; gap: 6px; align-items: center; flex-wrap: wrap">Show '
                + "".join(btn("m", j, m["name"], j == 0) for j, m in enumerate(metrics)) + "</span></div>")
    blob = json.dumps(payload, separators=(",", ":")).replace("</", "<" + chr(92) + "/")
    return (f'<section class="card heat">{section_head(title, subtitle)}{controls}<p class="heatnote sub" style="margin: 0"></p>'
            f'<div class="ptwrap"><table class="pttab num" style="min-width: {min_width}px"></table></div><p class="foot">{foot}</p>'
            f'<script type="application/json">{blob}</script></section>')


ZONES = ["Rim", "Paint (non-rim)", "Mid-range", "Corner 3", "Above-break 3"]
ZONE_LABEL = {"Rim": "At the rim", "Paint (non-rim)": "Paint, not rim", "Mid-range": "Mid-range", "Corner 3": "Corner three",
              "Above-break 3": "Above-the-break three"}
CONTESTS = ["Very tight (0-2 ft)", "Tight (2-4 ft)", "Open (4-6 ft)", "Wide open (6+ ft)"]
CONTEST_LABEL = {"Very tight (0-2 ft)": "Very tight, 0–2 ft", "Tight (2-4 ft)": "Tight, 2–4 ft", "Open (4-6 ft)": "Open, 4–6 ft",
                 "Wide open (6+ ft)": "Wide open, 6+ ft"}


def _team_table(name):
    f = ROOT / "data" / f"team_{name}_{SEASON.replace('-', '_')}_regular_season.parquet"
    return pd.read_parquet(f) if f.exists() else None


def _heat_data(df, key, order, label, fields, weight="FGA"):
    """Rows per team and side from a long table (TEAM, SIDE, key, fields...); league rows weighted by attempts."""
    teams = sorted(df["TEAM"].unique(), key=team_name)
    out = {"order": order, "label": label, "teams": [], "lg": {}}
    for side in ("offense", "defense"):
        x = df[df["SIDE"] == side]
        lg = {}
        for k in order:
            y = x[x[key] == k]
            if len(y):
                lg[k] = [round(float(np.average(y[f], weights=y[weight])), 4) if f != "SHARE" else round(float(y[f].mean()), 4) for f in fields]
        out["lg"][side[0]] = lg
    for t in teams:
        row = {"t": team_name(t), "h": team_file(t)}
        for side in ("offense", "defense"):
            x = df[(df["SIDE"] == side) & (df["TEAM"] == t)].set_index(key)
            row[side[0]] = {k: [round(float(x.at[k, f]), 4) for f in fields] for k in order if k in x.index}
        out["teams"].append(row)
    return out


def _shots_lead(z, c):
    o = z[z["SIDE"] == "offense"]
    three = o[o["ZONE"].isin(["Corner 3", "Above-break 3"])].groupby("TEAM")["SHARE"].sum().sort_values(ascending=False)
    rim_d = z[(z["SIDE"] == "defense") & (z["ZONE"] == "Rim")].sort_values("SHARE").iloc[0]
    wo = c[(c["SIDE"] == "defense") & (c["CONTEST"] == "Wide open (6+ ft)")].sort_values("SHARE", ascending=False).iloc[0]
    h = f"The {team_name(three.index[0])} take the most threes"
    sub = (f"{three.iloc[0] * 100:.0f}% of their shots, against {three.mean() * 100:.0f}% for the average team. The {team_name(rim_d['TEAM'])} "
           f"let opponents get to the rim least ({rim_d['SHARE'] * 100:.0f}% of shots); the {team_name(wo['TEAM'])} give up the most wide-open looks "
           f"({wo['SHARE'] * 100:.0f}%).")
    return h, sub


def shots_page(d):
    """Every team's shot profile, offense and defense: where the shots come from and how open they are."""
    z, c = _team_table("zones"), _team_table("contest")
    if z is None or c is None:
        return None
    z = z[z["ZONE"].isin(ZONES)]
    c = c[c["CONTEST"].isin(CONTESTS)]
    zones = heat_card("Where the shots come from", "Share of shots from each spot, and how often they go in, from NBA.com’s shot tracking",
                      _heat_data(z, "ZONE", ZONES, ZONE_LABEL, ["SHARE", "FG_PCT", "PPS"]),
                      [{"name": "Share of shots", "i": 0, "kind": "freq", "fmt": "pct",
                        "note": {"o": "Share of its own shots from each spot. Darker blue: more often.", "d": "Share of opponents’ shots from each spot. Darker blue: more often."}},
                       {"name": "FG%", "i": 1, "kind": "perf", "fmt": "pct",
                        "note": {"o": "How often its shots go in. Green: better than most teams; red: worse.", "d": "How often opponents’ shots go in. Green: lower than most teams; red: higher."}},
                       {"name": "Points per shot", "i": 2, "kind": "perf", "fmt": "f2",
                        "note": {"o": "Points per shot from each spot (threes count three). Green: better than most teams.", "d": "Points per shot allowed. Green: fewer than most teams."}}],
                      "Rim: within about 4 feet of the basket (the restricted area). Paint, not rim: the rest of the lane. Mid-range: other twos. "
                      "Corner three: the short threes along the baseline. Free throws aren’t shots here.")
    open_ = heat_card("How open the shots are", "Share of shots by the nearest defender’s distance, and the effective FG% on them",
                      _heat_data(c, "CONTEST", CONTESTS, CONTEST_LABEL, ["SHARE", "EFG_PCT"]),
                      [{"name": "Share of shots", "i": 0, "kind": "freq", "fmt": "pct",
                        "note": {"o": "Share of its own shots at each distance. Darker blue: more often.", "d": "Share of opponents’ shots at each distance. Darker blue: more often."}},
                       {"name": "Effective FG%", "i": 1, "kind": "perf", "fmt": "pct",
                        "note": {"o": "Effective FG% (a three counts 1.5 makes). Green: better than most teams.", "d": "Effective FG% allowed. Green: lower than most teams."}}],
                      "Distance from the shooter to the closest defender when the shot goes up, from NBA.com’s player tracking. "
                      "Most wide-open shots are threes and most very tight ones are near the rim, so the two views go together.")
    h, sub = _shots_lead(z, c)
    body = zones + open_ + HEAT_CSS + HEAT_JS
    return _page_shell(d, "shots", f"NBA Team Shot Profiles {SEASON}: Offense and Defense", h, sub, "shots.html",
                       "Shot profile", h, sub, body, "Shot locations and defender distance from NBA.com.")


SW_MIN_SHARE = 0.05          # a play type must be at least this share of a team's plays (or its opponents') to count
SW_ZONE_SHARE = 0.08         # a shot zone, of its shots
SW_SHOW = 4
PT_DEF = {"Spot up": "Defending spot-ups", "Transition": "Transition defense", "P&R handler": "Defending the P&R ball handler",
          "Cut": "Defending cuts", "Isolation": "Defending isolations", "P&R roll man": "Defending the roll man",
          "Putback": "Defending putbacks", "Handoff": "Defending handoffs", "Off screen": "Defending off-screen plays", "Post up": "Defending post-ups"}
PT_OFF = {"Spot up": "Spot-up offense", "Transition": "Transition offense", "P&R handler": "P&R ball-handler offense", "Cut": "Cutting",
          "Isolation": "Isolation offense", "P&R roll man": "Roll-man offense", "Putback": "Putbacks", "Handoff": "Handoff offense",
          "Off screen": "Off-screen offense", "Post up": "Post-up offense"}
ZONE_OFF = {"Rim": "Finishing at the rim", "Paint (non-rim)": "Paint shots away from the rim", "Mid-range": "Mid-range shooting",
            "Corner 3": "Corner threes", "Above-break 3": "Above-the-break threes"}
ZONE_DEF = {"Rim": "Rim defense", "Paint (non-rim)": "Defending paint shots away from the rim", "Mid-range": "Defending mid-range shots",
            "Corner 3": "Defending corner threes", "Above-break 3": "Defending above-the-break threes"}
_SW = []


def _sw_items():
    """Every team's ranked items, built once: [(team, group, label, value text, rank 1 = best, link)]."""
    if _SW:
        return _SW[0]
    items = []
    rk = lambda ser, best_high: ser.rank(ascending=not best_high, method="min").astype(int)
    pt = _team_play_types()
    if pt is not None:
        for side, names, high in (("offense", PT_OFF, True), ("defense", PT_DEF, False)):
            for k in PT_ORDER:
                x = pt[(pt["SIDE"] == side) & (pt["PLAY_TYPE"] == k)].set_index("TEAM")
                if len(x) < 20:
                    continue
                r = rk(x["PPP"], high)
                for t in x.index:
                    if x.at[t, "POSS_PCT"] >= SW_MIN_SHARE:
                        items.append((t, "pt_" + side[0], names[k], f'{x.at[t, "PPP"]:.2f} points a play' + ("" if high else " allowed"),
                                      int(r[t]), "play-types.html"))
    z = _team_table("zones")
    if z is not None:
        for side, names, high in (("offense", ZONE_OFF, True), ("defense", ZONE_DEF, False)):
            for k in ZONES:
                x = z[(z["SIDE"] == side) & (z["ZONE"] == k)].set_index("TEAM")
                if len(x) < 20:
                    continue
                r = rk(x["FG_PCT"], high)
                for t in x.index:
                    if x.at[t, "SHARE"] >= SW_ZONE_SHARE:
                        items.append((t, "zone_" + side[0], names[k], f'{x.at[t, "FG_PCT"] * 100:.1f}%' + ("" if high else " allowed"),
                                      int(r[t]), "shots.html"))
    c = _team_table("contest")
    if c is not None:
        x = c[(c["SIDE"] == "defense") & (c["CONTEST"] == "Wide open (6+ ft)")].set_index("TEAM")
        if len(x) >= 20:
            r = rk(x["SHARE"], False)
            for t in x.index:
                items.append((t, "open", "Limiting wide-open shots", f'{x.at[t, "SHARE"] * 100:.0f}% of opponents’ shots wide open', int(r[t]), "shots.html"))
    tt = _team_table("teams")
    if tt is not None:
        tt = tt.set_index("TEAM")
        ftr = tt["FTA"] / tt["FGA"]
        for col, ser, label, fmt, high in (("EFG", tt["EFG_PCT"], "Shooting (effective FG%)", lambda v: f"{v * 100:.1f}%", True),
                                           ("TOV", tt["TM_TOV_PCT"], "Taking care of the ball", lambda v: f"{v * 100:.1f}% of plays end in a turnover", False),
                                           ("OREB", tt["OREB_PCT"], "Offensive rebounding", lambda v: f"{v * 100:.1f}% of its misses", True),
                                           ("DREB", tt["DREB_PCT"], "Defensive rebounding", lambda v: f"{v * 100:.1f}% of opponents’ misses", True),
                                           ("FTR", ftr, "Getting to the line", lambda v: f"{v * 100:.0f} free throws per 100 shots", True)):
            r = rk(ser, high)
            for t in tt.index:
                items.append((t, "factor", label, fmt(float(ser[t])), int(r[t]), "standings.html"))
    _SW.append(items)
    return items


def strengths_card(t):
    """A team page's card: its overall offense and defense ranks, then its best and worst things across play types,
    shot locations, open shots and the four factors (at most two from any one kind, so one strength isn't listed four ways)."""
    items = [x for x in _sw_items() if x[0] == t]
    if not items:
        return ""
    suf = lambda n: f"{n}{'th' if 11 <= n % 100 <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"

    def pick(rows, ok_first, ok_then):
        out, per = [], {}
        for pool in (ok_first, ok_then):
            for x in rows:
                if len(out) >= SW_SHOW:
                    break
                if x in out or not pool(x[4]) or per.get(x[1], 0) >= 2:
                    continue
                out.append(x)
                per[x[1]] = per.get(x[1], 0) + 1
        return out
    best = pick(sorted(items, key=lambda x: x[4]), lambda r: r <= 5, lambda r: r <= 8)
    worst = pick(sorted(items, key=lambda x: -x[4]), lambda r: r >= 26, lambda r: r >= 23)

    def col(title, rows, up):
        arrow = f'<span style="color: {"#34D399" if up else "#F6AD55"}">{"▲" if up else "▼"}</span>'
        if not rows:
            return (f'<div style="flex: 1 1 300px; min-width: 0"><div class="sub" style="text-transform: uppercase; letter-spacing: 0.1em">{title}</div>'
                    f'<p style="color: {MUTED}; font-size: 14px">Nothing near the {"top" if up else "bottom"} of the league.</p></div>')
        lis = "".join(f'<li style="display: flex; gap: 10px; align-items: baseline; padding: 9px 0; border-top: 1px solid {LINE}">{arrow}'
                      f'<span style="flex: 1; min-width: 0"><a href="{h}" style="color: {INK}">{e(lab)}</a>'
                      f'<span style="display: block; font-size: 13px; color: {MUTED}">{e(val)}</span></span>'
                      f'<span class="num" style="color: {INK}">{suf(r)}</span></li>' for _, _, lab, val, r, h in rows)
        return (f'<div style="flex: 1 1 300px; min-width: 0"><div class="sub" style="text-transform: uppercase; letter-spacing: 0.1em; padding-bottom: 6px">{title}</div>'
                f'<ul style="margin: 0; padding: 0; list-style: none">{lis}</ul></div>')
    tt = _team_table("teams")
    line = ""
    if tt is not None and t in set(tt["TEAM"]):
        x = tt.set_index("TEAM")
        o = int(x["OFF_RATING"].rank(ascending=False, method="min")[t])
        dfn = int(x["DEF_RATING"].rank(ascending=True, method="min")[t])
        n = int(x["NET_RATING"].rank(ascending=False, method="min")[t])
        line = (f'<p style="margin: 0; font-size: 15px; color: {MUTED}">Offense <span style="color: {INK}">{suf(o)}</span>, defense '
                f'<span style="color: {INK}">{suf(dfn)}</span> in points per 100 possessions; <span style="color: {INK}">{suf(n)}</span> in net rating.</p>')
    return (f'<section class="card">{section_head("Strengths and weaknesses", "Where it ranks among the 30 teams this season: play types, shot locations, open shots and the four factors. Rare plays and spots it barely uses are left out")}'
            f'{line}<div style="display: flex; flex-wrap: wrap; gap: 16px 48px">{col("Best at", best, True)}{col("Worst at", worst, False)}</div>'
            f'<p class="foot">Every team side by side: <a href="play-types.html" style="text-decoration: underline">play types</a> and '
            f'<a href="shots.html" style="text-decoration: underline">shot profile</a>.</p></section>')


def ball_screen_card(t):
    """A team page's card: its coverage mix on ball screens against the league's, each big's own mix, points allowed."""
    got = _ball_screens()
    if not got or t not in got[0].index:
        return ""
    tm, bigs, off = got
    import ball_screens as BS
    r = tm.loc[t]
    league = tm[BS.GROUP_ORDER].mean()

    bar = bs_bar

    grid = "grid-template-columns: minmax(96px, 190px) minmax(0, 1fr) 46px"
    row = lambda who, shares, ppp, strong=False: (
        f'<div class="trow body tbs" style="{grid}; align-items: center"><span class="who" style="{"font-weight: 600" if strong else f"color: {MUTED}"}">{who}</span>'
        f'{bar(shares)}<span class="num r" style="color: {INK if strong else MUTED}">{"" if ppp is None else f"{ppp:.2f}"}</span></div>')
    head = (f'<div class="trow thead tbs" style="{grid}"><span>Who</span><span class="bsh">Coverage, share of ball screens</span>'
            f'<span class="r" title="Points per possession allowed on these ball screens">PPP</span></div>')
    rows = row(e(team_name(t)), r, r["PPP"], True) + row("League average", league, float(tm["PPP"].mean()))
    mine = bigs[bigs["TEAM"] == t].head(4)
    for b in mine.itertuples():
        rows += row(f'{plink(show(b.NAME))} <span class="sub">{int(b.SCREENS)}</span>', b._asdict(), b.PPP)
    legend = "".join(f'<span><span class="key" style="background: {BS_COLORS[g]}"></span>{e(BS_NAMES[g])}</span>' for g in BS.GROUP_ORDER)
    rk = lambda g: ordinal(int(r[g + "_RANK"]))[0]
    sent = (f"The {team_name(t)} drop on {r['Drop']:.0f}% of ball screens ({rk('Drop')} most of 30), switch on {r['Switch']:.0f}% "
            f"({rk('Switch')}) and blitz on {r['Blitz']:.0f}% ({rk('Blitz')}). They allow {r['PPP']:.2f} points per possession "
            f"on them, {ordinal(int(r['PPP_RANK']))[0]} fewest.")
    # zone: NBA.com's zone-defense tags. Most teams play it on 1% of possessions or less, so points allowed in zone
    # only show with ZONE_MIN possessions (Charlotte's 1.29 was on 14 in Dec 2026). NBA.com's own PPP ranks run
    # most-allowed first; ours here are by share. Its possessions differ from ours, so PPP is only compared inside it.
    try:
        zf = pd.read_parquet(ROOT / "data" / "inside_the_game" / f"zone_defense_{SEASON}_regular_season.parquet").set_index("TEAM_ABBREVIATION")
        z = zf.loc[t]
        zr = int((zf["PCT_POSS_ZONE"] > z["PCT_POSS_ZONE"]).sum()) + 1
        zp = z["PCT_POSS_ZONE"] * 100
        if zr <= 10:
            sent += f" They play zone on {zp:.1f}% of possessions ({'the most' if zr == 1 else ordinal(zr)[0] + ' most'})"
            sent += (f", allowing {z['PTS_PER_POSS_ZONE']:.2f} points per possession in it and {z['PTS_PER_POSS_NO_ZONE']:.2f} "
                     f"otherwise, by NBA.com's count." if z["POSS_ZONE"] >= ZONE_MIN else ".")
        elif zr >= 21:
            sent += f" They almost never play zone ({zp:.1f}% of possessions)."
        else:
            sent += f" They play some zone ({zp:.1f}% of possessions, {ordinal(zr)[0]} most)."
    except Exception:
        pass
    # running them: the team's most-used pairs and what its screeners do
    run = ""
    if off is not None:
        to = BS.team_offense(off)
        if t in to.index:
            o = to.loc[t]
            pairs = BS.top_pairs(off, t)
            ork = lambda c: ordinal(int(o[c + "_RANK"]))[0]
            osent = (f"They run {o['SCREENS_G']:.0f} ball screens a game ({ork('SCREENS')} most) and score {o['PPP']:.2f} points "
                     f"per possession with them ({ork('PPP')} best). Their screeners roll {o['SC_ROLL']:.0f}% of the time, pop "
                     f"{o['SC_POP']:.0f}% ({ork('SC_POP')} most) and slip {o['SC_SLIP']:.0f}%.")
            lo = to[BS.ACTIONS].mean()
            obar = lambda sh: bar(sh, BS.ACTIONS, ACT_COLORS, BS.ACTION_NAMES)
            orow = lambda who, sh, ppp, strong=False: (
                f'<div class="trow body tbs" style="{grid}; align-items: center"><span class="who" style="{"font-weight: 600" if strong else f"color: {MUTED}"}">{who}</span>'
                f'{obar(sh)}<span class="num r" style="color: {INK if strong else MUTED}">{"" if ppp is None else f"{ppp:.2f}"}</span></div>')
            orows = orow(e(team_name(t)), o, o["PPP"], True) + orow("League average", lo, float(to["PPP"].mean()))
            for q in pairs.itertuples():
                who = (f'<span title="{e(show(q.HANDLER))} and {e(show(q.SCREENER))}">{e(last_name(show(q.HANDLER)))} '
                       f'<span style="color: {DIM}">+</span> {e(last_name(show(q.SCREENER)))}</span> '
                       f'<span class="sub" title="Ball screens a game they played together">{q.SCREENS_G:.1f}/g</span>')
                orows += orow(who, q._asdict(), q.PPP)
            ohead = (f'<div class="trow thead tbs" style="{grid}"><span>Who</span><span class="bsh">What the screener did</span>'
                     f'<span class="r" title="Points per possession scored with these ball screens">PPP</span></div>')
            olegend = "".join(f'<span><span class="key" style="background: {ACT_COLORS[c]}"></span>{BS.ACTION_NAMES[c]}</span>' for c in BS.ACTIONS)
            run = (f'<h3 style="margin: 10px 0 0; font-size: 15px">Running them</h3>'
                   f'<p style="margin: 0; font-size: 15px; color: {INK}; max-width: 720px">{e(osent)}</p>'
                   f'<div class="legend" style="display: flex; flex-wrap: wrap; gap: 6px 14px; font-size: 12px; color: {MUTED}">{olegend}</div>'
                   f'<div class="tbl">{ohead}{orows}</div>'
                   f'<p class="foot">Its four most-used ball handler and screener pairs; the small number is ball screens a game they '
                   f'played together. In NBA.com’s words: roll, the screener moved toward the basket after the screen (short rolls '
                   f'included); pop, moved away toward the three-point line; slip, cut to the basket instead of stopping to set it; '
                   f'ghost, came as if to set it, then left for the three-point line. PPP: points per possession with at least one ball screen.</p>')
    return (f'<section class="card">{section_head("Ball screens", "How it guards them and how it runs them, from NBA.com’s tracking tags this season (dribble handoffs count)")}'
            f'<h3 style="margin: 0; font-size: 15px">Guarding them</h3>'
            f'<p style="margin: 0; font-size: 15px; color: {INK}; max-width: 720px">{e(sent)}</p>'
            f'<div class="legend" style="display: flex; flex-wrap: wrap; gap: 6px 14px; font-size: 12px; color: {MUTED}">{legend}</div>'
            f'<div class="tbl">{head}{rows}</div>'
            f'<p class="foot">What the screener’s defender did, in NBA.com’s words: drop, sat back toward the basket; switch, '
            f'took the ball handler; blitz, left the screener to trap the ball handler above the screen; up to touch, up close at '
            f'the level of the screen; show, stepped up toward the ball handler, then recovered; contain, stayed between the ball '
            f'handler and the screener. Each big’s row is the screens he defended here; the small number is how many. '
            f'PPP: points allowed per possession with at least one ball screen. <a href="ball-screens.html" style="text-decoration: underline">Every team, side by side</a>.</p>{run}</section>')


LATELY_DAYS = 14
_LATELY = None


def _lately():
    """{team: dict(lift, hot, cold, lo, hi)} over the last LATELY_DAYS days of games, from the play-by-play
    (pipeline/player_games.py). lift: the most win probability added. hot / cold: the biggest change against his own
    season before the window, per game he played (a return from injury isn't a change), in the one stat that moved most."""
    global _LATELY
    if _LATELY is not None:
        return _LATELY
    _LATELY = {}
    try:
        import player_games as PG
        import ask_data
        x = PG.build(SEASON)
        log = ask_data._log()                    # the official box score over the play-by-play's, which loses some assists (Jokić, teammates who share a name)
        if log is not None:
            on = ["GAME_ID", "PLAYER_ID"]
            box = [c for c in PG.COLS if c in log.columns]
            x = x.assign(GAME_ID=x["GAME_ID"].astype(str), PLAYER_ID=x["PLAYER_ID"].astype("int64"))
            off = log.assign(PLAYER_ID=log["PLAYER_ID"].astype("int64")).drop_duplicates(on).set_index(on)[box].astype(float)
            x = x.set_index(on)
            x.update(off)
            x = x.reset_index()
        df = pd.read_parquet(ROOT / "data" / "df_master_current.parquet")
        full = df[df["SEASON"] == SEASON].assign(PLAYER_ID=lambda z: pd.to_numeric(z["PLAYER_ID"], errors="coerce")).dropna(subset=["PLAYER_ID"]).drop_duplicates("PLAYER_ID", keep="last").set_index("PLAYER_ID")["PLAYER_NAME"]
    except Exception as ex:
        print(f"⚠️ lately left out ({type(ex).__name__}: {ex})")
        return _LATELY
    x = x.assign(DATE=pd.to_datetime(x["DATE"]), NAME=x["PLAYER_ID"].map(full))
    x = x[x["NAME"].notna()]
    hi = x["DATE"].max()
    lo = hi - pd.Timedelta(days=LATELY_DAYS - 1)
    now, before = x[x["DATE"] >= lo], x[x["DATE"] < lo]
    SCALE = {"PTS": 5.0, "REB": 3.0, "AST": 2.5, "TS": 0.07}
    LAB = {"PTS": "points", "REB": "rebounds", "AST": "assists", "TS": "true shooting"}

    def per(g):
        n = len(g)
        s = g[["PTS", "REB", "AST", "FGA", "FTA", "WPA"]].sum()
        ts = s.PTS / (2 * (s.FGA + 0.44 * s.FTA)) if s.FGA + s.FTA > 0 else np.nan
        return dict(G=n, PTS=s.PTS / n, REB=s.REB / n, AST=s.AST / n, FGA=s.FGA / n, TS=ts, WPA=s.WPA, TEAM=g["TEAM"].iloc[-1], NAME=g["NAME"].iloc[-1])

    a = pd.DataFrame({pid: per(g) for pid, g in now.groupby("PLAYER_ID")}).T
    b = pd.DataFrame({pid: per(g) for pid, g in before.groupby("PLAYER_ID")}).T
    for t, grp in a.groupby("TEAM"):
        out = dict(lo=lo, hi=hi)
        top = grp.sort_values("WPA", ascending=False).iloc[0]
        out["lift"] = dict(name=top.NAME, wpa=float(top.WPA), g=int(top.G), pts=float(top.PTS), reb=float(top.REB), ast=float(top.AST))
        moves = []
        for pid, r in grp.iterrows():
            if r.G < 3 or pid not in b.index or b.at[pid, "G"] < 6 or b.at[pid, "PTS"] + b.at[pid, "REB"] + b.at[pid, "AST"] < 8:
                continue
            for k, sc in SCALE.items():
                if k == "TS" and (r.FGA < 8 or b.at[pid, "FGA"] < 8):
                    continue
                if pd.isna(r[k]) or pd.isna(b.at[pid, k]):
                    continue
                moves.append(((float(r[k]) - float(b.at[pid, k])) / sc, r.NAME, k, float(r[k]), float(b.at[pid, k]), int(r.G)))
        if moves:
            up, dn = max(moves), min(moves)
            fmt = lambda k, v: f"{v * 100:.0f}%" if k == "TS" else f"{v:.1f}"
            mk = lambda m: dict(name=m[1], stat=LAB[m[2]], now=fmt(m[2], m[3]), was=fmt(m[2], m[4]), g=m[5])
            nolift = [m for m in moves if m[1] != top.NAME]             # the lift is named already: a second name is more to read
            if nolift:
                up = max(nolift)
            if up[0] >= 0.6:
                out["hot"] = mk(up)
            if dn[0] <= -0.6 and dn[1] != (up[1] if up[0] >= 0.6 else None):
                out["cold"] = mk(dn)
        _LATELY[t] = out
    return _LATELY


def lately_card(t):
    """A team's last two weeks: who lifted it most, and who's hotter or colder than his own season."""
    L = _lately().get(t)
    if not L:
        return ""
    span = f"{day(L['lo'])} to {day(L['hi'])}"
    lf = L["lift"]
    rows = [f'<p style="font-size: 15px; line-height: 1.55; color: {MUTED}; margin: 0"><b style="color: {INK}">Biggest lift:</b> '
            f'{plink(lf["name"], "color: " + INK)}: his plays added the most win probability on the team, '
            f'{lf["pts"]:.1f} pts, {lf["reb"]:.1f} reb and {lf["ast"]:.1f} ast a game in {lf["g"]} game{"s" if lf["g"] != 1 else ""}.</p>']
    for k, lab in (("hot", "Heating up"), ("cold", "Cooling off")):
        m = L.get(k)
        if m:
            rows.append(f'<p style="font-size: 15px; line-height: 1.55; color: {MUTED}; margin: 0"><b style="color: {INK}">{lab}:</b> '
                        f'{plink(m["name"], "color: " + INK)}: <span class="num" style="color: {INK}">{m["now"]}</span> {m["stat"]}'
                        f'{"" if m["stat"] == "true shooting" else " a game"} in his last {m["g"]} games, from {m["was"]} before {day(L["lo"])}.</p>')
    sub = (f"{span}. Win probability added: the change in the team's chance to win on each of his plays, from our model "
           f"(it credits the shooter, rebounder or ball handler, so it sees offense better than defense). Hot and cold "
           f"compare his games in these two weeks with his games before them this season, in whichever of points, rebounds, assists "
           f"and true shooting moved most (games missed don't count)")
    return '<section class="card" style="gap: 10px">' + section_head("Lately", sub) + "".join(rows) + "</section>"


DEFENDING_CHAMP = "NYK"          # 2025-26 champions (user, Dec 26, 2026)
CHAMP_SVG = '<svg width="24" height="28" viewBox="0 0 24 28" role="img" aria-label="Defending champions" style="display: inline-block; vertical-align: -2px; margin-left: 12px"><title>Defending champions: they keep the trophy until they’re eliminated</title><circle cx="12" cy="6" r="4.5" fill="#F2C14E"/><path d="M6.5 11.5h11l-2 9h-7z" fill="#F2C14E"/><rect x="8" y="21.5" width="8" height="2.5" rx="1" fill="#E0B040"/><rect x="5.5" y="25" width="13" height="3" rx="1" fill="#C99A2E"/></svg>'


def team_page(d, t):
    """One team: projection and today's move, award candidates, roster with contracts, picks held, style change."""
    st = d["standings"].copy()
    _ALL_TEAMS[:] = list(st["TEAM"])
    st["PW"] = np.floor(st["PROJ_W"] + 0.5).astype(int)
    r = st.set_index("TEAM").loc[t]
    c1, c2 = TEAM_COLORS.get(t, (LINE, LINE))
    c1, c2 = _lift(c1), _lift(c2)                    # navy and purple vanish on this background: lighten them
    conf = st[st["CONF"] == r["CONF"]].sort_values(["PROJ_W", "PLAYOFFS"], ascending=False).reset_index(drop=True)
    seed = int(conf.index[conf["TEAM"] == t][0]) + 1
    name = team_name(t)
    pw, pl = int(r["PW"]), 82 - int(r["PW"])
    h = f"The {name} are projected {pw}–{pl}"
    # the defending champions wear a small trophy until they're eliminated (user, Dec 26). Regular season: while their
    # mathematically alive for the play-in. Change DEFENDING_CHAMP each summer; in the playoffs, clear it when they're knocked out.
    # "eliminated" means mathematically: even winning every game left, they can't catch the conference's 10th place
    # (the last play-in spot) as it stands. A simulated 0% isn't enough; ties count as still alive.
    tenth = sorted(st[st["CONF"] == r["CONF"]]["W"].astype(int), reverse=True)[9]
    alive = int(r["W"]) + (82 - int(r["W"]) - int(r["L"])) >= tenth
    trophy = CHAMP_SVG if t == DEFENDING_CHAMP and alive else ""
    sub = (f"{int(r['W'])}–{int(r['L'])} now, {ordinal(seed)[0]} in the {r['CONF']} by projected record "
           f"(range {int(r['LOW_80'])}–{int(r['HIGH_80'])} wins). {pct(r['PLAYOFFS'])[0]} to make the playoffs, "
           f"{pct(r['TITLE'])[0]} to win the title.")
    blocks = []

    # today's move
    mv = ((d.get("changes") or {}).get("teams") or {}).get(t)
    if mv and abs(mv["after"] - mv["before"]) >= 0.05:        # a move that rounds to 0.0 says nothing
        dw = mv["after"] - mv["before"]
        blocks.append(f'<section class="card" style="gap: 8px">{section_head("Since yesterday", "Projected wins, and why they moved")}'
                      f'<p style="font-size: 15px; color: {INK}"><span class="num">{mv["before"]:.1f} → {mv["after"]:.1f}</span> wins '
                      f'<span style="color: {MUTED}">({"+" if dw >= 0 else "−"}{abs(dw):.1f}): {e(mv["why"])}</span></p></section>')

    try:
        from cap_fixes import TEAM_NOTES
        if t in TEAM_NOTES:
            blocks.append(f'<section class="card" style="gap: 6px; border-color: #F6AD55">{section_head("League penalty", "")}'
                          f'<p style="font-size: 15px; line-height: 1.55; color: {MUTED}; margin: 0">{e(TEAM_NOTES[t])}</p></section>')
    except Exception:
        pass

    _n = _night()
    if _n and t in _n[1]:
        _g = _n[1][t]
        _when = "Win probability through the game, and the stretch that swung it"
        blocks.append('<section class="card" style="gap: 12px">' + section_head("Last game", _when) + game_card(_g, side=t)
                      + f'<p class="foot"><a href="{night_file(_g["date"])}" style="text-decoration: underline">Every game that night</a> · '
                      f'<a href="latest-games.html" style="text-decoration: underline">Latest games</a></p></section>')

    _lc = lately_card(t)
    if _lc:
        blocks.append(_lc)

    sw = strengths_card(t)
    if sw:
        blocks.append(sw)

    # award candidates (today's snapshot)
    hist = d["hist"]
    now = hist[(hist["DATE"] == hist["DATE"].max()) & (hist["TEAM"] == t) & hist["AWARD"].isin(TEAM_RACES)
               & (hist["CHANCE"] >= TEAM_AWARD_MIN)]
    if len(now):
        rows = ""
        # one row per player even where races spell him differently (the clutch data drops accents: "Luka Doncic")
        import unicodedata
        fold = lambda x: unicodedata.normalize("NFKD", x).encode("ascii", "ignore").decode().lower()
        now = now.assign(K=now["Player"].map(fold))
        best = now.assign(A=now["Player"].map(lambda x: sum(ord(ch) > 127 for ch in x))).sort_values("A", ascending=False)
        now = now.assign(Player=now["K"].map(best.drop_duplicates("K").set_index("K")["Player"]))
        order = now.groupby("Player")["CHANCE"].max().sort_values(ascending=False).index
        for n in order:
            g = now[now["Player"] == n].assign(O=lambda x: x["AWARD"].map(TEAM_RACES.index)).sort_values("O")
            chips = " · ".join(f'{e(CHANGE_RACES[a])}{" (any team)" if a in ("All-NBA", "All-Defensive", "All-Rookie") else ""} <span class="num" style="color: {INK}">{pct(c)[0]}</span>'
                               for a, c in zip(g["AWARD"], g["CHANCE"]))
            rows += (f'<div class="trow body tcand" style="grid-template-columns: minmax(140px, 220px) minmax(0, 1fr)">'
                     f'<span class="who" style="font-weight: 500">{plink(n)}</span><span style="color: {MUTED}; font-size: 13px">{chips}</span></div>')
        blocks.append(f'<section class="card">{section_head("Award candidates", "Each player’s chance in every race where it’s 5% or more, as of today. The awards page has the details")}'
                      f'<div class="tbl">{rows}</div></section>')

    # roster: the projection's roster (after known trades), joined to contracts
    ro = d["roster"]
    ro = ro[ro["TEAM"] == t].sort_values(["MIN_PLAYED", "MPG"] if "MIN_PLAYED" in ro else "MPG", ascending=False, na_position="last")
    tv = d.get("contracts")
    con = tv.drop_duplicates("Player").set_index("Player") if tv is not None else pd.DataFrame()
    cols = "minmax(0, 1fr) 40px 52px 56px 68px 68px 72px 72px 56px"
    head = (f'<div role="row" class="trow thead" style="grid-template-columns: {cols}"><span role="columnheader">Player</span>'
            + "".join(f'<span role="columnheader" class="r">{x}</span>' for x in ("Age", "Min", "Proj. rating", "Paid this season",
                      "Value this season", "Owed, whole deal", "Value, whole deal", "Ends")) + "</div>")
    rnd = lambda v: round(v) if abs(v) >= 9.95 else round(v, 1)          # money()'s precision, so the rows subtract
    blue = lambda v: "#6EA8FF" if v >= 0 else "#F6AD55"

    def money_cells(c, name=None):
        """Paid and value this season, then owed and value over the whole deal (as the contracts page), then Ends."""
        if c is None:
            # not valued: a standard deal too small a sample to project (Bronny James) shows its salary; no salary at all is
            # almost always a two-way deal, which Basketball-Reference's salary list leaves out (Pat Spencer). Muse, Dec 18
            dash = f'<span role="cell" class="num r" style="color: {DIM}">—</span>'
            sal = _season_salaries().get(A.norm_name(name)) if name else None
            if sal:
                tip = ("Not valued: he hasn't played 10+ minutes a game in a season, the cutoff for a player rating, "
                       "so there's nothing to project his worth from")
                return (f'<span role="cell" class="num r" style="color: {MUTED}">{money(sal / 1e6)}</span>'
                        f'<span role="cell" class="num r" style="color: {DIM}; cursor: help" title="{tip}">n/a</span>' + dash * 3)
            tip = "No salary listed: almost always a two-way contract, which Basketball-Reference's salary list leaves out"
            return (f'<span role="cell" class="r" style="color: {DIM}; font-size: 12px; cursor: help" title="{tip}">Two-way</span>' + dash * 4)
        from trade_value import UNPAID
        worth_now = c["WORTH_THIS_M"] if pd.notna(c.get("WORTH_THIS_M")) else c["WORTH_NOW_M"]
        # pay withheld (Porzingis): no cash this season, as the contracts page's $0 owed; the cap hit is in the tooltip
        paid = 0.0 if c.name in UNPAID else c["SALARY_NOW_M"]
        paid_tip = f' title="Pay withheld; his {money(c["SALARY_NOW_M"])} still counts on the cap" style="cursor: help; ' if c.name in UNPAID else ' style="'
        v_now = rnd(worth_now) - rnd(paid)
        v_all = rnd(c["WORTH_FULL_M"] + c["RESIGN_M"]) - rnd(c["OWED_FULL_M"])
        tip_now = f"Worth {money(rnd(worth_now))} this season, paid {money(rnd(paid))}"
        return (f'<span role="cell" class="num r"{paid_tip}color: {MUTED}">{money(paid)}</span>'
                f'<span role="cell" class="num r" style="cursor: help; color: {blue(v_now)}" '
                f'title="{e(tip_now)}">{money(v_now, sign=True)}</span>'
                f'<span role="cell" class="num r" style="color: {MUTED}">{money(c["OWED_FULL_M"])}</span>'
                f'<span role="cell" class="num r" style="font-weight: 600; cursor: help; color: {blue(v_all)}" '
                f'title="{e(value_tip(c["WORTH_FULL_M"] + c["RESIGN_M"], c["OWED_FULL_M"], int(c["YEARS"]), c["RESIGN_M"]))}">{money(v_all, sign=True)}</span>'
                f'<span role="cell" class="num r" style="color: {MUTED}">{c["THROUGH"]}</span>')
    rows = ""
    for x in ro.itertuples():
        c = con.loc[x.NAME] if x.NAME in con.index else None
        val = None if c is None else (round(c["WORTH_FULL_M"] + c["RESIGN_M"]) if abs(c["WORTH_FULL_M"] + c["RESIGN_M"]) >= 9.95 else round(c["WORTH_FULL_M"] + c["RESIGN_M"], 1)) - \
            (round(c["OWED_FULL_M"]) if abs(c["OWED_FULL_M"]) >= 9.95 else round(c["OWED_FULL_M"], 1))
        g = int(getattr(x, "OUT", 0) or 0)
        out = (f' <span class="sub" title="Expected to miss the next {g} game{"s" if g != 1 else ""} (injury report)">'
               f'injured · out {g} more game{"s" if g != 1 else ""}</span>') if g else ""
        rows += (f'<div role="row" class="trow body" style="grid-template-columns: {cols}">'
                 f'<span role="cell" class="who">{plink(x.NAME)}{out}</span>'
                 f'<span role="cell" class="num r" style="color: {MUTED}">{int(c["AGE"]) if c is not None and pd.notna(c["AGE"]) else "—"}</span>'
                 f'<span role="cell" class="num r" style="color: {MUTED}">{"—" if pd.isna(getattr(x, "MIN_PLAYED", np.nan)) else f"{x.MIN_PLAYED:.0f}"}</span>'
                 f'<span role="cell" class="num r">{signed(x.R)}</span>'
                 + money_cells(c, x.NAME) + "</div>")
    from trade_value import NOT_RETURNING
    # under contract with this team (after known trades) but not in this season's minutes: hurt before he played
    # (Moses Moody, Dec 2026), or not yet in a game. The projection counts nothing for them until they play.
    if tv is not None:
        where_now = dict(zip(d["roster"]["NAME"], d["roster"]["TEAM"]))
        here = set(ro["NAME"])
        absent = [n for n, tm in zip(con.index, con["TEAM"]) if where_now.get(n, tm) == t and n not in here]
        for n in absent:
            c = con.loc[n]
            g = int(A.KNOWN_ABSENCES.get(n, 0) or 0)
            note = "stepped away, not expected back" if n in NOT_RETURNING else f"injured · out {g} more game{'s' if g != 1 else ''}" if g else "hasn't played this season"
            val = (round(c["WORTH_FULL_M"] + c["RESIGN_M"]) if abs(c["WORTH_FULL_M"] + c["RESIGN_M"]) >= 9.95 else round(c["WORTH_FULL_M"] + c["RESIGN_M"], 1)) - \
                (round(c["OWED_FULL_M"]) if abs(c["OWED_FULL_M"]) >= 9.95 else round(c["OWED_FULL_M"], 1))
            rows += (f'<div role="row" class="trow body" style="grid-template-columns: {cols}">'
                     f'<span role="cell" class="who">{plink(n)} <span class="sub">{note}</span></span>'
                     f'<span role="cell" class="num r" style="color: {MUTED}">{int(c["AGE"]) if pd.notna(c["AGE"]) else "—"}</span>'
                     f'<span role="cell" class="num r" style="color: {DIM}">—</span><span role="cell" class="num r" style="color: {DIM}">—</span>'
                     + money_cells(c) + "</div>")
    tot = None
    if tv is not None:
        tvt = tv.assign(V=tv["WORTH_FULL_M"] + tv["RESIGN_M"] - tv["OWED_FULL_M"])
        where = dict(zip(d["roster"]["NAME"], d["roster"]["TEAM"]))
        tvt["T"] = [where.get(n, tm) for n, tm in zip(tvt["Player"], tvt["TEAM"])]
        sums = tvt.groupby("T")["V"].sum().sort_values(ascending=False)
        if t in sums.index:
            tot = f"Contracts add up to {money(sums[t], sign=True)}, {ordinal(list(sums.index).index(t) + 1)[0]} of 30."
    blocks.append(f'<section class="card">{section_head("Roster", "By minutes per game, then anyone under contract who hasn’t played yet. Proj. rating: what the projected standings expect from here, so it differs from the rating on his own page, which is this season so far; 0 is average, and five players at +2 make a team about 10 points a game better. Value: what he’s projected to be worth minus what he’s paid, this season and over the whole deal (worth over the rest of his contract minus what he’s owed, as on the contracts page)")}'
                  f'<div role="table" class="tbl tteam" aria-label="{e(name)} roster">{head}{rows}</div>'
                  + f'<p class="foot">Worth includes the edge of holding his rights when the deal ends, and an option year counts only if '
                  f'we expect it to be used; hover over Years and Value for each player’s. A dash means there’s nothing to show: no age listed, '
                  f'no games yet, or a two-way deal, which isn’t valued. n/a: too few minutes this season to rate him, so his deal isn’t valued yet (often a rookie or a minimum deal).'
                  + (f' {e(tot)} <a href="contracts.html" style="text-decoration: underline">Every contract</a>.' if tot else "") + '</p></section>')

    import roster_stats as RS                       # the roster's numbers in tabs, with league percentiles (Dec 29)
    rs = RS.card(sys.modules[__name__], d, t)
    if rs:
        blocks.append(rs)

    if d.get("lineups") is not None:
        import lineup_cards as LC
        blocks.append(LC.team_card(sys.modules[__name__], d["lineups"], t))

    bs = ball_screen_card(t)
    if bs:
        blocks.append(bs)

    # picks
    pk = ((d.get("trade") or {}).get("picks") or {}).get(t) or []
    if pk:
        w = PICK_MARKET_WEIGHT
        rows = "".join(f'<div class="trow body" style="grid-template-columns: minmax(0, 1fr) 90px 90px"><span class="who">{e(k[0])}</span>'
                       f'<span class="num r">{money(k[1] * w) if k[1] * w >= 0.05 else "<$0.1M"}</span><span class="num r" style="color: {MUTED}">{money(k[1])}</span></div>' for k in pk)
        head = (f'<div class="trow thead" style="grid-template-columns: minmax(0, 1fr) 90px 90px"><span>Pick</span>'
                f'<span class="r">As traded</span><span class="r">Model</span></div>')
        blocks.append(f'<section class="card">{section_head("Draft picks it holds", "Its own and others’, by year. “Model” is what the pick is projected to produce: the player it’s expected to become. “As traded” scales that by how cheaply picks have moved in past trades, about 8 cents on the dollar (a rough fit, anywhere from about 0 to 19 cents), which is why a first can read as little as $1–2M")}'
                      f'<div class="tbl">{head}{rows}</div>'
                      f'<p class="foot"><a href="trade.html?a={t}" style="text-decoration: underline">Build a trade with the {e(name)}</a>.</p></section>')

    # style
    sty = d.get("style")
    if sty is not None and t in sty.index:
        lab = sty.attrs.get("labels", {})
        z = sty.loc[t].drop(["CHANGE", "BIGGEST"]).dropna().astype(float)
        top = z.reindex(z.abs().sort_values(ascending=False).index[:5])
        rank = list(sty.index).index(t) + 1
        items = "".join(f'<div class="barline"><span>{e(lab.get(k, k).replace(" (lower is better)", "")[0].upper() + lab.get(k, k).replace(" (lower is better)", "")[1:])}</span>'
                        f'<span class="num" style="color: {INK}">{"▲" if v > 0 else "▼"} {abs(v):.1f}</span></div>' for k, v in top.items())
        blocks.append(f'<section class="card">{section_head("How its style changed", f"Since last season, in standard deviations against the league. {ordinal(rank)[0]} of 30 in how much it changed overall")}'
                      f'<div style="display: flex; flex-direction: column; gap: 8px; max-width: 520px">{items}</div></section>')

    # jump links: long team pages bury their lower cards, so a row up top links to each one (Since yesterday is
    # right under it and left out). Titles come from each card's h2, so a renamed card keeps working.
    JUMP = {"Last game": "Last game", "Lately": "Lately", "Strengths and weaknesses": "Strengths", "Award candidates": "Awards", "Roster": "Roster", "Roster stats": "Stats", "Lineups": "Lineups", "Ball screens": "Ball screens",
            "Draft picks it holds": "Picks", "How its style changed": "Style"}
    links = []
    for k, b in enumerate(blocks):
        m = re.search(r"<h2>(?:<span[^>]*></span>)?([^<]+)</h2>", b)
        lab = JUMP.get(html.unescape(m.group(1))) if m else None
        if lab and b.startswith("<section"):
            sid = "s-" + re.sub(r"[^a-z]+", "-", lab.lower()).strip("-")
            blocks[k] = f'<section id="{sid}"' + b[len("<section"):]
            links.append(f'<a href="#{sid}">{e(lab)}</a>')
    jumps = (f'<div class="jumps" role="navigation" aria-label="On this page"><span style="color: {DIM}">On this page</span>{"".join(links)}</div>'
             if len(links) >= 3 else "")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
{share_meta(h, sub, team_file(t), eyebrow=f"{name} · {SEASON}", card={"colors": [c1, c2], "tiles": [["Record now", f"{int(r['W'])}–{int(r['L'])}", None], ["Projected", f"{pw}–{pl}", None], ["Playoffs", pct(r['PLAYOFFS'])[0], None], ["Title", pct(r['TITLE'])[0], None]]})}
<title>{e(name)} Projected Record, Stats &amp; Roster {SEASON} · Nothing But Numbers</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&amp;family=JetBrains+Mono:wght@500&amp;display=swap" rel="stylesheet">
<style>{CSS}
.hero::before{{background:radial-gradient(closest-side at 30% 48%,{_rgba(c1, 0.20)},transparent),radial-gradient(closest-side at 64% 40%,{_rgba(c2, 0.26)},transparent)}}
.jumps{{display:flex;flex-wrap:wrap;gap:8px 18px;align-items:center;font-size:14px}}.jumps a{{color:{MUTED};text-decoration:underline;text-underline-offset:3px;text-decoration-color:{LINE}}}.jumps a:hover{{color:{INK}}}
section[id^="s-"]{{scroll-margin-top:80px}}
@media (max-width:600px){{.tcand{{grid-template-columns:1fr !important;gap:2px !important}}
.tteam .trow{{grid-template-columns:minmax(0,1fr) 48px 62px 62px !important}}
.tteam .trow>:nth-child(2),.tteam .trow>:nth-child(3),.tteam .trow>:nth-child(5),.tteam .trow>:nth-child(7),.tteam .trow>:nth-child(9){{display:none}}
.tbs{{grid-template-columns:minmax(0,1fr) 46px !important;row-gap:6px !important}}.tbs .bsbar{{grid-column:1/-1;grid-row:2}}.tbs .bsh{{display:none}}}}</style>
</head>
<body>
<div class="page"><div style="height: 6px; margin: -40px -24px 0; background: {c1}"></div><div style="height: 6px; margin: 0 -24px 30px; background: {c2}"></div><div class="wrap">
{nav("teams")}
<header class="hero" style="display: flex; flex-direction: column; gap: 14px">
<div style="font-size: 12px; letter-spacing: 0.12em; text-transform: uppercase; color: {DIM}"><a href="standings.html" style="color: {DIM}">Teams</a> · <span style="display: inline-block; width: 10px; height: 10px; border-radius: 2px; background: linear-gradient(135deg, {c1} 55%, {c2} 55%); margin-right: 6px; vertical-align: -1px"></span>{e(name)} · {SEASON} · games through {day(d['today'])}</div>
<h1>{e(h)}{trophy}</h1>
<p style="margin: 0; font-size: 19px; line-height: 1.5; max-width: 720px; color: {MUTED}">{e(sub)}</p>
<div style="display: flex; gap: 14px; align-items: center; flex-wrap: wrap">{follow_button(t)}{share_button()}{team_jump(t, "Another team")}</div>
</header>
{jumps}
{"".join(blocks)}
<footer style="font-size: 12px; color: {DIM}; line-height: 1.6; border-top: 1px solid {LINE}; padding-top: 20px">
Games and stats from NBA.com; injuries from Basketball-Reference's injury report; contracts from public contract data.
Games through {day(d['today'])}.</footer>
</div></div>
</body>
</html>
"""


PLAYERS_MIN_GP_SHARE = 0.5   # half of his own team's games so far, so a hot week can't top it and teams that have played
                              # fewer games aren't penalized (league-wide max cut Curry at 12 of the Warriors' 23)


BOX = ["PTS", "REB", "AST", "STL", "BLK", "TOV", "FGM", "FGA", "FG_PCT", "FG3M", "FG3A", "FG3_PCT", "FTM", "FTA", "FT_PCT",
       "TS_PCT", "EFG_PCT"]


def with_box(players, master):
    """The players table with this season's per-game box score and shooting from the master, by player id."""
    m = master.reset_index() if isinstance(master.index, pd.MultiIndex) else master
    m = m[(m["SEASON"] == SEASON) & (m["SEASON_TYPE"] == "Regular Season")]
    m = m.sort_values("GP").drop_duplicates("PLAYER_ID", keep="last")[["PLAYER_ID"] + [c for c in BOX if c in m.columns]]
    out = players.copy()
    out["_ID"] = out["PLAYER_ID"].astype(str)
    m = m.assign(_ID=m["PLAYER_ID"].astype(str)).drop(columns="PLAYER_ID")
    return out.merge(m, on="_ID", how="left").drop(columns="_ID")


def span_toggle(on):
    """This season / Last 2 / Last 3 seasons: the player rankings, one pill each."""
    pill = lambda href, txt, k: (f'<a href="{href}" class="pill{" on" if k == on else ""}"' + (' aria-current="page"' if k == on else "")
                                 + f' style="font-size: 13px; border: 1px solid {"#6EA8FF" if k == on else LINE}; border-radius: 999px; padding: 4px 12px; '
                                 f'color: {INK if k == on else MUTED}; background: {"rgba(110,168,255,0.12)" if k == on else "transparent"}">{txt}</a>')
    return (f'<div role="group" aria-label="Seasons" style="display: flex; gap: 6px">{pill("players.html", "This season", "now")}'
            f'{pill("players-2yr.html", "Last 2 seasons", "2yr")}{pill("players-3yr.html", "Last 3 seasons", "3yr")}</div>')


def players3_page(d, k=3):
    """Every player over the last k seasons: rating averaged by minutes, the latest season counting extra by age."""
    t = d.get(f"players{k}")
    word = {2: "two", 3: "three"}[k]
    if t is None or t.empty:
        return None
    seasons = [c for c in t.columns if re.fullmatch(r"\d{4}-\d{2}", str(c))]
    top = t.iloc[0]
    h = f"Over {word} seasons, {show(top['Player'])} rates best"
    sub = (f"The last {len(seasons)} seasons together: each one weighted by minutes played, with the latest counting extra, more so for "
           f"younger players. A steadier read than one season, for anyone having an unusual year.")
    cols = "34px minmax(0, 1fr) " + " ".join(["62px"] * len(seasons)) + " 84px 64px 64px"
    sg = lambda v: "—" if pd.isna(v) else f"{v:+.1f}"
    head = (f'<div role="row" class="trow thead" style="grid-template-columns: {cols}"><span role="columnheader">#</span><span role="columnheader">Player</span>'
            + "".join(f'<span role="columnheader" class="r">{s_[2:4]}-{s_[5:]}</span>' for s_ in seasons)
            + f'<span role="columnheader" class="r" title="The seasons together: rating per 100 possessions, minutes-weighted, latest season extra">{k}-season</span>'
            + '<span role="columnheader" class="r" title="Share of the weight on this season">This yr</span>'
            + f'<span role="columnheader" class="r" title="Wins added over the {word} seasons">Wins</span></div>')
    rows = ""
    for r in t.itertuples():
        nm = show(r.Player)
        gn = int(t.at[r.Index, "GP_NOW"]) if "GP_NOW" in t.columns else 0
        out = (" · not this season" if not gn else f" · {gn} game{'s' if gn != 1 else ''} this season") if pd.isna(t.at[r.Index, seasons[-1]]) else ""
        rows += (f'<div role="row" class="trow" style="grid-template-columns: {cols}"><span class="num" style="color: {DIM}">{r.RANK}</span>'
                 f'<span style="min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap"><a href="{player_href(r.Player, r.TEAM)}" class="tlink" style="color: {INK}">{e(nm)}</a> '
                 f'<span class="sub">{e(r.TEAM)}{out}</span></span>'
                 + "".join(f'<span class="num r" style="color: {MUTED}">{sg(t.at[r.Index, s_])}</span>' for s_ in seasons)
                 + f'<span class="num r" style="color: {INK}; font-weight: 600">{sg(r.RATING)}</span>'
                 + f'<span class="num r" style="color: {MUTED}">{r.WEIGHT_RECENT * 100:.0f}%</span>'
                 + f'<span class="num r" style="color: {MUTED}">{r.WINS:.1f}</span></div>')
    note = (f'<p class="foot" style="max-width: 860px">How the seasons combine: each counts by minutes played, and the latest counts extra by age, '
            f'6 times the season before for players 23 and under, 2 times for 24 to 31, 3 times for 32 and up. That mix predicted the next '
            f'season best when we tested it on every player since 2019-20. A fourth season back would carry almost no weight, so three is the longest view. Players who have stepped away for good are left out. '
            f'At least 500 minutes a season on average. "This yr" is the share of the weight on {seasons[-1]}. '
            f'A dash means too few minutes that season to rate it (so it carries no weight): injured players rank on the seasons they played, '
            f'with their games this season shown by their name. For who is best right now, use This season.</p>')
    body = (f'<section class="card" style="gap: 14px">{section_head(f"Every player, last {word} seasons", "Rating per 100 possessions in each season and combined. Higher is better; 0 is average")}'
            f'<style>.p3 .trow{{display:grid;gap:8px;align-items:baseline;padding:7px 0;border-bottom:1px solid #1E2128;font-size:14px}}.p3 .r{{text-align:right}}'
            f'@media (max-width: 640px){{.p3 .trow>:nth-child(3),.p3 .trow>:nth-child(4),.p3 .trow>:nth-child({len(seasons) + 5}){{display:none}}'
            f'.p3 .trow{{grid-template-columns:28px minmax(0,1fr) 54px 70px 52px !important}}}}</style>'
            f'<input id="q3" type="search" placeholder="Find a player" aria-label="Find a player" style="max-width: 260px">'
            f'<div role="table" class="tbl p3" aria-label="Multi-season player ranking">{head}{rows}</div>{note}</section>'
            '<script>document.getElementById("q3").addEventListener("input", function () {'
            ' var f = function (x) { return x.normalize("NFD").replace(/[\\u0300-\\u036f]/g, "").toLowerCase(); }; var q = f(this.value.trim());'
            ' document.querySelectorAll(".p3 .trow:not(.thead)").forEach(function (r) {'
            ' r.style.display = !q || f(r.children[1].textContent).indexOf(q) >= 0 ? "" : "none"; }); });</script>')
    foot = "Ratings from the site's player model, season by season."
    return _page_shell(d, f"players{k}", f"NBA Player Rankings, Last {k} Seasons ({seasons[0]} to {seasons[-1]})", h, sub, f"players-{k}yr.html",
                       f"Player rankings · last {k} seasons", h, sub, body, foot)


def players_page(d):
    """Every rotation player by wins added per game played: sortable by that, rating, offense, defense and wins so far;
    a team filter and a name search."""
    t = d["players"].copy()
    # Ranked by wins added per game he's played (x82): how good, and how much of the game he's out there. The two simpler
    # orders each misplace someone, so check both before changing it: by rating, a 22-minute defender (Caruso) is 19th;
    # by wins so far, a star who has missed games (Curry, 14 of 24) is in the 30s.
    t["PER_82"] = t["WINS"] / t["GP"].clip(lower=1) * 82
    t = t.sort_values(["PER_82", "RATING"], ascending=False).reset_index(drop=True)
    t["N"] = range(1, len(t) + 1)
    # NBA.com's Leverage (Inside the Game) as a second opinion, shown x10 as NBA.com shows it. Their own win-probability
    # model, not ours: r = 0.85 with our wins per 82 (Dec 2026). They're higher on high-usage guards, we're higher on
    # low-minute players. NBA.com lists only players with most of their team's games (18+ of 26 in Dec 2026, so
    # Curry at 14 was missing); the rest show a dash and sort last.
    try:
        lv = pd.read_parquet(ROOT / "data" / "inside_the_game" / f"leverage_{SEASON}_regular_season.parquet")
        t["LVG"] = t["PLAYER_ID"].astype(str).map(lv.assign(_ID=lv["PLAYERID"].astype(str)).set_index("_ID")["FULL"] * 10)
    except Exception:
        t["LVG"] = np.nan
    # one row per player holds every view's cells; the view (class on the table) decides which show.
    # (header, view, width, value, color, sort key); view "all" shows everywhere
    sg = signed
    f1 = lambda v: "—" if pd.isna(v) else f"{v:.1f}"
    pc = lambda v: "—" if pd.isna(v) else f"{v * 100:.1f}"
    ma = lambda m_, a_: "—" if pd.isna(m_) else f"{m_:.1f}–{a_:.1f}"
    key = lambda v: -999 if pd.isna(v) else round(float(v), 4)
    # percentages rank only with enough attempts a game (a 1-for-1 shooter isn't a 100% shooter): below, gray and last
    QUAL = {"FG": ("FGA", 5.0), "3P": ("FG3A", 2.0), "FT": ("FTA", 1.5)}
    def q(r, kind, v, color):
        col, need = QUAL[kind]
        ok = pd.notna(getattr(r, col)) and getattr(r, col) >= need
        return (color if ok else DIM), (key(v) if ok else -998)
    def spec(r):
        fgc, fgk = q(r, "FG", r.FG_PCT, INK)
        tpc, tpk = q(r, "3P", r.FG3_PCT, INK)
        ftc, ftk = q(r, "FT", r.FT_PCT, INK)
        efc, efk = q(r, "FG", r.EFG_PCT, MUTED)
        tsc, tsk = q(r, "FG", r.TS_PCT, INK)
        return [("GP", "all", "40px", f"{r.GP}", MUTED, r.GP), ("Min", "all", "44px", f"{r.MIN:.0f}", MUTED, round(r.MIN, 1)),
                ("Per 82", "r", "64px", one(r.PER_82), INK, round(r.PER_82, 2)),
                ("Rating", "r", "64px", sg(r.RATING), INK, round(r.RATING, 2)), ("Off", "r", "56px", sg(r.O_RATING), MUTED, round(r.O_RATING, 2)),
                ("Def", "r", "56px", sg(r.D_RATING), MUTED, round(r.D_RATING, 2)), ("Wins", "r", "64px", one(r.WINS), MUTED, round(r.WINS, 2)),
                ("Leverage", "r", "76px", "—" if pd.isna(r.LVG) else f"{r.LVG:.2f}", MUTED, key(r.LVG)),
                ("PTS", "b", "52px", f1(r.PTS), INK, key(r.PTS)), ("REB", "b", "52px", f1(r.REB), MUTED, key(r.REB)),
                ("AST", "b", "52px", f1(r.AST), MUTED, key(r.AST)), ("STL", "b", "48px", f1(r.STL), MUTED, key(r.STL)),
                ("BLK", "b", "48px", f1(r.BLK), MUTED, key(r.BLK)), ("TOV", "b", "48px", f1(r.TOV), MUTED, key(r.TOV)),
                ("TS%", "b", "56px", pc(r.TS_PCT), tsc, tsk),
                ("FG", "s", "84px", ma(r.FGM, r.FGA), MUTED, key(r.FGM)), ("FG%", "s", "52px", pc(r.FG_PCT), fgc, fgk),
                ("3P", "s", "76px", ma(r.FG3M, r.FG3A), MUTED, key(r.FG3M)), ("3P%", "s", "52px", pc(r.FG3_PCT), tpc, tpk),
                ("FT", "s", "76px", ma(r.FTM, r.FTA), MUTED, key(r.FTM)), ("FT%", "s", "52px", pc(r.FT_PCT), ftc, ftk),
                ("eFG%", "s", "56px", pc(r.EFG_PCT), efc, efk), ("TS% ", "s", "56px", pc(r.TS_PCT), tsc, tsk)]
    proto = spec(next(t.itertuples()))
    grid = {v: "34px minmax(0, 1fr) " + " ".join(w for _, vv, w, *_ in proto if vv in ("all", v)) for v in ("r", "b", "s")}
    def hd(i, x, v):
        on = " on" if x == "Per 82" else ""
        return (f'<span role="columnheader" class="r v-{v}"><button class="sort{on}" data-col="{i}" style="--accent: #6EA8FF">'
                f'{x.strip()}<span class="arrow" aria-hidden="true"></span></button></span>')
    head = (f'<div role="row" class="trow thead"><span role="columnheader">#</span>'
            f'<span role="columnheader">Player</span>' + "".join(hd(i, x, v) for i, (x, v, *_) in enumerate(proto)) + "</div>")
    rows = ""
    for r in t.itertuples():
        team = r.TEAM
        cells = "".join(f'<span role="cell" class="num r v-{v}" data-v="{k}" style="color: {c}">{e(txt)}</span>'
                        for _, v, _, txt, c, k in spec(r))
        rows += (f'<div role="row" class="trow body" data-team="{team}" data-name="{e(_fold(show(r.Player)))}">'
                 f'<span role="cell" class="num" style="color: {DIM}; font-size: 12px">{r.N}</span>'
                 + name_cell(r.Player, team) + cells + "</div>")
    view_css = "".join(f".tpl.view-{v} .trow{{grid-template-columns:{grid[v]}}}" for v in grid) + "".join(
        f".tpl.view-{v} .v-{o}{{display:none}}" for v in grid for o in grid if o != v)
    teams = sorted(t["TEAM"].unique(), key=team_name)
    opts = "".join(f'<option value="{x}">{e(team_name(x))}</option>' for x in teams if x in _ALL_TEAMS)
    top = t.iloc[0]
    most = t.sort_values("WINS", ascending=False).iloc[0]
    h = f"{last_name(show(top['Player']))} has been the best player this season"
    sub = (f"{show(top['Player'])} adds {top['PER_82']:.1f} wins for every 82 games he plays"
           + (f", and has added the most so far ({top['WINS']:.1f})" if most["Player"] == top["Player"]
              else f"; {show(most['Player'])} has added the most wins so far ({most['WINS']:.1f})")
           + f". All {len(t)} rotation players, ranked.")
    shown = lambda p: ACCENTS.get(show(p), show(p))
    image = top_script(dict(race="Player rankings", head=h, sub="Wins added for every 82 games he plays, over a replacement-level player. Rating is points per 100 possessions over an average player.",
                            accent="#6EA8FF", through=f"Games through {day(d['today'])}", unit="Wins per 82", cols=["Games", "Rating"],
                            rows=[dict(name=shown(r.Player), team=r.TEAM, v=one(r.PER_82), val=round(float(r.PER_82), 3), more=[str(int(r.GP)), sg(r.RATING)])
                                  for r in t.head(10).itertuples()]), "players", "nba-top-10-players")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
{share_meta(h, sub, "players.html", eyebrow="Player rankings", card={"tiles": [[f"{last_name(show(r.Player))} · wins per 82", one(r.PER_82), "#6EA8FF" if i == 0 else None] for i, r in enumerate(t.head(3).itertuples())]})}
<title>Best NBA Players Right Now: {SEASON} Rankings · Nothing But Numbers</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&amp;family=JetBrains+Mono:wght@500&amp;display=swap" rel="stylesheet">
<style>{CSS}
select,input{{background:#15171C;color:#EEF0F3;border:1px solid #23262D;border-radius:6px;padding:6px 10px;font:inherit;font-size:13px}}
.hide{{display:none !important}}
{view_css}
.views{{display:flex;gap:6px}}
.views .pill.on{{color:#EEF0F3;border-color:#6EA8FF;background:rgba(110,168,255,.12)}}
@media (max-width:600px){{.tpl .v-all{{display:none}}
.tpl.view-r .trow{{grid-template-columns:26px minmax(0,1fr) 50px 50px 66px !important}}.tpl.view-r .trow>:nth-child(7),.tpl.view-r .trow>:nth-child(8),.tpl.view-r .trow>:nth-child(9){{display:none}}
.tpl.view-b .trow{{grid-template-columns:26px minmax(0,1fr) 42px 42px 42px 46px !important}}.tpl.view-b .trow>:nth-child(14),.tpl.view-b .trow>:nth-child(15),.tpl.view-b .trow>:nth-child(16){{display:none}}
.tpl.view-s .trow{{grid-template-columns:26px minmax(0,1fr) 48px 48px 48px 48px !important}}.tpl.view-s .trow>:nth-child(18),.tpl.view-s .trow>:nth-child(20),.tpl.view-s .trow>:nth-child(22),.tpl.view-s .trow>:nth-child(24){{display:none}}}}
/* phone columns are picked by position: 1 #, 2 player, 3 GP, 4 Min, 5-10 ratings (Per 82 .. Leverage), 11-17 box, 18-25 shooting */</style>
</head>
<body>
<div class="page"><div class="wrap">
{nav("players")}
<header class="hero" style="display: flex; flex-direction: column; gap: 14px">
<div style="font-size: 12px; letter-spacing: 0.12em; text-transform: uppercase; color: {DIM}">Player rankings · {SEASON} · games through {day(d['today'])}</div>
<h1>{e(h)}</h1>
<p style="margin: 0; font-size: 19px; line-height: 1.5; max-width: 720px; color: {MUTED}">{e(sub)}</p>
<div style="display: flex; gap: 10px; flex-wrap: wrap">{share_button()}{save_button()}</div>
{span_toggle("now")}
</header>
<section class="card" style="gap: 14px">
<div style="display: flex; flex-wrap: wrap; justify-content: space-between; align-items: end; gap: 12px">
{section_head("Every rotation player", f"By wins added per 82 games played: how good he is and how many minutes he plays, with games missed not held against him. Click a column to sort. Players who have played at least half their team's games, 10 minutes a game")}
<div style="display: flex; gap: 10px; flex-wrap: wrap">
<input id="q" type="search" placeholder="Find a player" aria-label="Find a player">
<select id="team" aria-label="Team"><option value="">All teams</option>{opts}</select></div>
</div>
<div style="display: flex; flex-wrap: wrap; align-items: center; gap: 8px 16px"><div class="views" role="group" aria-label="Columns"><button class="pill on" data-view="r">Ratings</button><button class="pill" data-view="b">Box score</button><button class="pill" data-view="s">Shooting</button></div>
<span class="sub" id="qual" style="display: none; font-size: 12px">Per game. Percentages rank players with at least 5 shots, 2 threes or 1.5 free throws a game; the rest are gray and sort last.</span></div>
<div role="table" class="tbl tpl view-r" aria-label="Player rankings">{head}{rows}</div>
<button id="showall" class="pill" style="align-self: flex-start">Show all {rows.count('class="trow body')} players</button>
<p id="none" class="hide" style="margin: 0; color: {MUTED}; font-size: 14px">No players match. Players need half their team's games and 10 minutes a game to be ranked.</p>
</section>
<section class="side" style="max-width: 760px">
<p><span style="color: {INK}">Per 82.</span> Wins added over a replacement-level player for every 82 games he plays: his rating
times his minutes. A great 22 minutes a night counts for less than a good 35, and a player who has been hurt is judged on the
games he played.</p>
<p><span style="color: {INK}">Rating.</span> Points per 100 possessions the player adds over an average player, from a model
trained to match LEBRON, a published impact metric, on this season so far (a team page's "Proj. rating" is what we expect from here), using box score, tracking, hustle and on/off stats. Off and Def split it
into the two ends. It's this site's player model: the projected standings, the contract values and the award models all
start from it.</p>
<p><span style="color: {INK}">Wins.</span> Wins added so far, so games missed do count here.</p>
<p><span style="color: {INK}">Leverage.</span> A second opinion, not ours: NBA.com's Leverage score, which credits each
player for how every play he's part of moved his team's chance to win, using its player tracking and matchups. Shown
as NBA.com shows it. It agrees with Per 82 more often than not, but rates high-usage guards higher and low-minute
players lower. NBA.com only lists players who have played most of their team's games, so a few, like Stephen Curry right
now, show a dash.</p>
<p>Early in a season a few games move these a lot, especially for players new to their role.
<a href="method.html#m-players" style="text-decoration: underline">How the models work</a>.</p>
</section>
<footer style="font-size: 12px; color: {DIM}; line-height: 1.6; border-top: 1px solid {LINE}; padding-top: 20px">
Stats from NBA.com. Games through {day(d['today'])}.</footer>
</div></div>
<script>
const rowsAll = [...document.querySelectorAll('.tpl .trow.body')], q = document.getElementById('q'), tm = document.getElementById('team');
function filt() {{
  const s = q.value.trim().normalize('NFKD').replace(/[\u0300-\u036f]/g, '').toLowerCase(), v = tm.value;
  // a team code ("SAS", "lal") finds that team's players, not names that happen to contain it (Sasser)
  const code = /^[a-z]{{3}}$/.test(s) && rowsAll.some(r => r.dataset.team === s.toUpperCase()) ? s.toUpperCase() : '';
  rowsAll.forEach(r => r.classList.toggle('hide', (v && r.dataset.team !== v) || (s && (code ? r.dataset.team !== code : !r.dataset.name.includes(s)))));
  document.getElementById('none').classList.toggle('hide', rowsAll.some(r => !r.classList.contains('hide')));
}}
q.addEventListener('input', filt); tm.addEventListener('change', filt);
const tb = document.querySelector('.tpl'), btns = tb.querySelectorAll('button.sort');
const cap = tb.closest('section').querySelector('.sub'), capRest = cap.textContent.replace(/^[^.]*/, '');
const capName = {{GP: 'games played', Min: 'minutes a game', Rating: 'rating', Off: 'offense', Def: 'defense', Wins: 'wins added so far', 'Per 82': 'wins added per 82 games played',
  PTS: 'points a game', REB: 'rebounds a game', AST: 'assists a game', STL: 'steals a game', BLK: 'blocks a game', TOV: 'turnovers a game',
  'TS%': 'true shooting', FG: 'field goals made a game', 'FG%': 'field goal percentage', '3P': 'threes made a game', '3P%': 'three-point percentage',
  FT: 'free throws made a game', 'FT%': 'free throw percentage', 'eFG%': 'effective field goal percentage'}};
document.querySelectorAll('.views .pill').forEach(p => p.addEventListener('click', () => {{
  document.querySelectorAll('.views .pill').forEach(o => o.classList.toggle('on', o === p));
  tb.classList.remove('view-r', 'view-b', 'view-s'); tb.classList.add('view-' + p.dataset.view);
  document.getElementById('qual').style.display = p.dataset.view === 'r' ? 'none' : '';
}}));
btns.forEach(b => b.addEventListener('click', () => {{
  setTimeout(() => {{ cap.textContent = 'By ' + capName[b.textContent.trim()] + (b.classList.contains('up') ? ', lowest first' : '') + capRest; }});
  const col = +b.dataset.col, rows = [...tb.querySelectorAll('.trow.body')];
  const flip = b.classList.contains('on') && !b.classList.contains('up');
  btns.forEach(o => o.classList.remove('on', 'up')); b.classList.add('on'); if (flip) b.classList.add('up');
  const val = r => +r.querySelectorAll('[data-v]')[col].dataset.v;
  rows.sort((a, c) => flip ? val(a) - val(c) : val(c) - val(a)).forEach(r => tb.appendChild(r));
  rows.forEach((r, i) => {{ r.firstElementChild.textContent = i && val(r) === val(rows[i - 1]) ? rows[i - 1].firstElementChild.textContent : i + 1; }});  // rank by the sorted stat, ties shared
}}));

// phones: the top 50 by the current sort, the rest one tap away; a search or a team shows every match (Muse, Dec 27: tall tables)
let ALL = false;
const more = document.getElementById('showall');
function clip() {{
  const on = ALL || q.value.trim() || tm.value; let n = 0;
  [...document.querySelectorAll('.tpl .trow.body')].forEach(r => {{ const vis = !r.classList.contains('hide'); r.classList.toggle('cut', !on && vis && ++n > 50); }});
  more.style.display = on || n <= 50 ? 'none' : '';
}}
more.addEventListener('click', () => {{ ALL = true; clip(); }});
q.addEventListener('input', clip); tm.addEventListener('change', clip);
btns.forEach(b => b.addEventListener('click', () => setTimeout(clip)));
clip();
</script>
<style>.tpl .trow.cut{{display:none !important}}</style>
{image}
</body>
</html>
"""


def money(v, sign=False):
    s = f"${abs(v):,.0f}M" if abs(v) >= 9.95 else f"${abs(v):.1f}M"
    return (("+" if v >= 0 else "−") + s) if sign else s


_SAL = {}


def _season_salaries():
    """This season's salaries by normalized name, from Basketball-Reference's contracts list (standard deals only)."""
    if not _SAL:
        f = ROOT / "data" / "bbref_contracts_current.parquet"
        if f.exists():
            c = pd.read_parquet(f)
            c = c[c["SEASON"] == SEASON]
            _SAL.update({A.norm_name(n): float(v) for n, v in zip(c["Player"], c["Salary"]) if pd.notna(v)})
        _SAL.setdefault("", 0.0)
    return _SAL


def _live_exceptions(X):
    """Traded player exceptions not yet expired: {team: [[$M, the player whose trade made it], ...]}, biggest first."""
    today = pd.Timestamp.today().strftime("%Y-%m-%d")
    return {t: [[round(v / 1e6, 4), n] for n, v, end in sorted(xs, key=lambda q: -q[1]) if end >= today]
            for t, xs in getattr(X, "EXCEPTIONS", {}).items()}


def value_tip(worth, owed, years, rights=0.0):
    """The hover on a contract's Value: the two totals, and each as an average per season (AAV for the salary). rights:
    the part of worth that is the team's edge in re-signing him when the deal ends, said out loud so an expiring deal
    worth more than one season isn't read as a mistake (Muse)."""
    if years <= 1:
        out = f"This season: worth {money(worth)}, paid {money(owed)}."
    else:
        out = (f"Over {years} seasons: worth {money(worth)} ({money(worth / years)} a year), owed {money(owed)} "
               f"(average salary {money(owed / years)} a year).")
    if abs(rights) >= 0.05:
        out += f" Worth includes {money(rights)} for the team's rights to re-sign him when the deal ends."
    return out


def team_cap_rows():
    """Each team against the cap, the tax and the aprons this season: standard contracts, payroll (dead money in), apron
    total (plus bonuses he isn't expected to earn), tax bill, hard cap. Same numbers the trade machine uses (cba_data).
    Checked against capsheets.com for all 30, Dec 28, 2026."""
    import trade_fit as F
    import trade_value as T
    import team_projection as TP
    from bbref_stats import fetch_contracts, name_key
    cba = cba_data()
    c = fetch_contracts()
    c = c[c["SEASON"] == SEASON].assign(TEAM=lambda x: x["Tm"].replace(T.BBR_TEAM))
    moved = {name_key(n): t for n, t in TP.KNOWN_MOVES.items()}
    c["TEAM"] = c["Player"].map(name_key).map(moved).fillna(c["TEAM"])
    roster = c[~c["DEAD"].fillna(False).astype(bool)].groupby("TEAM").size()
    rows = []
    for t, pay in cba["pay"].items():
        apron = pay + cba["extra"].get(t, 0.0)
        level = (4 if apron > cba["apron2"] else 3 if apron > cba["apron1"] else 2 if pay > cba["tax"] else 1 if pay > cba["cap"] else 0)
        hard = cba["hard"].get(t)
        line = {"first": cba["apron1"], "second": cba["apron2"]}.get(hard)
        rows.append(dict(TEAM=t, ROSTER=int(roster.get(t, 0)), PAY=pay, APRON=apron, LEVEL=level,
                         TAX_BILL=F.tax_bill(pay, repeater=t in F.REPEATERS), REPEATER=t in F.REPEATERS,
                         HARD=hard, HARD_LEFT=(line - apron) if line else None))
    return pd.DataFrame(rows).sort_values("APRON", ascending=False).reset_index(drop=True), cba


CAP_LEVELS = [("Under the cap", "#34D399"), ("Over the cap", "#A3A8B2"), ("Taxpayer", "#F5B544"),
              ("Past 1st apron", "#FB923C"), ("Past 2nd apron", "#F87171")]


def team_cap_section():
    """The Contracts page's Teams tab: where every team stands against the cap, the tax and the aprons."""
    r, cba = team_cap_rows()
    lines = [cba["cap"], cba["tax"], cba["apron1"], cba["apron2"]]
    nxt = ["cap room", "under the tax", "under 1st apron", "under 2nd apron"]
    m1 = lambda v: f"${v:,.1f}M"                                  # payroll: one decimal, the way cap sheets show it
    gm = lambda v: f"${v * 1000:,.0f}K" if abs(v) < 1 else f"${v:,.1f}M"   # gaps: a $14K margin matters

    def stand(x):
        lv, (lab, col) = x.LEVEL, CAP_LEVELS[x.LEVEL]
        if lv == 0:
            gap = f"{gm(lines[0] - x.PAY)} of cap room"
        elif lv == 4:
            gap = f"{gm(x.APRON - lines[3])} over"
        else:
            gap = f"{gm(lines[lv] - (x.PAY if lv == 1 else x.APRON))} {nxt[lv]}"
        return (f'<span><span style="color: {col}">●</span> {e(lab)}<span class="sub" style="display: block; font-size: 12.5px">'
                f'{e(gap)}</span></span>')

    def hard(x):
        if not x.HARD:
            return '<span class="sub">—</span>'
        left = x.HARD_LEFT
        txt = f"{gm(left)} left" if left > 0 else "at the line"
        return f'<span>{"1st" if x.HARD == "first" else "2nd"} apron<span class="sub" style="display: block; font-size: 12.5px">{txt}</span></span>'

    def roster(x):
        """The count; an open spot under it (on a phone, just "+1" in green)."""
        if x.ROSTER >= 15:
            return f'<span class="r num">{x.ROSTER}</span>'
        k = 15 - x.ROSTER
        return (f'<span class="r num">{x.ROSTER}<span class="sub opn" style="display: block; font-size: 12.5px">{k} open</span>'
                f'<span class="opd" style="color: #34D399; font-size: 11px" title="{k} open"> +{k}</span></span>')

    cols = "minmax(0, 1fr) 64px 84px minmax(0, 1.5fr) 84px minmax(0, 1fr)"
    head = (f'<div role="row" class="trow thead" style="grid-template-columns: {cols}"><span role="columnheader">Team</span>'
            + "".join(f'<span role="columnheader"{c}>{h}</span>' for h, c in
                      (('<span class="hdl">Roster</span><span class="hds" style="display: none">#</span>', ' class="r"'), ("Payroll", ' class="r"'), ("Where they stand", ""), ("Tax bill", ' class="r"'), ("Hard cap", ""))) + "</div>")
    body = "".join(
        f'<div role="row" class="trow body tcap" style="grid-template-columns: {cols}">'
        f'<span class="who"><a href="{team_file(x.TEAM)}" class="tlink" style="color: {INK}">{e(team_name(x.TEAM))}</a></span>'
        f'{roster(x)}'
        f'<span class="r num">{m1(x.PAY)}<span class="sub ptax" style="display: none; font-size: 11.5px">{("tax " + m1(x.TAX_BILL)) if x.TAX_BILL >= 0.05 else "no tax"}</span></span>'
        f'{stand(x)}'
        f'<span class="r num" title="{"Repeater rates: paid the tax in 3 of the last 4 seasons" if x.REPEATER and x.TAX_BILL else ""}">'
        f'{m1(x.TAX_BILL) if x.TAX_BILL >= 0.05 else "—"}{"*" if x.REPEATER and x.TAX_BILL >= 0.05 else ""}</span>'
        f'{hard(x)}</div>' for x in r.itertuples())
    n = r["LEVEL"].value_counts()
    taxpayers = int((r["LEVEL"] >= 2).sum())
    summary = (f"{taxpayers} teams are paying the tax, {int(n.get(3, 0)) + int(n.get(4, 0))} of them over the first apron "
               f"and {int(n.get(4, 0))} over the second. {int(n.get(0, 0))} {'is' if n.get(0, 0) == 1 else 'are'} under the cap.")
    openn = int((r["ROSTER"] < 15).sum())
    foot = (f"Lines for {SEASON}, set by the league: cap {m1(lines[0])}, tax {m1(lines[1])}, first apron {m1(lines[2])}, "
            f"second apron {m1(lines[3])}. Payroll is everyone a team pays this season, money owed to waived players included. "
            "The aprons also count bonuses a player isn't expected to earn, so a team can be past an apron by more than its payroll shows. "
            "Roster counts standard contracts (15 at most; two-way players don't count toward it or the cap). "
            "A hard cap means the team can't go over that apron at any point this season, trades included. "
            "Tax bill is what the team would owe at this payroll; * marks repeater rates (paid the tax in 3 of the last 4 seasons). "
            "Checked against capsheets.com for all 30 teams on Dec 28.")
    return (f'<section class="card tv" id="teams" style="gap: 14px" hidden>'
            f'{section_head("Every team against the cap", summary + (f" {openn} have an open roster spot." if openn else ""))}'
            f'<div role="table" class="tbl" aria-label="Teams against the cap and aprons">{head}{body}</div>'
            f'<p class="foot" style="margin: 0">{e(foot)}</p></section>')


def contracts_page(d):
    """Every contract as it's talked about: from the start of this season to the end of the deal, in each season's
    dollars, what he's worth (plus the edge of holding his rights when it ends) minus what he's paid. Best and worst,
    then all of them by team. The trade machine keeps trade_value's from-today number: a trade only moves what's left."""
    t = d["contracts"].copy()
    t["SEASON_VALUE_M"] = t["WORTH_FULL_M"] + t["RESIGN_M"] - t["OWED_FULL_M"]
    _r = lambda v: round(v) if abs(v) >= 9.95 else round(v, 1)
    t["SHOWN_M"] = (t["WORTH_FULL_M"] + t["RESIGN_M"]).map(_r) - t["OWED_FULL_M"].map(_r)     # the Value his row shows
    t = t.sort_values(["SHOWN_M", "SEASON_VALUE_M"], ascending=False).reset_index(drop=True)
    t["N"] = range(1, len(t) + 1)
    # Totals from the start of this season (every season whole), so the row adds up: Worth - Owed = Value, and the
    # per-year columns too: Paid now + after x (years - 1) = Owed. Worth includes the edge of holding his rights when
    # the deal ends (RESIGN_M); the hover splits it. Value is computed from the rounded Worth and Owed as shown, so a
    # reader's subtraction always matches.
    cols = "30px minmax(0, 1fr) 40px 40px 108px 108px 80px 80px 80px"
    head = (f'<div role="row" class="trow thead" style="grid-template-columns: {cols}"><span role="columnheader">#</span>'
            f'<span role="columnheader">Player</span>' + "".join(f'<span role="columnheader" class="r">{h}</span>'
            for h in ("Age", "Years", '<span title="This season → the average per season after it">Paid / yr</span>',
                      '<span title="This season → the average per season after it">Worth / yr</span>', "Worth", "Owed", "Value")) + "</div>")
    rnd = lambda v: round(v) if abs(v) >= 9.95 else round(v, 1)          # money()'s precision
    cy = d.get("contract_years")
    pay = {} if cy is None else {n: g.sort_values("SEASON") for n, g in cy[cy["SEASON"] >= SEASON].groupby(cy["Player"].map(A.norm_name))}

    def per_year(now, after, years):
        """This season -> the average per season after it. One average across a rookie deal and the extension that
        follows (Wembanyama: $16.9M, then $43.5M up) would describe neither, so the two are shown apart."""
        if years <= 1 or pd.isna(after):
            return money(now)
        return f'{money(now)} <span style="color: {DIM}">→</span> {money(after / (years - 1))}'

    from trade_value import NOT_RETURNING, UNPAID

    def away(name, team):
        """His name with why his row reads $0."""
        why = "Stepped away, " + ("pay withheld: $0 worth and owed" if name in UNPAID else "not expected back: $0 worth")
        return (f'<span role="cell" style="min-width: 0">{name_cell(name, team)}'
                f'<span style="display: block; font-size: 12px; line-height: 1.4; color: {DIM}">{why}</span></span>')

    try:
        from cap_fixes import CONTRACT_NOTES as CNOTES
    except Exception:
        CNOTES = {}

    def noted(name, team):
        """His name with a league note under it (a penalty that changed his deal)."""
        return (f'<span role="cell" style="min-width: 0">{name_cell(name, team)}'
                f'<span style="display: block; font-size: 12px; line-height: 1.4; color: {DIM}">{e(CNOTES[name])}</span></span>')

    # "if healthy" (user, Dec 26: a visitor asked what Anthony Edwards is worth if he plays): worth grows with games
    # played, so healthy it's about Worth x healthy share / his expected share. "Healthy" is what the model gives a
    # player who played every game lately (its highest projection, ~82%: everyone misses some). Shown under Value
    # for rotation players (20+ mpg) expected 15+ points below that, so it marks injuries, not everyone
    HEALTHY = float(t["AVAILABILITY"].max()) if "AVAILABILITY" in t and t["AVAILABILITY"].notna().any() else 0.82

    def healthy_v(r, w, o):
        a = r.get("AVAILABILITY")
        if r["Player"] in NOT_RETURNING or pd.isna(a) or a <= 0 or a > HEALTHY - 0.15 or (r.get("MPG") or 0) < 20:
            return None
        return rnd(r["WORTH_FULL_M"] * HEALTHY / a + r["RESIGN_M"]) - o

    def healthy_line(r, w, o):
        hv = healthy_v(r, w, o)
        if hv is None:
            return ""
        return (f'<span style="display: block; font-size: 11px; font-weight: 500; line-height: 1.3; color: {DIM}; white-space: nowrap">'
                f'if healthy<br>{money(hv, sign=True)}</span>')

    def healthy_tip(r, w, o):
        hv = healthy_v(r, w, o)
        if hv is None:
            return ""
        return (f" We expect him to play about {round(r['AVAILABILITY'] * 100)}% of games; if he stayed healthy "
                f"({round(HEALTHY * 100)}%), his Value would be about {money(hv, sign=True)}.")

    # value per season under the total (user, Dec 26: a visitor asked why Ausar Thompson is worth more than Luka Dončić;
    # 6 years of a smaller surplus beat 2 of a bigger one, and the total alone hides that)
    def per_yr(v, yrs):
        if yrs < 2:
            return ""
        # reaches left over the Owed column's empty second line, so it fits on phones without a wider column
        return (f'<span class="peryr" style="display: block; font-size: 11px; font-weight: 500; line-height: 1.3; color: {DIM}; white-space: nowrap">'
                f'{money(v / yrs, sign=True)}/yr</span>')

    def aav(o, yrs):
        # average salary under Owed, in gray (user, Dec 26)
        if yrs < 2:
            return ""
        return (f'<span class="aav" style="display: block; font-size: 11px; font-weight: 500; line-height: 1.3; color: {DIM}; white-space: nowrap">'
                f'{money(o / yrs)}/yr</span>')

    OPT_LINE = '<span class="opt" style="display: block; font-size: 10.5px; font-weight: 500; line-height: 1.3; color: #969CA7; white-space: nowrap">+{} opt</span>'

    def row(r, extra=""):
        w, o = rnd(r["WORTH_FULL_M"] + r["RESIGN_M"]), rnd(r["OWED_FULL_M"])
        v = w - o
        yrs = int(r["YEARS"])
        tip = f'On the court {money(r["WORTH_FULL_M"])}, rights after the deal {money(r["RESIGN_M"])}.'
        g = pay.get(A.norm_name(r["Player"]))
        owed_tip = ("Salary by season: " + ", ".join(f"’{x.SEASON[-2:]} {money(x.Salary / 1e6)}" + (f" ({x.OPTION} option)" if x.OPTION else "")
                                                     for x in g.itertuples()) + "."
                    + (" Withheld while he’s away, so none of it counts as owed here (it still counts on the cap)." if r["Player"] in UNPAID else "")
                    if g is not None and len(g) else "")
        extra_yrs = 0 if g is None else max(len(g) - yrs, 0)          # option years past the deal's end aren't counted
        years_tip = f"Through {r['THROUGH']}" + (f", plus {extra_yrs} option year{'s' if extra_yrs > 1 else ''} not counted here" if extra_yrs else "")
        years_tip += f". Average salary {money(r['OWED_FULL_M'] / max(yrs, 1))} a year"     # AAV on hover (user, Dec 26)
        return (f'<div role="row" class="trow body"{extra} style="grid-template-columns: {cols}">'
                f'<span role="cell" class="num" style="color: {DIM}; font-size: 12px">{r["N"]}</span>'
                + (away(r["Player"], r["TEAM"]) if r["Player"] in NOT_RETURNING else noted(r["Player"], r["TEAM"]) if r["Player"] in CNOTES
                   else name_cell(r["Player"], r["TEAM"])) +
                f'<span role="cell" class="num r" style="color: {MUTED}">{int(r["AGE"]) if pd.notna(r["AGE"]) else "—"}</span>'
                f'<span role="cell" class="num r" style="color: {MUTED}; cursor: help" title="{e(years_tip)}">{yrs}{OPT_LINE.format(extra_yrs) if extra_yrs else ""}</span>'
                f'<span role="cell" class="num r" style="color: {DIM}">{per_year(r["SALARY_NOW_M"], r.get("OWED_AFTER_M"), yrs)}</span>'
                f'<span role="cell" class="num r" style="color: {DIM}">{per_year(r["WORTH_THIS_M"] if pd.notna(r.get("WORTH_THIS_M")) else r["WORTH_NOW_M"], r.get("WORTH_AFTER_M"), yrs)}</span>'
                f'<span role="cell" class="num r" style="color: {INK}; cursor: help" title="{e(tip)}">{money(w)}</span>'
                f'<span role="cell" class="num r" style="color: {INK}; cursor: help" title="{e(owed_tip)}">{money(o)}{aav(o, yrs)}</span>'
                f'<span role="cell" class="num r" style="font-weight: 600; cursor: help; color: {"#6EA8FF" if v >= 0 else "#F6AD55"}" '
                f'title="{e(value_tip(w, o, yrs, r["RESIGN_M"]) + healthy_tip(r, w, o))}">{money(v, sign=True)}{per_yr(v, yrs)}{healthy_line(r, w, o)}</span></div>')

    # rookie-scale deals (first-round picks of the last four drafts): capped by rule, so they crowd the best list.
    # "Hide rookie deals" takes them out; the best/worst cards carry enough extra rows to still show 15 (Dec 24, 2026)
    try:
        dh = pd.read_parquet(ROOT / "cache" / "draft_history.parquet")
        first = int(SEASON[:4]) - 3
        recent = dh[dh["SEASON"].astype(int) >= first]
        rook = set(recent[recent["ROUND_NUMBER"] == 1]["PLAYER_NAME"].map(A.norm_name))
        rook2 = set(recent[recent["ROUND_NUMBER"] == 2]["PLAYER_NAME"].map(A.norm_name))
    except Exception:
        rook, rook2 = set(), set()
    nn = t["Player"].map(A.norm_name)
    # second-rounders still on a first, cheap deal count too (Cam Spencer, Ajay Mitchell); one paid $5M+ has signed a
    # real second contract (Toumani Camara, $18M) and stays (user, Dec 24, 2026)
    t["ROOKIE"] = nn.isin(rook) | (nn.isin(rook2) & (t["SALARY_NOW_M"] < 5))
    n_r1 = int(nn.isin(rook).sum())

    def rk_attr(r, i=None):
        """data-rook on a rookie deal; data-x on a row shown only when rookie deals are hidden."""
        return (' data-rook="1"' if r["ROOKIE"] else "") + (' data-x="1"' if i is not None and i >= 15 else "")

    def card_rows(order):
        """The first 15, plus the non-rookie rows after them needed to make 15 without rookies."""
        keep, vet = [], 0
        for i, (_, r) in enumerate(order.iterrows()):
            if i >= 15 and vet >= 15:
                break
            if i < 15 or not r["ROOKIE"]:
                keep.append((i, r))
            vet += not r["ROOKIE"]
        return keep

    def tbl(rows, label, extra=lambda r: "", cls="tct"):
        return (f'<div role="table" class="tbl {cls}" aria-label="{e(label)}">{head}'
                + "".join(row(r, extra(r)) for _, r in rows.iterrows()) + "</div>")

    def card_tbl(order, label):
        return (f'<div role="table" class="tbl tct tcard" aria-label="{e(label)}">{head}'
                + "".join(row(r, rk_attr(r, i)) for i, r in card_rows(order)) + "</div>")

    best, worst = t, t.iloc[::-1]
    # one-tap Ask questions on the page itself (Dec 25: 115 Contracts visits from X, nobody opened Ask). Each carries its
    # own spec, so it's answered here: instant, free, no Claude. ask_widget wires up any [data-ask] button on the page.
    import ask_widget
    _names = list(t["Player"])
    _picks = [n for n in (t.iloc[-1]["Player"], "Trae Young", "Devin Booker") if n in _names][:2]
    _askq = [(f"Is {n} worth his contract?", {"fact": "contracts", "players": [n]}) for n in _picks]
    _askq.append(("Worst contract in the NBA?", {"fact": "contracts", "direction": "bottom", "top_n": 10}))
    ask_line = ('<p class="sub pv" style="margin: 0; display: flex; flex-wrap: wrap; gap: 8px; align-items: center; font-size: 15px">'
                f'<span style="color: {MUTED}">Ask about any contract:</span>'
                + "".join(f'<button type="button" data-ask="{e(q)}" data-spec="{e(json.dumps(ask_widget._full(sp)))}" style="font: inherit; font-size: 14px; '
                          f'color: {INK}; background: rgba(110,168,255,0.12); border: 1px solid rgba(110,168,255,0.35); border-radius: 999px; '
                          f'padding: 5px 12px; cursor: pointer">{e(q)}</button>' for q, sp in _askq) + "</p>")
    n_rook = int(t["ROOKIE"].sum())
    top, bot = t.iloc[0], t.iloc[-1]
    # contracts the model can't value yet (rookies and deep bench without enough minutes for a rating: Markovic, Bronny
    # James). Listed under the table so "every contract" holds, and shown by the team filter too (Muse, Dec 19)
    unval = ""
    if cy is not None:
        valued = set(t["Player"].map(A.norm_name))
        fix = {"CHO": "CHA", "BRK": "BKN", "PHO": "PHX"}
        rest = []
        for n, g in pay.items():
            if "DEAD" in g:
                g = g[~g["DEAD"].fillna(False).astype(bool)]               # dead money (waived players) isn't a contract to value
            if n in valued or not len(g) or g["SEASON"].iloc[0] != SEASON or "(waived)" in str(g["Player"].iloc[0]):
                continue
            r0 = g.iloc[0]
            rest.append((r0["Player"], fix.get(r0["Tm"], r0["Tm"]), r0["Salary"] / 1e6, g["SEASON"].iloc[-1], len(g)))
        rest.sort(key=lambda x: -x[2])
        if rest:
            ucols = "minmax(0, 1fr) 90px 90px"
            unval = (f'<div style="margin-top: 18px">{section_head(f"Not valued yet ({len(rest)})", "Under contract, but without enough minutes this season for a rating, so no Worth or Value yet: mostly rookies and the end of the bench")}'
                     f'<div role="table" class="tbl" aria-label="Contracts not valued yet"><div role="row" class="trow thead" style="grid-template-columns: {ucols}">'
                     f'<span role="columnheader">Player</span><span role="columnheader" class="r">Paid now</span><span role="columnheader" class="r">Through</span></div>'
                     + "".join(f'<div role="row" class="trow body" data-team="{tm}" style="grid-template-columns: {ucols}">{name_cell(n, tm)}'
                               f'<span role="cell" class="num r" style="color: {DIM}">{money(sal)}</span>'
                               f'<span role="cell" class="num r" style="color: {MUTED}">{thru}</span></div>' for n, tm, sal, thru, _ in rest)
                     + "</div></div>")
    teams = sorted(t["TEAM"].unique(), key=team_name)
    opts = "".join(f'<option value="{x}">{e(team_name(x))}</option>' for x in teams)
    team_tot = t.groupby("TEAM")["SEASON_VALUE_M"].sum().sort_values(ascending=False)
    h = f"{last_name(top['Player'])} has the best contract in the league"
    # the headline and count follow "Hide rookie deals" (Muse, Dec 24: Wembanyama stayed "best" with rookie deals hidden)
    vet = t[~t["ROOKIE"]]
    top2 = vet.iloc[0] if len(vet) else top
    h2 = f"{last_name(top2['Player'])} has the best contract in the league that isn't a rookie deal"
    shown = lambda r: rnd(r["WORTH_FULL_M"] + r["RESIGN_M"]) - rnd(r["OWED_FULL_M"])      # the Value his row shows
    rights = f", {money(top['RESIGN_M'])} of it the edge of holding his rights when it ends" if top["RESIGN_M"] >= 1 else ""
    sub = (f"{show(top['Player'])} is worth {money(shown(top))} more than he's paid over his deal{rights}. "
           f"At the other end, {show(bot['Player'])} is {money(shown(bot))} under water.")
    rights2 = f", {money(top2['RESIGN_M'])} of it the edge of holding his rights when it ends" if top2["RESIGN_M"] >= 1 else ""
    sub2 = (f"{show(top2['Player'])} is worth {money(shown(top2))} more than he's paid over his deal{rights2}. "
            f"At the other end, {show(bot['Player'])} is {money(shown(bot))} under water.")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
{share_meta(h, sub, "contracts.html", eyebrow="Contract value")}
<title>NBA Contract Value Rankings {SEASON} · Nothing But Numbers</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&amp;family=JetBrains+Mono:wght@500&amp;display=swap" rel="stylesheet">
<style>{CSS}
select{{background:#15171C;color:#EEF0F3;border:1px solid #23262D;border-radius:6px;padding:6px 10px;font:inherit;font-size:13px}}
.hide{{display:none !important}}
[data-x]{{display:none !important}}
.norook [data-x]{{display:grid !important}}
.norook [data-rook]{{display:none !important}}
.tbl .who{{white-space:normal !important;overflow:visible !important;text-overflow:clip !important;hyphens:auto;-webkit-hyphens:auto;overflow-wrap:anywhere}}
.cut{{display:none !important}}
.tview .pv{{display:none !important}}
.tcap{{cursor:default !important}}
@media (max-width:600px){{.tcap,#teams .thead{{grid-template-columns:86px 22px 68px minmax(0,1fr) !important;gap:6px !important;font-size:12.5px}}.tcap>:nth-child(n+5),#teams .thead>:nth-child(n+5){{display:none}}.tcap .ptax{{display:block !important}}#teams .hdl{{display:none}}#teams .hds{{display:inline !important}}.tcap .ptax{{white-space:nowrap;font-size:11px !important}}.tcap .who{{overflow-wrap:normal !important;hyphens:none !important;-webkit-hyphens:none !important}}.tcap .opn{{display:none !important}}.tcap .opd{{display:inline !important}}}}
.tcap .opd{{display:none}}
.tbl .trow.body{{cursor:pointer}}
.tdet{{font-size:12.5px;line-height:1.5;color:#A3A8B2;padding:8px 10px 12px 30px;border-bottom:1px solid #23262D;background:rgba(110,168,255,0.05)}}
.tdet b{{color:#EEF0F3;font-weight:500}}
#showall{{font:inherit;font-size:14px;color:#EEF0F3;background:transparent;border:1px solid #23262D;border-radius:999px;padding:8px 16px;cursor:pointer;align-self:flex-start}}
.tcard .trow{{grid-template-columns:30px minmax(0,1fr) 44px 70px 70px 74px !important}}
.tcard .trow>:nth-child(3),.tcard .trow>:nth-child(5),.tcard .trow>:nth-child(6){{display:none}}
@media (max-width:600px){{.tcard .trow{{grid-template-columns:22px minmax(0,1fr) 34px 54px 54px 62px !important}}.rookl{{flex-wrap:wrap;row-gap:2px !important}}.rookl>span{{flex-basis:100%;padding-left:24px}}}}</style>
</head>
<body>
<div class="page"><div class="wrap">
{nav("contracts")}
<header class="hero" style="display: flex; flex-direction: column; gap: 14px">
<div style="font-size: 12px; letter-spacing: 0.12em; text-transform: uppercase; color: {DIM}">Contract value · {SEASON} · games through {day(d['today'])}</div>
<h1 data-off="{e(h)}" data-on="{e(h2)}">{e(h)}</h1>
<p data-off="{e(sub)}" data-on="{e(sub2)}" style="margin: 0; font-size: 19px; line-height: 1.5; max-width: 720px; color: {MUTED}">{e(sub)}</p>
<div role="tablist" aria-label="Show" id="ctabs" style="display: flex; gap: 8px"><button type="button" role="tab" class="pill on" data-v="pv" aria-selected="true">Players</button><button type="button" role="tab" class="pill" data-v="tv" aria-selected="false">Teams vs the cap</button></div>
<p class="pv" style="margin: 0; font-size: 15px"><a href="#every" style="color: {INK}; text-decoration: underline">Pick a team to see its contracts</a></p>
<style>#ctabs .pill.on,#by .pill.on{{color:#EEF0F3;border-color:#6EA8FF;background:rgba(110,168,255,.12)}}</style><div class="views pv" role="group" aria-label="Rank contracts by" id="by" style="display: flex; gap: 8px; align-items: center"><span class="sub" style="font-size: 14px">Rank by</span><button type="button" class="pill on" data-by="tv">Total value</button><button type="button" class="pill" data-by="pv">Per season</button></div>
<label class="sub rookl pv" style="display: flex; gap: 8px; align-items: center; font-size: 15px; cursor: pointer"><input type="checkbox" id="norook" style="width: 16px; height: 16px; accent-color: #6EA8FF"> Hide rookie deals <span style="color: {DIM}">({n_rook}: first-round picks from the last four drafts, and second-rounders still on their first cheap deal; players past their first deal, on an extension, stay)</span></label>
{ask_line}
</header>
{team_cap_section()}
<section class="grid2 pv">
<div class="card">{section_head("Best contracts", "Most value over what they’re owed, counting this whole season. Paid / yr and Worth / yr: this season → the average per season after it. Worth also counts holding his rights after the deal, which is why young stars run so high. Under Value: the same per year, so a 2-year deal and a 6-year deal compare fairly")}{card_tbl(best, "Best contracts")}</div>
<div class="card">{section_head("Worst contracts", "Owed the most beyond what they’re worth, counting this whole season. Paid / yr and Worth / yr: this season → the average per season after it. “If healthy” under a Value: what it would be if he played as often as a healthy player, for regulars we expect to miss a lot of games")}{card_tbl(worst, "Worst contracts")}</div>
</section>
<section class="card pv" id="every" style="gap: 14px">
<div style="display: flex; flex-wrap: wrap; justify-content: space-between; align-items: end; gap: 12px">
{section_head("Every contract", f"Every player we can value ({len(t)}), by value (contracts too new to value are listed below). This whole season counts, through the end of the deal. The trade machine counts only what’s left from today, so its numbers differ")}
<label class="sub" style="display: flex; gap: 8px; align-items: center">Team <select id="team"><option value="">All teams</option>{opts}</select></label>
</div>
<p class="foot" id="teamsum"></p>
<p class="foot" data-off="" data-on="Rookie deals hidden: {len(vet)} contracts shown, renumbered."></p>
<p class="foot" style="margin: 0">Tap any row for its salary by season, option years and what Worth counts.</p>
{tbl(t, "Every contract", lambda r: f' data-team="{r["TEAM"]}"' + rk_attr(r))}
<button type="button" id="showall">Show all {len(t)} contracts</button>
<div id="unval">{unval}</div>
</section>
<section class="side pv" style="max-width: 760px">
<p><span style="color: {INK}">What Value means.</span> A player's projected worth over his contract, from the start of this
season to the end of the deal, minus what he's paid over the same seasons, plus the edge of holding his rights when it ends.
Worth prices the wins his rating and minutes add at what wins cost on the market, with extra for moving a team's title odds,
since concentrated talent matters more than the same wins spread around. The projection ages him and counts how often he misses
games; known injuries come off this season, and a player who has stepped away and isn't expected back counts for nothing. Each season is in its own dollars, the way contracts are quoted.</p>
<p><span style="color: {INK}">Reading a row.</span> Worth − Owed = Value. Years is how many seasons the deal covers, this one
included. An option year counts only if we expect it to be used: a player option when it pays him more than he'd get on the
market (Anthony Davis), a team option when it's a bargain. Tap a row (or hover over Years) for an option left out. Paid / yr and Worth / yr show this season, then the average per season after it, so a rookie deal and the extension
that follows aren't blended into one number: this season plus the later average times the later years gives the total. Worth
includes the edge of holding his rights when the deal ends, which is why young stars on rookie deals run so high; Worth / yr
leaves it out. Tap a row to see that piece and the salary in each season. A rookie deal or a bargain
contract runs high; a max deal for a player past his peak runs negative. Value isn't a verdict on the player: a negative contract
can still belong to a very good player. The <a href="trade.html" style="text-decoration: underline">trade machine</a> counts only
from today on, since a trade moves only what's left of a deal.</p>
</section>
<footer style="font-size: 12px; color: {DIM}; line-height: 1.6; border-top: 1px solid {LINE}; padding-top: 20px">
Salaries and contract years from public contract data; ratings from this site's player model. Games through {day(d['today'])}.</footer>
</div></div>
<script>
const TOT = {{{",".join(f'"{k}":{v:.0f}' for k, v in team_tot.items())}}};
const RK = {{{",".join(f'"{k}":"{ordinal(i + 1)[0]}"' for i, k in enumerate(team_tot.index))}}};
const NAMES = {{{",".join(f'"{x}":"{team_name(x)}"' for x in teams)}}};
const NR = document.getElementById("norook");
NR.addEventListener("change", () => {{
  document.body.classList.toggle("norook", NR.checked);
  document.querySelectorAll("[data-on]").forEach(x => {{ x.textContent = NR.checked ? x.dataset.on : x.dataset.off; }});
  document.querySelectorAll(".tcard, #every [role=table]").forEach(tb => {{ let k = 0;
    tb.querySelectorAll(".trow.body").forEach(r => {{ const c = r.firstElementChild; if (!c.dataset.n) c.dataset.n = c.textContent;
      if (getComputedStyle(r).display !== "none") k++; c.textContent = NR.checked ? k : c.dataset.n; }}); }});
}});
// the full list is 425 rows (Dec 27, Muse: tall tables on phones): the top 25 until "Show all" or a team is picked
let ALL = false;
function clip() {{
  const every = document.querySelector('#every [role=table]'), team = document.getElementById("team").value, open = ALL || !!team;
  let k = 0;
  every.querySelectorAll(".trow.body").forEach(r => {{ r.classList.remove("cut"); if (open || r.classList.contains("hide")) return;
    if (getComputedStyle(r).display === "none") return; k++; if (k > 25) r.classList.add("cut"); }});
  document.querySelectorAll('#every .tdet').forEach(x => {{ if (x.previousElementSibling && x.previousElementSibling.classList.contains("cut")) x.remove(); }});
  document.getElementById("showall").hidden = open;
  document.getElementById("unval").classList.toggle("cut", !open);
}}
document.getElementById("showall").addEventListener("click", () => {{ ALL = true; clip(); }});
NR.addEventListener("change", clip);
// rank by total value or by value per season (Dec 27 TODO: the worst per season isn't the worst in total; a long deal
// piles up). Read from each row's own cells, so the page and the builder share one copy of this
const BYB = document.getElementById("by"), CARDS = [...document.querySelectorAll(".tcard")], CARD0 = CARDS.map(c => c.innerHTML);
const num = t => {{ const m = String(t).replace(/[\u2212\u2013]/g, "-").replace(/[^0-9.\-]/g, ""); return m ? +m : 0; }};
const EVERY = document.querySelector('#every [role=table]');
EVERY.querySelectorAll(".trow.body").forEach((r, i) => {{ const c = r.children, v = num(c[8].firstChild.textContent), y = Math.max(1, parseInt(c[3].textContent) || 1);
  r.dataset.tv = v; r.dataset.pv = v / y; r.dataset.o = i; }});
function rankBy(by) {{
  document.querySelectorAll(".tdet").forEach(x => x.remove());
  const rows = [...EVERY.querySelectorAll(".trow.body")].sort((a, b) => by === "pv" ? b.dataset.pv - a.dataset.pv : a.dataset.o - b.dataset.o);
  rows.forEach((r, i) => {{ EVERY.appendChild(r); const c = r.firstElementChild; c.textContent = i + 1; c.dataset.n = i + 1; }});
  CARDS.forEach((tb, k) => {{
    if (by !== "pv") {{ tb.innerHTML = CARD0[k]; return; }}
    const hd = tb.querySelector(".thead").outerHTML, list = k === 0 ? rows : rows.slice().reverse();
    let vet = 0; const keep = [];
    list.forEach((r, i) => {{ if (i >= 15 && vet >= 15) return; if (i < 15 || !r.dataset.rook) keep.push([i, r]); vet += !r.dataset.rook; }});
    tb.innerHTML = hd; keep.forEach(([i, r]) => {{ const x = r.cloneNode(true); delete x.dataset.team; x.classList.remove("hide", "cut");
      if (i >= 15) x.dataset.x = "1"; x.firstElementChild.textContent = i + 1; x.firstElementChild.dataset.n = i + 1; tb.appendChild(x); }});
  }});
  CARDS.forEach(tb => {{ const h = tb.closest(".card").querySelector("h2"); if (!h) return; if (!h.dataset.tot) h.dataset.tot = h.textContent; h.textContent = h.dataset.tot + (by === "pv" ? " per season" : ""); }});
  BYB.querySelectorAll("button").forEach(b => b.classList.toggle("on", b.dataset.by === by));
  NR.dispatchEvent(new Event("change"));
}}
BYB.addEventListener("click", ev => {{ const b = ev.target.closest("button[data-by]"); if (b) rankBy(b.dataset.by); }});
// tap a row: the details that were hover-only (Dec 27, Muse: nothing hovers on a phone)
document.querySelectorAll('.tbl').forEach(tb => tb.addEventListener("click", ev => {{
  if (ev.target.closest("a")) return;
  const r = ev.target.closest(".trow.body"); if (!r || !tb.contains(r)) return;
  const nx = r.nextElementSibling; if (nx && nx.classList.contains("tdet")) {{ nx.remove(); return; }}
  const hd = tb.querySelector(".thead"), cells = [...r.children];
  const tips = [...r.querySelectorAll("[title]")].map(c => {{ const top = cells.find(x => x === c || x.contains(c)), h = hd && top ? hd.children[cells.indexOf(top)] : null;
    return [h ? h.textContent.trim() : "", c.getAttribute("title")]; }}).filter(x => x[1]);
  if (!tips.length) return;
  const d = document.createElement("div"); d.className = "tdet";
  const esc = t => t.replace(/[<>&]/g, c => ({{"<": "&lt;", ">": "&gt;", "&": "&amp;"}})[c]);
  d.innerHTML = tips.map(x => "<div>" + (x[0] ? "<b>" + esc(x[0]) + "</b> " : "") + esc(x[1]) + "</div>").join("");
  r.after(d);
}}));
document.getElementById("team").addEventListener("change", ev => {{
  const v = ev.target.value, rows = document.querySelectorAll('[data-team]');
  rows.forEach(r => r.classList.toggle("hide", v && r.dataset.team !== v));
  clip();
  const n = TOT[v], s = document.getElementById("teamsum");
  s.textContent = v ? `${{NAMES[v]}} contracts add up to ${{n >= 0 ? "+" : "−"}}$${{Math.abs(n).toLocaleString()}}M, ${{RK[v]}} of 30.` : "";
}});
clip();
// Players / Teams tabs (Dec 28): #teams opens the second one, so it can be linked
const TABS = document.getElementById("ctabs"), TV = document.getElementById("teams");
function view(v) {{
  document.body.classList.toggle("tview", v === "tv"); TV.hidden = v !== "tv";
  TABS.querySelectorAll("button").forEach(b => {{ const on = b.dataset.v === v; b.classList.toggle("on", on); b.setAttribute("aria-selected", on); }});
}}
TABS.addEventListener("click", ev => {{ const b = ev.target.closest("button[data-v]"); if (!b) return; view(b.dataset.v);
  history.replaceState(null, "", b.dataset.v === "tv" ? "#teams" : location.pathname + location.search); }});
if (location.hash === "#teams") view("tv");
</script>
</body>
</html>
"""


# ---------------------------------------------------------------- what changed today

STANDINGS_HISTORY = ROOT / "data" / "standings_history.parquet"
CHANGE_RACES = {"MVP": "MVP", "Defensive Player of the Year": "DPOY", "Rookie of the Year": "Rookie of the Year",
                "Most Improved (win)": "Most Improved", "Sixth Man of the Year": "Sixth Man", "Clutch Player of the Year": "Clutch",
                "All-NBA": "All-NBA", "All-Defensive": "All-Defensive", "All-Star": "All-Star", "All-Rookie": "All-Rookie"}
WIN_RACES = ("MVP", "All-NBA", "All-Star")    # races where team record moves the odds (not TEAM_RACES: that name is the team pages' list)
CHANGE_MIN_PTS = 0.03       # an award move under 3 points isn't news
CHANGE_MIN_WINS = 0.5       # nor a projection move under half a win
CHANGE_TOP = 6


def _game_lines(since, today):
    """{player: ("20 pts, 13 reb, 6 ast", "1 stl, 1 blk, 11 def reb, 4 deflections")} for the games since the previous
    snapshot: a snapshot is dated by its game night and holds that night's games, so the new ones were played from
    the day after `since` through `today`.
    Exact box scores from the league game log (the master's per-game averages are rounded, so differencing them is off
    by a point or two), deflections and contests from the hustle stats over the same dates. {} if the fetch fails."""
    if since is None:
        return {}
    import sys as _s
    _s.path.insert(0, str(ROOT / "pipeline"))
    import nba_viz_utils  # noqa: F401  (the stats.nba.com headers)
    from nba_api.stats.endpoints import leaguegamelog, leaguehustlestatsplayer
    lo, hi = (pd.Timestamp(since) + pd.Timedelta(days=1)).strftime("%m/%d/%Y"), pd.Timestamp(today).strftime("%m/%d/%Y")
    try:
        g = leaguegamelog.LeagueGameLog(season=SEASON, player_or_team_abbreviation="P", date_from_nullable=lo,
                                        date_to_nullable=hi, timeout=60).get_data_frames()[0]
    except Exception:
        return {}
    try:
        hu = leaguehustlestatsplayer.LeagueHustleStatsPlayer(season=SEASON, date_from_nullable=lo, date_to_nullable=hi,
                                                             timeout=60).get_data_frames()[0].set_index("PLAYER_NAME")
    except Exception:
        hu = pd.DataFrame()
    out = {}
    for n, x in g.groupby("PLAYER_NAME"):
        k = len(x)
        t = x[["PTS", "REB", "AST", "STL", "BLK", "DREB"]].sum()
        tail = f" in {k} games" if k > 1 else ""
        off = [f"{t.PTS} pts", f"{t.REB} reb", f"{t.AST} ast"] + [f"{t[c]} {c.lower()}" for c in ("STL", "BLK") if t[c] >= 3]
        dfn = [f"{t.STL} stl", f"{t.BLK} blk", f"{t.DREB} def reb"]
        if n in hu.index:
            for c, lab in (("DEFLECTIONS", "deflections"), ("CONTESTED_SHOTS", "contests")):
                v = int(hu.at[n, c]) if c in hu.columns and pd.notna(hu.at[n, c]) else 0
                if v:
                    dfn.append(f"{v} {lab}")
        out[n] = (", ".join(off) + tail, ", ".join(dfn) + tail)
    return out


CLUTCH_DAILY = ROOT / "data" / "clutch_daily.parquet"


def _clutch_nights(d, prev, today):
    """{player: what changed in his clutch numbers since prev}: last night's clutch points, minutes and points added,
    from the season totals saved each day (data/clutch_daily.parquet), dated by the last night of games they include;
    "no clutch minutes last night" when they didn't move. Empty until two days are saved, or when the totals run past
    the award day (a build after games, before that night's snapshot)."""
    c = d.get("clutch")
    if c is None or not len(c):
        return {}
    # dated by the last night of games in the totals, not the award day: a build after the night's games and before
    # that night's snapshot used to file the night under the day before, and the next night then saw no change
    try:
        from team_projection import load_games
        g = load_games(SEASON)
        through = pd.to_datetime(g["DATE"]).max().normalize()
    except Exception:
        through = pd.Timestamp(today)
    now = c[["Player", "GP", "MIN", "PTS", "PTS_ADDED"]].assign(DATE=through)
    old = pd.read_parquet(CLUTCH_DAILY) if CLUTCH_DAILY.exists() else now.iloc[:0]
    pd.concat([old[old["DATE"] != through], now], ignore_index=True).to_parquet(CLUTCH_DAILY, index=False)
    before = old.loc[old["DATE"] < through, "DATE"]
    if through != pd.Timestamp(today) or before.empty:       # the lines describe the award day's night, or nothing
        return {}
    was = old[old["DATE"] == before.max()].set_index("Player")
    out = {}
    for r in now.itertuples():
        if r.Player not in was.index:
            continue
        b = was.loc[r.Player]
        dm, dp, da = r.MIN - b["MIN"], int(r.PTS - b["PTS"]), r.PTS_ADDED - b["PTS_ADDED"]
        out[r.Player] = ("no clutch minutes last night" if dm < 0.05 else
                         f"clutch last night: {dp} point{'s' if dp != 1 else ''} in {dm:.0f} min, {da:+.1f} added")
    return out


def _team_results(prev, today):
    """{team: ("won"/"lost", opponent)} for a team's one game after prev through today; teams that played more than
    once (or not at all) are left out."""
    try:
        from team_projection import load_games
        g = load_games(SEASON)
    except Exception:
        return {}
    dt = pd.to_datetime(g["DATE"])
    g = g[(dt > pd.Timestamp(prev)) & (dt <= pd.Timestamp(today))]
    out, seen = {}, {}
    for r in g.itertuples():
        for t, o, won in ((r.HOME, r.AWAY, r.MARGIN > 0), (r.AWAY, r.HOME, r.MARGIN < 0)):
            seen[t] = seen.get(t, 0) + 1
            out[t] = ("won" if won else "lost", o)
    return {t: v for t, v in out.items() if seen[t] == 1}


def what_changed(df, d):
    """Since the previous day: the biggest award moves (with last night's line) and projection moves (with why)."""
    hist, today = d["hist"], d["today"]
    days = sorted(hist["DATE"].unique())
    prev = days[-2] if len(days) > 1 else None
    lines = _game_lines(prev, today)
    ab = pd.read_parquet(A.AWARD_ABSENCES) if A.AWARD_ABSENCES.exists() else pd.DataFrame(columns=["DATE", "Player", "GAMES"])
    ab_now = dict(zip(ab.loc[ab["DATE"] == today, "Player"], ab.loc[ab["DATE"] == today, "GAMES"]))
    ab_prev = dict(zip(ab.loc[ab["DATE"] == prev, "Player"], ab.loc[ab["DATE"] == prev, "GAMES"])) if prev is not None else {}
    injury = {}
    try:                                     # absences set since the last nightly run count now, as in gather()
        import runpy
        injury = dict(runpy.run_path(str(A.OVERRIDES_FILE)).get("INJURY", {}))
        for n, v in A.load_overrides().items():
            if pd.Timestamp(v[1]) > today:
                ab_now[n] = int(v[0])
    except Exception as ex:
        print(f"overrides since the last run not read for the moves ({type(ex).__name__}: {ex})")

    awards = []
    if prev is not None:
        h = hist[hist["AWARD"].isin(CHANGE_RACES) & hist["DATE"].isin([prev, today])]
        w = h.pivot_table(index=["AWARD", "Player"], columns="DATE", values="CHANCE").fillna(0.0)
        w["DELTA"] = w[today] - w[prev]
        full = w.copy()
        clutch = _clutch_nights(d, prev, today)
        conf = d["standings"].set_index("TEAM")["CONF"].to_dict() if d.get("standings") is not None else {}
        w = w[w["DELTA"].abs() >= CHANGE_MIN_PTS].reset_index()
        w = w.reindex(w["DELTA"].abs().sort_values(ascending=False).index).drop_duplicates("Player").head(CHANGE_TOP)
        team = h[h["DATE"] == today].drop_duplicates("Player").set_index("Player")["TEAM"]
        results = _team_results(prev, today)
        for r in w.itertuples():
            n = r.Player
            why = lines.get(n)
            if r.AWARD == "Clutch Player of the Year" and n in clutch:
                why = clutch[n]                      # the clutch race moves on clutch minutes, not the whole game
            elif why is not None:
                why = why[1] if r.AWARD in ("Defensive Player of the Year", "All-Defensive") else why[0]
                # these races count team wins: a strong line can still go down after a loss, so say the result when
                # it points the way he moved (Murray, Dec 17: 33-5-10 in a home loss, All-Star 53% to 48%)
                res = results.get(team.get(n)) if r.AWARD in WIN_RACES else None
                if res and (res[0] == "won") == (r.DELTA > 0):
                    why += f"; {team_name(team.get(n))} {'lost to' if res[0] == 'lost' else 'beat'} the {team_name(res[1])}"
            else:
                why = (f"didn’t play (out {int(ab_now[n])} more game{'s' if int(ab_now[n]) != 1 else ''})" if n in ab_now else "didn’t play")
                # he sat, so the move came from the others in his race (his conference, for All-Star)
                rr = full.loc[r.AWARD].assign(TEAM=lambda x: x.index.map(team))
                if r.AWARD == "All-Star" and conf:
                    rr = rr[rr["TEAM"].map(conf) == conf.get(team.get(n))]
                rr = rr.drop(n, errors="ignore")
                other = rr[rr["DELTA"] < -0.005].sort_values("DELTA") if r.DELTA > 0 else rr[rr["DELTA"] > 0.005].sort_values("DELTA", ascending=False)
                # name only players whose move has its own cause (they played, or they're newly out); a player who
                # also sat was moved by the race too, and naming him would make the reasons point at each other
                other = [o for o in other.index if o in lines or (o in ab_now and o not in ab_prev)][:2]
                if other:
                    def tag(o):
                        mate = ", his teammate," if team.get(o) == team.get(n) and len(other) == 1 else ""
                        return last_name(show(o)) + (" (now out)" if o not in lines else "") + mate
                    names = " and ".join(tag(o) for o in other)
                    why += f"; up as {names} slipped" if r.DELTA > 0 else f"; down as {names} gained"
            awards.append(dict(name=show(n), team=team.get(n, ""), race=CHANGE_RACES[r.AWARD] + (" (any team)" if r.AWARD in ("All-NBA", "All-Defensive", "All-Rookie") else ""),
                               before=float(w.loc[r.Index, prev]),
                               after=float(w.loc[r.Index, today]), why=why))

    standings = []
    st = d.get("standings")
    if st is not None:
        import team_projection as TP
        snap = st[["TEAM", "W", "L", "PROJ_W", "PLAYOFFS"]].assign(DATE=today, MOVES=json.dumps(TP.KNOWN_MOVES, sort_keys=True))
        sh = pd.read_parquet(STANDINGS_HISTORY) if STANDINGS_HISTORY.exists() else snap.iloc[:0]
        sh = pd.concat([sh[sh["DATE"] != today], snap], ignore_index=True)
        sh.to_parquet(STANDINGS_HISTORY, index=False)
        before = sh[sh["DATE"] < today]
        if len(before):
            p_day = before["DATE"].max()
            a, b = before[before["DATE"] == p_day].set_index("TEAM"), snap.set_index("TEAM")
            moves_then, moves_now = json.loads(a["MOVES"].iloc[0]), TP.KNOWN_MOVES
            ro = d.get("roster")
            where = dict(zip(ro["NAME"], ro["TEAM"])) if ro is not None else {}             # after trades
            home = dict(zip(ro["NAME"], ro["HOME_TEAM"])) if ro is not None else {}        # before them
            # injuries are named as a reason only for rotation players: a 3-minute player coming back (Bronny James,
            # Dec 19) moves nothing, and naming him reads as if he did
            mpg = dict(zip(ro["NAME"], ro["MPG"])) if ro is not None else {}
            matters = lambda n: mpg.get(n, NAMED_MPG) >= NAMED_MPG
            dw = (b["PROJ_W"] - a["PROJ_W"].reindex(b.index)).dropna()
            for t in dw.abs().sort_values(ascending=False).index:
                why = []
                gw, gl = int(b.at[t, "W"] - a.at[t, "W"]), int(b.at[t, "L"] - a.at[t, "L"])
                up = b.at[t, "PROJ_W"] >= a.at[t, "PROJ_W"]
                against = []                                  # reasons that pull the other way: "despite ..."
                if gw or gl:
                    why.append("won" if (gw, gl) == (1, 0) else "lost" if (gw, gl) == (0, 1) else f"went {gw}–{gl}")
                    if (gw > gl) != up and gw != gl:
                        against.append(why.pop())
                ins = [last_name(show(n)) for n, to in moves_now.items() if moves_then.get(n) != to and to == t]
                outs = [last_name(show(n)) for n, to in moves_now.items() if moves_then.get(n) != to and to != t and home.get(n) == t]
                if ins or outs:
                    why.append(f"traded {', '.join(outs) or 'nothing'} for {', '.join(ins) or 'nothing'}")
                ab_then = dict(zip(ab.loc[ab["DATE"] == p_day, "Player"], ab.loc[ab["DATE"] == p_day, "GAMES"]))
                if (ab["DATE"] == p_day).any():                       # injuries only when that day's list was saved
                    for n, g in ab_now.items():
                        if where.get(n) == t and n not in ab_then and matters(n):
                            left_t = 82 - int(b.at[t, "W"] + b.at[t, "L"])
                            what = "now out for the season" if int(g) >= left_t else f"now out {int(g)} more game{'s' if int(g) != 1 else ''}"
                            (against if up else why).append(f"{show(n)} {what}" + (f" ({injury[n]})" if n in injury else ""))
                    for n in ab_then:
                        if where.get(n) == t and n not in ab_now and matters(n):
                            (why if up else against).append(f"{show(n)} no longer listed out")
                    # still out, but the expected absence changed by more than the day's games count it down
                    # (Kawhi Leonard, Dec 17: 11 more games to 36 after knee surgery read as "results around the league")
                    for n, g in ab_now.items():
                        if where.get(n) == t and n in ab_then and matters(n):
                            left = ab_then[n] - (gw + gl)
                            if g - left >= 3:
                                (against if up else why).append(f"{show(n)} now out {int(g)} more games (was {int(ab_then[n])})")
                            elif left - g >= 3:
                                (why if up else against).append(f"{show(n)} due back sooner: {int(g)} more game{'s' if int(g) != 1 else ''} (was {int(ab_then[n])})")
                standings.append(dict(team=t, name=team_name(t), before=float(a.at[t, "PROJ_W"]), after=float(b.at[t, "PROJ_W"]),
                                      record=f'{int(b.at[t, "W"])}–{int(b.at[t, "L"])}',
                                      why=(", ".join(why) or "results around the league") + (f", despite {' and '.join(against)}" if against else "")))
    every = {x["team"]: x for x in standings}                                    # each team's own move, for its page
    standings = [x for x in standings if abs(x["after"] - x["before"]) >= CHANGE_MIN_WINS][:CHANGE_TOP]
    return dict(since=prev, awards=awards, standings=standings, teams=every)


STYLE_SHOW = 8              # teams in the "plays differently" section
STYLE_IMAGE = 5             # of them in its saved picture (three lines each)


def style_card(d):
    """Which teams play most differently from last season: style only (shot diet, pace, play types, rebounding,
    turnovers), each stat in standard deviations within its season (coaches.style_changes). Results are left out:
    they mostly follow the players."""
    st = d.get("style")
    if st is None or not len(st):
        return ""
    lab = st.attrs.get("labels", {})
    def plain(k, z):                             # the same words, for the saved picture
        name = lab.get(k, k).replace(" (lower is better)", "")
        size = "way " if abs(z) >= 2.5 else "" if abs(z) >= 1.5 else "a bit "
        return f'{name[0].upper() + name[1:]} {"▲" if z > 0 else "▼"} {size}{"up" if z > 0 else "down"}'
    def word(k, z):
        name = lab.get(k, k).replace(" (lower is better)", "")
        size = "way " if abs(z) >= 2.5 else "" if abs(z) >= 1.5 else "a bit "
        return f'{e(name[0].upper() + name[1:])} <span style="color: {INK}">{"▲" if z > 0 else "▼"} {size}{"up" if z > 0 else "down"}</span>'
    rows, img = [], []
    for t, r in st.head(STYLE_SHOW).iterrows():
        z = r.drop(["CHANGE", "BIGGEST"]).dropna().astype(float)
        top3 = z.reindex(z.abs().sort_values(ascending=False).index[:3])
        img.append(dict(name=team_name(t), team="", v=f"{r['CHANGE']:.1f}", val=round(float(r["CHANGE"]), 2), more=[],
                        note=[plain(k, v) for k, v in top3.items()]))
        top = z.reindex(z.abs().sort_values(ascending=False).index[:3])
        rows.append(f'<div class="chg"><div style="display: flex; justify-content: space-between; gap: 12px">'
                    f'<a href="{team_file(t)}" class="tlink" style="font-weight: 600">{e(team_name(t))}</a>'
                    f'</div>'   # no "SDs of change" number: the order already says who changed most (user, Dec 26)
                    f'<div class="sub" style="margin-top: 4px; line-height: 1.6">{"<br>".join(word(k, v) for k, v in top.items())}</div></div>')
    lead = st.index[0]
    spec = dict(race="Play style · change since last season", accent=STANDINGS_ACCENT, through=f"Games through {day(d['today'])}",
                head=f"The {team_name(lead)} play the most differently this year",
                sub="The biggest changes in style since last season: shot diet, pace, play types, rebounding, turnovers. "
                    "Change is in standard deviations against the league: 1 is a big shift.",
                unit="Change (SDs)", cols=[], flat=False, noteSize=27, rows=img[:STYLE_IMAGE])
    spec_js = json.dumps(spec, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    return (f'<section class="card" id="style" style="gap: 12px; scroll-margin-top: 80px"><style>.chg{{padding:10px 0;border-top:1px solid {LINE}}}@media(max-width:600px){{.chgg{{grid-template-columns:1fr 1fr !important;column-gap:16px !important}}.chgt{{flex-direction:column;gap:2px !important}}.chgt>div:last-child{{text-align:left !important;white-space:normal !important}}}}</style>'
            f'<div style="display: flex; justify-content: space-between; align-items: flex-start; gap: 12px">'
            f'{section_head("Who plays differently this year", f"The {STYLE_SHOW} biggest changes in style since last season: shot diet, pace, play types, rebounding, turnovers. Not results, which mostly follow the players")}'
            f'{save_button("saveStyle")}</div>'
            f'<script>const STYLE_IMG = {spec_js};</script>'
            f'<div style="display: grid; grid-template-columns: repeat(auto-fill, minmax(240px, 1fr)); column-gap: 28px">{"".join(rows)}</div>'
            f'<p class="foot" style="margin: 0">Each stat is compared with the rest of the league in the same season, so a league-wide trend '
            f'doesn’t count as a change. “Way” is a move of 2.5 standard deviations or more. Early in a season a few games move these a lot.</p></section>')


CHANGE_STRIP = 3            # lines in the "Today" summary at the top of the homepage


def changes_strip(d):
    """The day's biggest moves in a few plain lines under the homepage headline: two award moves and the biggest
    projection move (or three award moves). The full panels (changes_card) have the reasons."""
    c = d.get("changes") or {}
    aw, st = list(c.get("awards") or []), list(c.get("standings") or [])
    pick = aw[:CHANGE_STRIP - 1] + st[:1] if st else aw[:CHANGE_STRIP]
    pick = (pick + aw[len(pick):])[:CHANGE_STRIP] if len(pick) < CHANGE_STRIP else pick
    if not pick:
        return ""
    lines = []
    for it in pick:
        up = it["after"] >= it["before"]
        a = f'<span style="color: {"#34D399" if up else "#F6AD55"}">{"▲" if up else "▼"}</span>'
        who = f'<a href="{player_href(it["name"], it["team"])}" class="tlink" style="color: {INK}; font-weight: 600">{e(it["name"])}</a>'
        if "race" in it:
            what = f'{e(it["race"])} <span class="num" style="color: {INK}">{pct(it["before"])[0]} → {pct(it["after"])[0]}</span>'
        else:
            what = f'projected <span class="num" style="color: {INK}">{it["before"]:.1f} → {it["after"]:.1f}</span> wins'
        lines.append(f'<li>{a} {who} {what}</li>')
    span = f'{day(pd.Timestamp(c["since"]))} → {day(d["today"])}' if c.get("since") is not None else "since yesterday"
    return (f'<div style="display: flex; flex-direction: column; gap: 6px; border-left: 2px solid {LINE}; padding-left: 14px">'
            f'<div style="font-size: 12px; letter-spacing: 0.12em; text-transform: uppercase; color: {DIM}">What changed: {e(span)}</div>'
            f'<ul style="margin: 0; padding: 0; list-style: none; display: flex; flex-direction: column; gap: 4px; font-size: 15px; color: {MUTED}">{"".join(lines)}</ul>'
            + _night_teaser() +
            f'<div style="display: flex; gap: 16px; flex-wrap: wrap; font-size: 13px">'
            + (f'<span style="color: {DIM}">Why: <a href="#changes" style="color: {MUTED}; text-decoration: underline">award odds</a> · '
               f'<a href="standings.html#proj-moves" style="color: {MUTED}; text-decoration: underline">projections</a></span>'
               if any("race" not in it for it in pick) else
               f'<a href="#changes" style="color: {DIM}; text-decoration: underline">Why they moved</a>')
            + '</div></div>')


def changes_card(d, which):
    """The panel: which = "awards" or "standings". Empty string when there's nothing to say."""
    c = d.get("changes") or {}
    items = c.get(which) or []
    if not items:
        return ""
    def arrow(up):
        return f'<span style="color: {"#34D399" if up else "#F6AD55"}">{"▲" if up else "▼"}</span>'
    rows = []
    for it in items:
        up = it["after"] >= it["before"]
        if which == "awards":
            head = (f'{arrow(up)} <a href="{player_href(it["name"], it["team"])}" class="tlink" style="font-weight: 600">{e(it["name"])}</a> '
                    f'{team_tag(it["team"])}')
            num = f'{e(it["race"])} <span class="num">{pct(it["before"])[0]} → {pct(it["after"])[0]}</span>'
        else:
            head = (f'{arrow(up)} <a href="{team_file(it["team"])}" class="tlink" style="font-weight: 600">{e(it["name"])}</a> '
                    f'<span style="color: {DIM}; font-size: 12px">{it["record"]}</span>')
            num = f'<span class="num">{it["before"]:.1f} → {it["after"]:.1f} wins</span>'
        rows.append(f'<div class="chg"><div class="chgt" style="display: flex; justify-content: space-between; gap: 12px"><div>{head}</div>'
                    f'<div style="text-align: right; color: {MUTED}; font-size: 13px; white-space: nowrap">{num}</div></div>'
                    f'<div class="sub" style="margin-top: 4px; line-height: 1.45">{e(it["why"])}</div></div>')
    span = f'{day(pd.Timestamp(c["since"]))} → {day(d["today"])}' if c.get("since") is not None else ""
    title = "Award moves" if which == "awards" else "Projection moves"
    sub = (f"Biggest changes, {span}, with last night’s line" if which == "awards"
           else f"Biggest changes in projected wins since the day before, and why")
    return (f'<section class="card" style="gap: 12px"><style>.chg{{padding:10px 0;border-top:1px solid {LINE}}}@media(max-width:600px){{.chgg{{grid-template-columns:1fr 1fr !important;column-gap:16px !important}}.chgt{{flex-direction:column;gap:2px !important}}.chgt>div:last-child{{text-align:left !important;white-space:normal !important}}}}</style>{section_head("What changed last night · " + title, sub)}'
            f'<div class="chgg" style="display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); column-gap: 32px">{"".join(rows)}</div></section>')

# The trade machine's wins estimate, run in the browser: a player who leaves hands his minutes to his old team's
# bench, one who arrives takes them from his new team's bench, so a team's change in strength is
# 5 x minutes x (rating - bench rating) / 240, and wins = TRADE_K x that x games left. "Bench" is the minutes-weighted
# rating of everyone past a team's top 7 in minutes. TRADE_K was fit (Dec 10, 2026) to team_projection's full answer for
# 28 random trades (r 0.92, typical miss 0.5 wins) and held up on star trades (Jokic to BKN: -9.4 / +8.0 actual,
# -8.6 / +8.3 estimated). Refit if the projection changes: scratchpad tm_cal.py / tm_fit.py did it.
TRADE_K = 0.0259
TRADE_BENCH_AFTER = 7
# How teams have actually priced picks against prime-age players: trade_calibration.calibration_fit over 222 two-team
# trades (Jul 2020 - Jun 2026), refit Dec 30, 2026 after draft_picks began charging rookie salary every season (pick
# values ~11% lower): picks 0.10 of model value (90% interval -0.07 to 0.21; was 0.08). The trade machine's "as teams
# trade them" view multiplies every pick by this. Refit when the pick model or the trade data change.
PICK_MARKET_WEIGHT = 0.10


def cba_data():
    """The 2023 CBA's trade rules for the trade machine, from trade_fit (2026-27 cap, tax and aprons as the league set
    them; the matching band grows with the cap; HARD_CAPS: teams that triggered one can't go above that apron this
    season). Payroll: everyone a team pays this season in the contract data (trade_fit's PAYROLL_M). Left out: roster
    size (some teams' lists carry two-way and waived deals) and when a player signed (not in the data)."""
    import team_projection as TP
    import trade_fit as F
    import trade_value as T
    from bbref_stats import fetch_contracts, name_key
    c = fetch_contracts()
    c = c[c["SEASON"] == SEASON].assign(TEAM=lambda x: x["Tm"].replace(T.BBR_TEAM))
    moved = {name_key(n): t for n, t in TP.KNOWN_MOVES.items()}            # trades the contract data doesn't have yet
    c["TEAM"] = c["Player"].map(name_key).map(moved).fillna(c["TEAM"])
    pay = (c.groupby("TEAM")["Salary"].sum() / 1e6).round(4).to_dict()      # a trade can miss by $100K: no rounding
    import cap_fixes as X                                                  # the aprons also count bonuses unlikely to be earned
    for t, v in X.APRON_EXTRA.items():                                     # minimum-contract charges count everywhere
        pay[t] = round(pay.get(t, 0.0) + v / 1e6, 4)
    on = dict(zip(c["Player"], c["TEAM"]))
    extra = pd.Series(dtype=float)
    for n, v in X.BONUSES.items():
        if n in on:
            extra[on[n]] = extra.get(on[n], 0.0) + v
    return dict(extra=(extra / 1e6).round(4).to_dict(),
                cap=round(F.CAP_M, 3), tax=F.TAX_M, apron1=F.FIRST_APRON_M, apron2=F.SECOND_APRON_M, band=round(F.BAND_M, 3),
                pay=pay, hard=F.HARD_CAPS, tpe=_live_exceptions(X))


def unrated_players(df, tv, years, teams):
    """Trade machine rows for players under contract the rating model has nothing on (rookies who have barely played):
    value None, shown as "not rated". Left out: money still owed to players who are gone (no NBA game this season or
    last, or a cap charge below the rookie minimum)."""
    import trade_value as T
    from bbref_stats import fetch_contracts, name_key
    c = fetch_contracts()
    c = c[(c["SEASON"] == SEASON) & (c["Salary"] >= UNRATED_MIN_SALARY) & ~c["DEAD"]]
    c = c[~c["Player"].map(name_key).isin(set(tv["Player"].map(name_key)))]
    last = df.assign(K=df["PLAYER_NAME"].map(name_key)).groupby("K")["SEASON"].max()
    recent = sorted(df["SEASON"].unique())[-2]
    rows = []
    for _, x in c.iterrows():
        k, team = name_key(x["Player"]), T.BBR_TEAM.get(x["Tm"], x["Tm"])
        if team not in teams or last.get(k, recent) < recent:
            continue
        y = years[(years["BBR_ID"] == x["BBR_ID"]) & (years["OPTION"].fillna("") == "")]["SEASON"] if years is not None else []
        rows.append([x["Player"], team, None, None, round(x["Salary"] / 1e6, 4), str(max([SEASON, *y]))[-2:], 0.0, 0.0, 0, 0])
    return rows


UNRATED_MIN_SALARY = 1.3e6          # the rookie minimum is $1.36M in 2026-27


def trade_data(model, df, proj, d):
    """Everything trade.html needs, small enough to embed: players under contract, each team's picks, games left."""
    from draft_picks import slot_values, pick_odds
    from pick_ownership import holdings_for
    from trade_machine import SALARY_MATCH, SALARY_CUSHION_M
    from trade_value import NOT_RETURNING
    ro, st, tv = d["roster"], d["standings"].set_index("TEAM"), d["contracts"]
    curve = _quiet(slot_values, model, df, verbose=False)
    odds = _quiet(pick_odds, proj, df, absences=dict(A.KNOWN_ABSENCES))
    hold = _quiet(holdings_for, curve, odds, proj)
    left = (82 - st["W"] - st["L"]).clip(lower=0)
    bench = {}
    for t, g in ro.groupby("TEAM"):
        b = g.sort_values("MPG", ascending=False).iloc[TRADE_BENCH_AFTER:]
        bench[t] = float(np.average(b["R"], weights=b["MPG"].clip(lower=0.1))) if len(b) else float(g["R"].min())
    r = ro.drop_duplicates("NAME").set_index("NAME")
    players = []
    for _, p in tv.iterrows():
        n = p["Player"]
        on = n in r.index
        team = r.at[n, "TEAM"] if on else p["TEAM"]                 # after KNOWN_MOVES: a traded player is on his new team
        if team not in st.index:
            continue
        players.append([show(n), team, int(p["AGE"]) if pd.notna(p["AGE"]) else None, round(float(p["TRADE_VALUE_M"]), 1),
                        round(float(p["SALARY_NOW_M"]), 4), str(p["THROUGH"])[-2:],
                        round(float(r.at[n, "R_MOVED"]), 2) if on else 0.0,    # last season and this one: he'd be changing teams
                        round(float(r.at[n, "MPG"]), 1) if on else 0.0,
                        int(r.at[n, "OUT"]) if on else 0, int(n in NOT_RETURNING)])
    players += unrated_players(df, tv, d.get("contract_years"), st.index)
    from cap_fixes import BONUSES
    bonus = {A.norm_name(k): round(v / 1e6, 4) for k, v in BONUSES.items()}
    players = [[*p, bonus[A.norm_name(p[0])]] if A.norm_name(p[0]) in bonus else p for p in players]
    h = hold[(hold["WHICH"] >= 0) & hold["OWNER"].isin(st.index) & hold["VALUE_M"].notna()       # no value: terms unknown
             ].sort_values(["OWNER", "YEAR", "ROUND", "WHICH"])
    # For protections in the browser: where each pick lands (pick number -> chance, the misses left out), drawn the way
    # pick_ownership.value_expr draws it, and what each pick number is worth in each draft. A top-N protection keeps
    # the slots after N; a fallback pick counts for the chance it doesn't convey.
    from pick_ownership import _draws, _eval, _teams_in, _dollars
    from draft_picks import carry_over
    carry = carry_over(proj)
    def where(x):
        if x.EXPR is None:
            return []
        rng = np.random.default_rng(7 + int(x.YEAR) * 10 + int(x.ROUND))
        sl = _eval(x.EXPR, _draws(sorted(_teams_in(x.EXPR)), int(x.YEAR), int(x.ROUND), odds, carry, rng, 4000))
        sl = sl[~np.isnan(sl)].astype(int)
        n, c = np.unique(sl, return_counts=True)
        return [[int(k), round(v / 4000, 4)] for k, v in zip(n, c) if v >= 2]
    picks = {t: [[f"{int(x.YEAR)} {'1st' if x.ROUND == 1 else '2nd'}: {x.READ_AS}", round(float(x.VALUE_M), 1),
                  int(x.YEAR), int(x.ROUND), where(x)] for x in g.itertuples()] for t, g in h.groupby("OWNER")}
    slot_m = {int(y): [round(float(v), 2) for v in _dollars(curve, int(y))] for y in sorted(h["YEAR"].unique())}
    teams = {t: dict(name=team_name(t), w=int(st.at[t, "W"]), l=int(st.at[t, "L"]), proj=round(float(st.at[t, "PROJ_W"]), 1),
                     left=int(left[t]), bench=round(bench.get(t, 0.0), 2), page=team_file(t)) for t in st.index}
    return dict(players=players, picks=picks, slot=slot_m, teams=teams, k=TRADE_K, match=SALARY_MATCH, cushion=SALARY_CUSHION_M,
                pick_w=PICK_MARKET_WEIGHT, cba=cba_data())


def trade_page(d):
    """Pick two teams and what each sends: contract value, salary matching and this season's wins, all in the browser."""
    t = d["trade"]
    # Ask grades trades and builds trade ideas with the same cap rules (Dec 26): the cap numbers, plus each player's bonuses
    (SITE / "ask" / "f").mkdir(parents=True, exist_ok=True)
    (SITE / "ask" / "f" / "cba.json").write_text(json.dumps(dict(t["cba"], match=t["match"], cushion=t["cushion"],
        bon={p[0] + "|" + p[1]: p[10] for p in t["players"] if len(p) > 10 and p[10]}), separators=(",", ":"), ensure_ascii=False))
    data = json.dumps(t, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    h = "Build a trade"
    from trade_deadline import DEADLINES
    start, end = (pd.Timestamp(x) for x in SEASON_DATES)           # pay runs by the day: the share of it left today, and at the deadline
    dl, now = pd.Timestamp(DEADLINES[SEASON]), pd.Timestamp(d["today"]) + pd.Timedelta(days=1)
    left = lambda x: min(max(((end - x).days + 1) / ((end - start).days + 1), 0.0), 1.0)
    SEASON_LEFT, DEADLINE_DAY = (left(now), left(dl) if now <= dl else 0.0), day(dl)
    sub = ("Pick two or three teams and what each sends. Every contract and pick is valued from today on: what it's worth minus what's owed, "
           "and the wins move with the players.")
    order = sorted(t["teams"], key=lambda x: t["teams"][x]["name"])
    opts = "".join(f'<option value="{x}">{e(t["teams"][x]["name"])}</option>' for x in order)
    side = lambda s: f"""<div class="card tside" id="card{s}" style="gap: 12px{'; display: none' if s == 'c' else ''}">
<label class="sub" style="display: flex; gap: 8px; align-items: center">Team {s.upper()} <select id="t{s}">{'<option value="">Pick a team…</option>' if s == 'c' else ''}{opts}</select>{'<button class="pill" id="rm3" style="margin-left: auto">Remove</button>' if s == 'c' else ''}</label>
<p class="foot" id="rec{s}" style="margin: 0"></p>
<div class="pick" id="list{s}"></div></div>"""
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
{share_meta(h, sub, "trade.html", eyebrow="Trade machine", card={"head": "Build any trade. See who wins it."})}
<title>NBA Trade Machine {SEASON}: Salary Cap Checker · Nothing But Numbers</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&amp;family=JetBrains+Mono:wght@500&amp;display=swap" rel="stylesheet">
<style>{CSS}
select{{background:#15171C;color:#EEF0F3;border:1px solid #23262D;border-radius:6px;padding:6px 10px;font:inherit;font-size:13px}}
.pick{{display:flex;flex-direction:column;max-height:460px;overflow-y:auto;border-top:1px solid {LINE};padding-right:12px;scrollbar-gutter:stable}}
.opt{{display:grid;grid-template-columns:18px minmax(0,1fr) 62px 62px;gap:8px;align-items:center;padding:7px 2px;border-bottom:1px solid {LINE};font-size:13px;cursor:pointer}}
.opt:hover{{background:#15171C}}
.opt input{{margin:0;accent-color:#6EA8FF}}
.opt .nm{{white-space:normal;overflow-wrap:anywhere;line-height:1.35}}
.opt .r{{text-align:right}}
.pw[aria-pressed="true"]{{color:{INK};border-color:#6EA8FF;background:rgba(110,168,255,.12)}}
.prot{{display:flex;flex-wrap:wrap;gap:6px 14px;padding:6px 2px 10px 28px;border-bottom:1px solid {LINE};font-size:12px;color:{MUTED}}}
.prot select{{padding:3px 6px;font-size:12px;max-width:230px}}
.grp{{font-size:11px;letter-spacing:.1em;text-transform:uppercase;color:{DIM};padding:12px 2px 4px}}
.res{{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:16px}}
.res .card{{gap:8px}}
.kv{{display:flex;justify-content:space-between;gap:12px;font-size:14px;color:{MUTED}}}
.kv b{{color:{INK};font-weight:600}}
#deal{{display:flex;flex-direction:column;gap:6px;max-width:760px;font-size:16px;line-height:1.45;color:{MUTED}}}#deal[hidden]{{display:none}}#deal b{{color:{INK};font-weight:600}}
.gv{{display:flex;justify-content:flex-end;align-items:center;gap:4px;text-align:right}}
.rm{{all:unset;cursor:pointer;color:{MUTED};font-size:18px;line-height:1;width:32px;height:32px;margin:-6px -10px -6px 0;display:inline-flex;align-items:center;justify-content:center;flex:none;border-radius:6px}}
.rm:hover{{color:{INK}}}.rm:focus-visible{{outline:2px solid #6EA8FF}}
.big{{font-size:32px;font-weight:700;letter-spacing:-0.02em}}
.fix{{border:1px solid #23262D;border-radius:10px;padding:14px 16px;display:flex;flex-direction:column;gap:4px;font-size:14px;color:{MUTED}}}
.fix b{{color:{INK};font-weight:600}}.fixrow{{display:flex;justify-content:space-between;align-items:center;gap:14px;padding:10px 0;border-top:1px solid {LINE};line-height:1.45}}
.fixrow .pill{{white-space:nowrap;color:{INK};cursor:pointer;background:none;font:inherit;font-size:13px;min-height:36px}}
@media (max-width:700px){{.res{{grid-template-columns:1fr}}.opt{{grid-template-columns:18px minmax(0,1fr) 54px 54px}}}}
#sbs:has(#res:empty){{display:none !important}}
html,body{{overflow-anchor:none}}
.res{{column-gap:48px}}</style>
</head>
<body>
<div class="page"><div class="wrap">
{nav("trade")}
<header class="hero" style="display: flex; flex-direction: column; gap: 14px">
<div style="font-size: 12px; letter-spacing: 0.12em; text-transform: uppercase; color: {DIM}">Trade machine · {SEASON} · games through {day(d['today'])}</div>
<h1>{e(h)}</h1>
<p style="margin: 0; font-size: 19px; line-height: 1.5; max-width: 720px; color: {MUTED}">{e(sub)}</p>
</header>
<section id="top-verdict" style="display: flex; flex-direction: column; gap: 12px; border-top: 0; padding-top: 0">
{section_head("The verdict", "Value is what he’s worth minus what he’s owed, from today on. The contracts page counts the whole season, so its numbers differ")}
<div class="seg" role="group" aria-label="How picks are valued" style="display: flex; gap: 6px; flex-wrap: wrap; align-items: center">
<span class="sub">Value picks</span>
<button class="pill pw" data-w="market" aria-pressed="true">as teams trade them</button>
<button class="pill pw" data-w="model" aria-pressed="false">as the model does</button></div>
<div id="deal" hidden></div>
<p id="gone" role="status" hidden style="margin: 0; padding: 12px 14px; border: 1px solid #F6AD55; border-radius: 10px; font-size: 14px; line-height: 1.5; max-width: 760px"></p>
<p id="verdict" style="margin: 0; font-size: 22px; line-height: 1.4; max-width: 760px">Check players or picks on either side below.</p>
<div id="fix" style="max-width: 760px"></div>
<div style="display: flex; flex-wrap: wrap; gap: 8px"><button id="edit" class="pill" style="display: none; color: {INK}; border-color: #6EA8FF">Edit trade ↓</button><button id="share" class="pill" style="display: none">Copy link to this trade</button><button id="saveimg" class="pill" style="display: none">Save image</button><button id="reset" class="pill" style="display: none">Start over</button><button id="back" class="pill" style="display: none">Bring the trade back</button></div>
<div id="sticky" style="display: none; position: fixed; left: 0; right: 0; bottom: 0; z-index: 20; background: #1A1D24; border-top: 2px solid {INK};
box-shadow: 0 -8px 24px rgba(0,0,0,.5); padding: 16px 24px; justify-content: space-between; align-items: center; gap: 16px; font-size: 18px; font-weight: 500">
<span id="sticky-text"></span><a href="#verdict" style="font-size: 14px; color: {INK}; background: #2A2E37; border-radius: 6px; padding: 8px 12px; text-decoration: none; white-space: nowrap">See the full verdict ↑</a></div>
</section>
<section id="sbs" style="display: flex; flex-direction: column; gap: 16px">
{section_head("Side by side", "What each team gives and gets")}
<div class="res" id="res"></div>
</section>
<section class="grid2" id="pick">{side("a")}{side("b")}{side("c")}<div id="add3"><button class="pill" id="add3b">+ Add a third team</button></div></section>
<section class="side" style="max-width: 760px">
<p><span style="color: {INK}">Value.</span> What a player is projected to be worth over the rest of his deal minus what he's owed, from today on.
The <a href="contracts.html" style="text-decoration: underline">contracts page</a> values players the same way but counts this whole season, so its numbers differ. A pick is what that slot has been worth,
at the odds of where it lands. A team gains when what it gets is worth more than what it gives. This is an average team's view:
it doesn't know that a rebuilding team cares more about picks, or that a contender needs a wing.</p>
<p><span style="color: {INK}">Wins.</span> This season's projected wins with the players moved. A player who leaves hands his
minutes to his old team's bench; one who arrives takes them from his new team's bench. It's a quick version of the
<a href="standings.html" style="text-decoration: underline">projected standings</a>, and lands within about a win of them.</p>
<p><span style="color: {INK}">Salary.</span> Checked against the 2023 CBA: salary matching, cap room, the limits past each apron
and teams' hard caps. Payroll after is this season's salaries once the trade is done, money owed to waived players included; the cap and the tax go by it. The aprons and hard caps also count bonuses a player isn't expected to earn. In a three-team trade, every team has to send something and deal with both of the others. When a trade doesn't work, “Make it work” lists the smallest changes that would pass. Trade exceptions count: one takes in a player whose salary fits in it, outside matching, if the team ends at or under the first apron.
Not checked: trade bonuses, whether a player signed too recently to be traded, no-trade clauses, and roster spots.
Pick lists follow public ownership data and can lag a new trade.</p>
<p><span style="color: {INK}">Unrated players.</span> Under Value left, “unrated” means he hasn’t played enough this season for a
rating, usually a rookie or a minimum deal at the end of the bench. His worth isn’t known, so the verdict counts him as neither a plus nor a minus; his salary still counts for the cap.</p>
<p><span style="color: {INK}">Two ways to value picks.</span> The model values a pick by what that slot has produced over a rookie
deal. But in real trades teams have given picks far less weight than that: across 222 two-team trades since 2020, a dollar of
pick value traded like about {t['pick_w']:.0%} of a dollar of a prime-age player's value. “As teams trade them” (the default)
uses that rate, so the verdict says which side real front offices would likely see as winning; “as the model does” shows
the model's own view. Why teams discount picks so much isn't settled: unrecorded protections, risk, and paying a premium for
good players on fair contracts are all candidates.</p>
<p><span style="color: {INK}">Protections.</span> Check a pick to set a protection: top-16 protected means it conveys only if it
lands 17th or later, so it's worth only those outcomes. If it doesn't convey, pick what goes instead (often a pair of 2nds);
those count for the chance it doesn't. If what goes instead is a later 1st, it can have its own protection: that's a pick that rolls over. The two drafts are treated as separate, so the chance it conveys by the second one runs a little high: a team in the lottery one year is likelier to be there the next. The value updates as you set them.</p>
<p><span style="color: {INK}">Swaps.</span> Swap rights let the other team trade its 1st for yours in that draft if yours lands higher.
They're worth the average gain over every way the two picks could land, and cost the giving team the same. Both teams still
have a 1st that year, so a swap gets around the rule against going two straight drafts without one. One swap per draft.</p>
</section>
<footer style="font-size: 12px; color: {DIM}; line-height: 1.6; border-top: 1px solid {LINE}; padding-top: 20px">
Salaries and contract years from public contract data; pick ownership from RealGM; ratings from this site's player model. Games through {day(d['today'])}.</footer>
</div></div>
<script>
const D = {data};
const $ = id => document.getElementById(id);
const fmt = (v, s) => Math.abs(v) < 0.05 ? "$0" : (s ? (v >= 0 ? "+" : "−") : (v < 0 ? "−" : "")) + "$" + Math.abs(v).toFixed(Math.abs(v) >= 10 ? 0 : 1) + "M";
// two salaries side by side: to $10K when they'd look equal at $100K and aren't
const two = (x, y, sep) => {{ const n = x.toFixed(1) === y.toFixed(1) && Math.abs(x - y) > 1e-6 ? 2 : 1; return "$" + x.toFixed(n) + "M" + sep + "$" + y.toFixed(n) + "M"; }};
const amt = v => v < 0.9995 ? "$" + Math.max(1, Math.round(v * 1000)) + "K" : "$" + v.toFixed(1) + "M";
const sel = {{a: new Set(), b: new Set(), c: new Set()}};
// With a third team, everything sent has a destination: DEST[key] = the side it goes to. With two, it's the other side.
const DEST = {{}};
const slots = () => $("tc").value ? ["a", "b", "c"] : ["a", "b"];
const goes = (key, s) => {{ const d = DEST[key]; return $("tc").value && d && d !== s ? d : s === "a" ? "b" : "a"; }};
const teamsNow = () => Object.fromEntries(slots().map(s => [s, $("t" + s).value]));
let open3 = false;
let LAST = null;                         // the verdict on screen, for Save image
let touched = null, cleared = null;      // the last row changed (Edit trade goes back to it); the trade Start over took away
function layout() {{
  const on = open3 || !!$("tc").value;
  $("cardc").style.display = on ? "" : "none"; $("add3").style.display = on ? "none" : "";
}}
function destRow(key, s) {{
  if (!$("tc").value) return "";
  return `<div class="prot"><label>Goes to the <select data-d="${{key}}">${{slots().filter(x => x !== s).map(x => `<option value="${{x}}"${{goes(key, s) === x ? " selected" : ""}}>${{D.teams[$("t" + x).value].name}}</option>`).join("")}}</select></label></div>`;
}}
const P = D.players.map((p, i) => ({{i, name: p[0], team: p[1], age: p[2], val: p[3] ?? 0, un: p[3] == null, sal: p[4], thru: p[5], r: p[6], mpg: p[7], out: p[8], gone: p[9], bon: p[10] || 0}}));
function draw(s) {{
  const t = $("t" + s).value, T = D.teams[t];
  if (!T) {{ $("rec" + s).innerHTML = ""; $("list" + s).innerHTML = ""; return; }}
  $("rec" + s).innerHTML = `${{T.w}}–${{T.l}} now · projected ${{Math.floor(T.proj + 0.5)}} wins · <a href="${{T.page}}" style="text-decoration: underline">${{T.name}} page</a>`;
  const ps = P.filter(p => p.team === t).sort((x, y) => y.sal - x.sal);
  const row = (key, nm, a, b, c) => `<label class="opt"><input type="checkbox" data-k="${{key}}"${{sel[s].has(key) ? " checked" : ""}}><span class="nm">${{nm}}</span><span class="num r" style="color:{MUTED}">${{a}}</span><span class="num r" style="color:${{c}}">${{b}}</span></label>`;
  let h = `<div class="grp" style="display:grid;grid-template-columns:18px minmax(0,1fr) 62px 62px;gap:8px"><span></span><span>Players <span style="color:{DIM}">· deal ends</span></span><span style="text-align:right">Salary</span><span style="text-align:right" title="From today to the end of the deal">Value left</span></div>`;
  h += ps.map(p => row("p" + p.i, p.name + ` <span style="color:{DIM};font-size:12px">· 20${{p.thru}}</span>`, fmt(p.sal), p.un ? '<span style="font-size:11px">unrated</span>' : fmt(p.val, 1), p.un ? "{DIM}" : p.val >= 0 ? "#6EA8FF" : "#F6AD55") + (sel[s].has("p" + p.i) ? destRow("p" + p.i, s) : "")).join("");
  h += `<div class="grp">Picks</div>`;
  h += (D.picks[t] || []).map((k, j) => {{
    const key = `k${{t}}|${{j}}`, v = pickVal(key);
    return row(key, pickName(key), "", fmt(v, 1), "#6EA8FF") + (sel[s].has(key) ? destRow(key, s) + protectRow(key, t) : "");
  }}).join("");
  const sw = (D.picks[t] || []).map((k, j) => [`w${{t}}|${{j}}`, k]).filter(([key, k]) => k[3] === 1 && (sel[s].has(key) || (!sel[s].has("k" + key.slice(1)) && swap(key, toTeam(key, s)))));
  if (sw.length) h += `<div class="grp">Swap rights <span style="color:{DIM};text-transform:none;letter-spacing:0">· they can trade their 1st for it</span></div>`
    + sw.map(([key, k]) => row(key, nicePick(k[0]), "", fmt(swapVal(key, toTeam(key, s)), 1), "#6EA8FF") + (sel[s].has(key) ? destRow(key, s) + swapRow(key, s) : "")).join("");
  $("list" + s).innerHTML = h;
  $("list" + s).querySelectorAll("select[data-p]").forEach(el => el.onchange = () => {{
    const o = PR[el.dataset.p] = PR[el.dataset.p] || {{n: 0, f: ["", ""], r: 0}};
    if (el.dataset.w === "n" || el.dataset.w === "r") o[el.dataset.w] = +el.value;
    else {{ o.f[+el.dataset.w] = el.value; if (el.value && o.f[0] === o.f[1]) o.f[1 - +el.dataset.w] = ""; if (el.dataset.w === "0" && !(el.value && pick(el.value)[3] === 1)) o.r = 0; }}
    drawAll(); calc();
  }});
  $("list" + s).querySelectorAll("select[data-d]").forEach(el => el.onchange = () => {{ DEST[el.dataset.d] = el.value; el.dataset.d[0] === "p" ? calc() : (drawAll(), calc()); }});
  $("list" + s).querySelectorAll("input").forEach(el => el.onchange = () => {{
    const key = el.dataset.k;
    el.checked ? sel[s].add(key) : sel[s].delete(key);
    if (el.checked && key[0] !== "p") {{
      const same = key.slice(1);
      Object.values(PR).forEach(o => o.f = o.f.map(f => f === "k" + same ? "" : f));      // in the trade itself, so it can't also be a fallback
      sel[s].delete((key[0] === "k" ? "w" : "k") + same);                                 // sent or swapped, not both
      if (key[0] === "w") oneSwap(key);
    }}
    if (key[0] !== "p") drawAll(); else if ($("tc").value) draw(s);
    calc();
  }});
}}
// Protections: PR[key] = {{n: top-N protected (0 = none), f: [fallback pick keys], r: top-N protection on the first
// fallback}}. A protected pick keeps the slots after N; when it doesn't convey, the fallback picks go instead (counted at
// that chance). With r, the pick rolls over: the first fallback (a later 1st) goes only if it lands past r, and the
// second fallback goes only if neither did. The two drafts are treated as separate draws.
const PR = {{}};
const pick = key => {{ const [t, j] = key.slice(1).split("|"); return D.picks[t][+j]; }};
function past(key, n) {{           // the pick's chance of landing after slot n, and its value there
  const k = pick(key), base = k[3] === 2 ? 30 : 0;
  let v = 0, c = 0;
  for (const [slot, pr] of k[4]) if (slot - base > n) {{ v += pr * D.slot[k[2]][slot]; c += pr; }}
  return {{v, c}};
}}
const conveys = key => past(key, PR[key] ? PR[key].n : 0);
const rolls = key => {{ const o = PR[key]; return !!(o && o.n && o.r && o.f[0] && pick(o.f[0])[3] === 1); }};
const isFallback = k => Object.entries(PR).some(([m, o]) => o.f.includes(k) && (sel.a.has(m) || sel.b.has(m) || sel.c.has(m)));
let PW = D.pick_w;          // "as teams trade them" (default) or 1, "as the model does"
function pickVal(key) {{
  const o = PR[key];
  if (!o || (!o.n && !o.f[0] && !o.f[1])) return PW * pick(key)[1];
  const {{v, c}} = conveys(key);
  if (rolls(key)) {{
    const two = past(o.f[0], o.r);
    return PW * (v + (1 - c) * (two.v + (1 - two.c) * (o.f[1] ? pick(o.f[1])[1] : 0)));
  }}
  const fb = o.f.filter(Boolean).reduce((a, f) => a + pick(f)[1], 0);
  return PW * (v + (1 - c) * fb);
}}
// Swap rights, key "wTEAM|j": whoever gets them can trade its own 1st that year for this one when this one lands higher.
// Worth the average gain over every way the two picks can land (zero when it isn't better), and the team giving them
// loses the same. Both teams still have a 1st that year, so swaps never count in the Stepien check. PR[key].n protects
// the top of it. The 1st swapped is the least valuable one the other team still has that year.
const toTeam = (key, s) => $("t" + goes(key, s)).value;
function swap(key, to) {{
  const k = pick(key), n = PR[key] ? PR[key].n : 0, used = kk => ["a", "b", "c"].some(x => sel[x].has(kk)) || isFallback(kk);
  const mate = (D.picks[to] || []).map((q, j) => [`k${{to}}|${{j}}`, q]).filter(([kk, q]) => q[2] === k[2] && q[3] === 1 && !used(kk)).sort((x, y) => x[1][1] - y[1][1])[0];
  if (!mate) return null;
  let v = 0, c = 0;
  for (const [x, px] of k[4]) if (x > n) for (const [y, py] of mate[1][4]) if (x < y) {{
    v += px * py * Math.max(0, D.slot[k[2]][x] - D.slot[k[2]][y]); c += px * py;
  }}
  return {{v, c, mate: mate[0]}};
}}
const swapVal = (key, to) => {{ const w = swap(key, to); return w ? PW * w.v : 0; }};
const oneSwap = key => {{ for (const x of ["a", "b", "c"]) for (const k of [...sel[x]]) if (k[0] === "w" && k !== key && pick(k)[2] === pick(key)[2]) sel[x].delete(k); }};   // one swap a draft: chains aren't valued
function swapRow(key, s) {{
  const to = toTeam(key, s), w = swap(key, to), n = PR[key] ? PR[key].n : 0;
  return `<div class="prot"><label>Protected <select data-p="${{key}}" data-w="n">${{[0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20].map(x => `<option value="${{x}}"${{x === n ? " selected" : ""}}>${{x ? "top-" + x : "none"}}</option>`).join("")}}</select></label>
<span style="line-height:1.5">${{w ? `The ${{tnm(to)}} can give up the ${{nicePick(pick(w.mate)[0])}} for it. ${{Math.round(w.c * 100)}}% chance it’s the better pick${{n ? " and not protected" : ""}}.` : `The ${{tnm(to)}} have no 1st left to swap that year.`}}</span></div>`;
}}
document.querySelectorAll(".pw").forEach(b => b.onclick = () => {{
  PW = b.dataset.w === "model" ? 1 : D.pick_w;
  document.querySelectorAll(".pw").forEach(x => x.setAttribute("aria-pressed", x === b ? "true" : "false"));
  drawAll(); calc();
}});
const drawAll = () => {{ layout(); draw("a"); draw("b"); draw("c"); }};
// "2027 1st: GSW" -> "Warriors' 2027 1st"; "2032 2nd: GSW 31-50" -> "Warriors' 2032 2nd (if 31–50)";
// anything else keeps its description, with team names: "2027 1st (worst of Bucks, Pelicans)"
const tnm = a => (D.teams[a] ? D.teams[a].name : a);
const poss = a => tnm(a) + (tnm(a).endsWith("s") ? "’" : "’s");
function nicePick(raw) {{
  const m = raw.match(/^(\d{{4}}) (1st|2nd): (.*)$/);
  if (!m) return raw;
  const [, yr, rd, desc] = m;
  let r;
  if ((r = desc.match(/^([A-Z]{{3}})$/))) return `${{poss(r[1])}} ${{yr}} ${{rd}}`;
  if ((r = desc.match(/^([A-Z]{{3}}) (\d+)-(\d+)$/))) return `${{poss(r[1])}} ${{yr}} ${{rd}} (if ${{r[2]}}–${{r[3]}})`;
  return `${{yr}} ${{rd}} (${{desc.replace(/\\b[A-Z]{{3}}\\b/g, tnm).replace(/[()]/g, (x, i, all) => all.split("(").length > 2 ? x : "")}})`;   // a pick inside a pick keeps its parentheses
}}
function pickName(key) {{
  const k = pick(key), o = PR[key], base = nicePick(k[0]);
  if (!o || (!o.n && !o.f[0] && !o.f[1])) return base;
  const {{c}} = conveys(key), fb = o.f.filter(Boolean).map(f => nicePick(pick(f)[0]).replace(/ \(if [^)]*\)/, ""));
  if (c > 0.995) return base;
  if (rolls(key)) {{
    const c2 = c + (1 - c) * past(o.f[0], o.r).c;
    return `${{base}}, top-${{o.n}} protected, rolling over to the ${{pick(o.f[0])[2]}} 1st, top-${{o.r}} protected (${{Math.round(c * 100)}}% in ${{k[2]}}, ${{Math.round(c2 * 100)}}% by ${{pick(o.f[0])[2]}}; otherwise ${{fb[1] || "nothing"}})`;
  }}
  const other = fb.length ? `otherwise ${{fb.length === 2 && fb.every(x => x.includes(" 2nd")) && fb[0].split(" ")[0] === fb[1].split(" ")[0] ? `two ${{fb[0].split(" ")[0]}} 2nds` : fb.join(" and ")}}` : "otherwise nothing";
  return o.n ? `${{base}}, top-${{o.n}} protected (${{Math.round(c * 100)}}% it conveys; ${{other}})` : `${{base}} (${{other}})`;
}}
function protectRow(key, t) {{
  const o = PR[key] || {{n: 0, f: ["", ""], r: 0}}, k = pick(key);
  const nOpts = cur => [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 25, 30].map(n => `<option value="${{n}}"${{n === (cur || 0) ? " selected" : ""}}>${{n ? "top-" + n : "none"}}</option>`).join("");
  const others = (D.picks[t] || []).map((q, j) => [`k${{t}}|${{j}}`, q]).filter(([kk]) => kk !== key && !["a", "b", "c"].some(x => sel[x].has(kk) || sel[x].has("w" + kk.slice(1))));
  const fOpts = w => `<option value="">nothing</option>` + others.map(([kk, q]) => `<option value="${{kk}}"${{o.f[w] === kk ? " selected" : ""}}>${{nicePick(q[0])}}</option>`).join("");
  return `<div class="prot"><label>Protected <select data-p="${{key}}" data-w="n">${{nOpts(o.n)}}</select></label>
<label>If it doesn't convey, then <select data-p="${{key}}" data-w="0">${{fOpts(0)}}</select></label>
${{o.n && o.f[0] && pick(o.f[0])[3] === 1 ? `<label>that one protected <select data-p="${{key}}" data-w="r">${{nOpts(o.r)}}</select></label>` : ""}}
<label>${{rolls(key) ? "If neither conveys, then" : "and"}} <select data-p="${{key}}" data-w="1">${{fOpts(1)}}</select></label></div>`;
}}
function asset(key, to) {{    // to: the team getting it, which only a swap needs
  if (key[0] === "w") {{
    const k = pick(key), w = swap(key, to), n = PR[key] ? PR[key].n : 0;
    const own = /^\d{{4}} 1st: [A-Z]{{3}}$/.test(k[0]) ? `${{k[2]}} 1sts` : `${{k[2]}} 1sts, for the ${{nicePick(k[0])}}`;
    return {{name: `right to swap ${{own}}${{n ? `, top-${{n}} protected` : ""}}${{w ? ` (${{Math.round(w.c * 100)}}% it’s used)` : ""}}`, val: w ? PW * w.v : 0, sal: 0, bon: 0, swap: key, ok: !!w, to}};
  }}
  if (key[0] === "p") {{ const p = P[+key.slice(1)]; return {{name: p.name, val: p.val, sal: p.sal, bon: p.bon, p}}; }}
  const t = key.slice(1).split("|")[0];
  return {{name: pickName(key), val: pickVal(key), sal: 0, bon: 0, key}};
}}
function delta(team, moves) {{
  let s = 0;
  for (const [p, src, dst] of moves) {{
    const left = D.teams[src].left, eff = left ? Math.max(left - p.out, 0) / left : 0;
    if (team === src) s += 5 * p.mpg * (D.teams[src].bench - p.r) / 240 * left * eff;
    if (team === dst) s += 5 * p.mpg * (p.r - D.teams[dst].bench) / 240 * D.teams[dst].left * eff;
  }}
  return D.k * s;
}}
// CBA checks, one team's side. Salary matching by where the team's payroll lands after the trade: under the cap,
// anything fits; under the first apron, the 2023 CBA's brackets; over the first apron, no more salary in than out;
// over the second, also no combining salaries to bring in one bigger one, and no trading the 1st seven drafts out.
// Stepien: no trade that leaves a team without a 1st in two straight future drafts. Returns the reasons it fails.
// The cap and the tax go by payroll; the aprons also count bonuses unlikely to be earned, which move with the player.
const aproned = t => payroll(t) + (C.extra[t] || 0);
const hardLimit = t => Math.max(C.hard[t] === "second" ? C.apron2 : C.apron1, aproned(t));
// fits: the salary part alone, as a fast yes or no, for searching thousands of fixes; cbaCheck gives the reasons.
// Traded player exceptions: each takes in one incoming player whose salary fits, outside matching. Using one hard-caps the
// team at the first apron, so only a team ending at or under it can. Biggest player into the smallest exception that holds him.
function absorbed(t, ins, ap) {{
  if (ap > C.apron1 + 1e-6 || !(C.tpe[t] || []).length) return [0, []];
  const free = C.tpe[t].slice(), used = [];
  let a = 0;
  for (const s of ins.slice().sort((x, y) => y - x)) {{
    const j = free.map((e, i) => [e[0], i]).filter(e => e[0] >= s - 1e-6).sort((x, y) => x[0] - y[0])[0];
    if (j) {{ a += s; used.push(free[j[1]]); free.splice(j[1], 1); }}
  }}
  return [a, used];
}}
const matchRoom = (out, ap) => ap > C.apron1 ? out : Math.max(Math.min(2 * out + 0.25, out + C.band), 1.25 * out + 0.25);   // trade_fit.max_incoming
function fits(t, out, inn, bon, ins) {{   // bon: bonuses coming in minus going out; ins: incoming players' salaries
  const after = payroll(t) - out + inn, ap = aproned(t) - out + inn + bon, hc = C.hard[t];
  if (after > C.cap && inn > out + 1e-6 && inn > matchRoom(out, ap) + 1e-6) {{
    const n2 = inn - absorbed(t, ins || [], ap)[0];
    if (n2 > out + 1e-6 && n2 > matchRoom(out, ap) + 1e-6) return false;
  }}
  return !(hc && ap > hardLimit(t) + 1e-6);
}}
const C = D.cba, payroll = t => C.pay[t] != null ? C.pay[t] : P.filter(p => p.team === t).reduce((a, p) => a + p.sal, 0);
const tier = (x, ap) => ap > C.apron2 ? "over the 2nd apron" : ap > C.apron1 ? "over the 1st apron" : x > C.tax ? "over the tax" : x > C.cap ? "over the cap" : "under the cap";
function cbaCheck(t, give, get, out, inn) {{
  let near = fmt;                                  // a miss under $1M: two decimals, so the two sides don’t read the same
  const why = [], after = payroll(t) - out + inn, ap = aproned(t) - out + inn + total(get, "bon") - total(give, "bon"), ps = xs => xs.filter(x => x.p).map(x => x.p.sal);
  if (after > C.cap && inn > out + 1e-6 && inn > matchRoom(out, ap) + 1e-6) {{
    const room = matchRoom(out, ap), [a, used] = absorbed(t, ps(get), ap);
    if (inn - room < 1) near = v => "$" + v.toFixed(2) + "M";
    if (inn - a > out + 1e-6 && inn - a > room + 1e-6) why.push(used.length
      ? `can take back at most ${{near(room)}} for ${{near(out)}} sent, and this brings in ${{near(inn - a)}} even after ${{fmt(a)}} goes into trade exceptions.`
      : ap > C.apron1
      ? `would end ${{tier(after, ap)}}, where a team can’t take back more salary than it sends (${{two(inn, out, " in, ")}} out).`
      : out < 0.05 ? `are over the cap after this, so they can’t take on salary (${{fmt(inn)}}) without sending some back.`
      : `can take back at most ${{near(room)}} for ${{near(out)}} sent, and this brings in ${{near(inn)}}.`);
  }}
  const hc = C.hard[t], near2 = (v, lim) => v - lim < 1 ? `$${{v.toFixed(2)}}M, over the $${{lim.toFixed(2)}}M line` : fmt(v);
  if (hc && ap > hardLimit(t) + 1e-6)
    why.push(`are hard-capped at the ${{hc}} apron this season (they used an exception that triggers it), and this would put them at ${{near2(ap, hardLimit(t))}}${{ap - after > 0.05 ? " counting bonuses" : ""}}.`);
  if (ap > C.apron2 && ps(give).length > 1 && Math.max(0, ...ps(get)) > Math.max(0, ...ps(give)) + 1e-6)
    why.push(`would end over the 2nd apron, where a team can’t combine players’ salaries to bring in a bigger one.`);
  const yrs = [...new Set(Object.values(D.picks).flat().map(q => q[2]))].sort(), last = yrs[yrs.length - 1];
  if (ap > C.apron2 && give.some(x => x.key && pick(x.key)[3] === 1 && pick(x.key)[2] === last))
    why.push(`would end over the 2nd apron, which freezes its ${{last}} 1st: it can’t be traded.`);
  if (ap > C.apron2 && give.some(x => x.swap && pick(x.swap)[2] === last))
    why.push(`would end over the 2nd apron, which freezes its ${{last}} 1st: it can’t be swapped.`);
  give.filter(x => x.swap && !x.ok).forEach(x => why.push(`can’t give the ${{tnm(x.to)}} a ${{pick(x.swap)[2]}} swap: the ${{tnm(x.to)}} have no 1st left to swap that year.`));
  const firsts = (keys) => new Set(keys.filter(k => pick(k)[3] === 1).map(k => pick(k)[2]));
  const mine = (D.picks[t] || []).map((q, j) => `k${{t}}|${{j}}`);
  const gave = new Set(give.filter(x => x.key).map(x => x.key)), got = get.filter(x => x.key).map(x => x.key);
  // each way the picks can go: every pick conveys, or one protected pick stays and its fallback 1st goes instead
  const ways = [gave];
  for (const k of gave) {{ const o = PR[k]; if (o && o.n && pick(k)[3] === 1) {{ const w = new Set(gave); w.delete(k); o.f.filter(f => f && pick(f)[3] === 1).forEach(f => w.add(f)); if (w.size >= gave.size) ways.push(w); }} }}
  const before = firsts(mine);
  stepien: for (const g of ways) {{
    const now = firsts([...mine.filter(k => !g.has(k)), ...got]);
    for (let i = 0; i + 1 < yrs.length; i++) {{
      const [y1, y2] = [yrs[i], yrs[i + 1]];
      if (!now.has(y1) && !now.has(y2) && (before.has(y1) || before.has(y2))) {{
        why.push(`${{g === gave ? "would" : "could"}} have no 1st-round pick in ${{y1}} or ${{y2}}${{g === gave ? "" : " if a protected pick rolls over"}}, which the Stepien rule doesn’t allow.`); break stepien; }}
    }}
  }}
  return why;
}}
// A trade is a list of items: {{k: key, z: asset, s: the side sending it, d: the side getting it}}, with tm = {{a: "GSW", ...}}.
const total = (xs, f) => xs.reduce((a, x) => a + x[f], 0);
const items = () => slots().flatMap(s => [...sel[s]].map(k => ({{k, z: asset(k, toTeam(k, s)), s, d: goes(k, s)}})));
const sent = (its, s) => its.filter(i => i.s === s).map(i => i.z), got = (its, s) => its.filter(i => i.d === s).map(i => i.z);
const netOf = (its, s) => total(got(its, s), "val") - total(sent(its, s), "val");
// With three teams, each has to send something and deal with both of the others (the league's "touch" rule).
function touch(its, s, tm) {{
  const n = Object.keys(tm).length;
  if (n < 3) return [];
  if (!its.some(i => i.s === s)) return ["aren’t sending anything, and every team in a trade has to."];
  const met = new Set(its.filter(i => i.s === s || i.d === s).map(i => i.s === s ? i.d : i.s));
  return met.size < 2 ? [`only deal with the ${{D.teams[tm[[...met][0]]].name}}, and in a three-team trade each team has to deal with both of the others.`] : [];
}}
const whyNot = (its, s, tm) => {{ const g = sent(its, s), r = got(its, s); return [...cbaCheck(tm[s], g, r, total(g, "sal"), total(r, "sal")), ...touch(its, s, tm)]; }};
const legal = (its, tm) => Object.keys(tm).every(s => fits(tm[s], total(sent(its, s), "sal"), total(got(its, s), "sal"), total(got(its, s), "bon") - total(sent(its, s), "bon"), got(its, s).filter(x => x.p).map(x => x.p.sal)))
  && Object.keys(tm).every(s => !whyNot(its, s, tm).length);
// "Make it work": when a trade breaks a rule, the smallest changes that pass every check: one more player from any
// team, one each from two teams, sending someone to the other team instead, leaving a pick out, or (two teams, nothing
// else works) a third team that takes one of the players. Smallest = the least change in who wins the deal, plus a
// little for the size of the salaries added (nobody fixes a $150K miss with a $40M player). An unrated player's worth
// isn't known, so he costs his salary in the ranking.
const lastPick = t => {{ const j = (D.picks[t] || []).map((q, j) => [q[1], j, q]).filter(x => x[2][3] === 2).sort((x, y) => x[0] - y[0])[0]; return j ? `k${{t}}|${{j[1]}}` : null; }};
function fixes(its, tm) {{
  const ss = Object.keys(tm), three = ss.length === 3, found = [], base = Object.fromEntries(ss.map(s => [s, netOf(its, s)]));
  const shift = its2 => ss.reduce((a, s) => a + Math.abs(netOf(its2, s) - base[s]), 0) / 2;
  const flow = Object.fromEntries(ss.map(s => [s, [total(sent(its, s), "sal"), total(got(its, s), "sal"), total(got(its, s), "bon") - total(sent(its, s), "bon"), got(its, s).filter(x => x.p).map(x => x.p.sal)]]));
  const pool = ss.flatMap(s => {{
    const own = P.filter(p => p.team === tm[s] && !p.gone && !sel[s].has("p" + p.i)).map(p => "p" + p.i), last = three && lastPick(tm[s]);
    if (last && !sel[s].has(last) && !isFallback(last)) own.push(last);
    return own.flatMap(k => ss.filter(d => d !== s).map(d => ({{k, z: asset(k), s, d}})));
  }});
  const trial = add => {{
    for (const s of ss) {{
      let [o, n, b, ins] = flow[s];
      ins = ins.slice();
      for (const x of add) {{ if (x.s === s) {{ o += x.z.sal; b -= x.z.bon; }} if (x.d === s) {{ n += x.z.sal; b += x.z.bon; if (x.z.p) ins.push(x.z.p.sal); }} }}
      if (!fits(tm[s], o, n, b, ins)) return;
    }}
    const its2 = [...its, ...add];
    if (!legal(its2, tm)) return;
    found.push({{add, cost: shift(its2) + add.reduce((a, x) => a + 0.25 * x.z.sal + (x.z.p && x.z.p.un ? x.z.sal : 0) + 0.5, 0)}});
  }};
  pool.forEach((x, i) => {{ trial([x]); for (let j = i + 1; j < pool.length; j++) if (pool[j].s !== x.s) trial([x, pool[j]]); }});
  for (const it of its) {{
    const rest = its.filter(q => q !== it);
    if ((it.z.key || it.z.swap) && ss.every(s => rest.some(q => q.s === s)) && legal(rest, tm)) found.push({{drop: it, cost: Math.abs(it.z.val) + 1}});
    if (three && !it.z.swap) {{
      const turn = {{...it, d: ss.find(x => x !== it.s && x !== it.d)}}, its2 = [...rest, turn];
      if (legal(its2, tm)) found.push({{turn, cost: 1 + 0.1 * Math.abs(it.z.val)}});
    }}
  }}
  if (!found.length && !three) for (const t of Object.keys(D.teams)) {{
    const k = lastPick(t);
    if (!k || Object.values(tm).includes(t)) continue;
    for (const it of its.filter(q => q.z.p)) {{
      const back = {{k, z: asset(k), s: "c", d: it.s === "a" ? "b" : "a"}};
      if (legal([...its.filter(q => q !== it), {{...it, d: "c"}}, back], {{...tm, c: t}})) found.push({{third: t, it, back, cost: payroll(t) + it.z.sal}});
    }}
  }}
  found.sort((p, q) => p.cost - q.cost);
  // three different ideas, not one name with three partners
  const out = [], used = new Set();
  for (const f of found) {{
    const ks = f.third ? [f.third] : f.drop ? [f.drop.k] : f.turn ? [f.turn.k] : f.add.map(x => x.k);
    if (ks.some(k => used.has(k))) continue;
    ks.forEach(k => used.add(k)); out.push(f);
    if (out.length === 3) break;
  }}
  return out;
}}
let undo = null;            // the selection before a fix was tapped
const apAfter = x => aproned(x.t) - x.out + x.inn + total(x.get, "bon") - total(x.give, "bon");
function gap(x) {{         // how far off one side is, in dollars
  const after = payroll(x.t) - x.out + x.inn, ap = apAfter(x), g = [], hc = C.hard[x.t], cap = hardLimit(x.t);
  const room = matchRoom(x.out, ap), inn = x.inn - absorbed(x.t, x.get.filter(y => y.p).map(y => y.p.sal), ap)[0];
  if (after > C.cap && x.inn > room + 1e-6 && inn > x.out + 1e-6 && inn > room + 1e-6) g.push(`The ${{x.T.name}} take back <b>${{amt(inn - room)}}</b> too much.`);
  if (hc && ap > cap + 1e-6) g.push(`The ${{x.T.name}} would be <b>${{amt(ap - cap)}}</b> over their hard cap.`);
  return g;
}}
function setTrade(x) {{
  for (const s of ["a", "b", "c"]) sel[s] = new Set(x.sel[s]);
  Object.keys(DEST).forEach(k => delete DEST[k]); Object.assign(DEST, x.dest); $("tc").value = x.c; open3 = !!x.c;
}}
function showFix(sides, bad, its, tm) {{
  const box = $("fix"), was = undo, three = Object.keys(tm).length === 3, T = s => D.teams[tm[s]].name;
  undo = null;
  if (was && was.fresh && !bad) {{
    was.fresh = false; undo = was;
    box.innerHTML = `<div class="fix"><div class="fixrow" style="border:0;padding:0"><span><b style="color:#34D399">Now it works.</b> ${{was.text}}</span><button class="pill" id="undo">Undo</button></div></div>`;
    $("undo").onclick = () => {{ setTrade(was); undo = null; drawAll(); calc(); }};
    return;
  }}
  if (!bad) {{ box.innerHTML = ""; return; }}
  const fs = fixes(its, tm), nm = z => `<b>${{z.name}}</b>` + (z.sal ? ` <span style="color:{DIM}">$${{z.sal.toFixed(1)}}M</span>` : "");
  const whole = z => z.key || z.swap ? `the <b>${{z.name}}</b>` : nm(z);
  const say = f => f.third ? `Bring in the <b>${{D.teams[f.third].name}}</b> to take ${{nm(f.it.z)}}. They send the ${{T(f.back.d)}} a late pick (${{f.back.z.name}})`
    : f.drop ? `Leave out the <b>${{f.drop.z.name}}</b>` : f.turn ? `Send ${{whole(f.turn.z)}} to the ${{T(f.turn.d)}} instead`
    : "Add " + f.add.map(x => `${{whole(x.z)}} from the ${{T(x.s)}}` + (three ? ` to the ${{T(x.d)}}` : "")).join(" and ");
  const done = f => f.third ? `Brought in the ${{D.teams[f.third].name}} to take ${{f.it.z.name}}. They’d want something for it.`
    : f.drop ? `Left out the ${{f.drop.z.name}}.` : f.turn ? `Sent ${{f.turn.z.name}} to the ${{T(f.turn.d)}}.` : "Added " + f.add.map(x => x.z.name).join(" and ") + ".";
  const gaps = sides.flatMap(gap).join(" ");
  box.innerHTML = `<div class="fix"><div style="padding-bottom:8px"><b>${{fs.length ? "Make it work." : "No simple fix."}}</b> ${{gaps}}${{fs.length ? " Any of these changes would fix it, and you can undo it:" : ""}}</div>`
    + (fs.length ? fs.map((f, i) => `<div class="fixrow"><span>${{say(f)}}</span><button class="pill" data-f="${{i}}" aria-label="Try it: ${{done(f)}}">Try it</button></div>`).join("")
      : `<div class="fixrow"><span>Adding a player or two doesn’t fix it${{three ? "" : ", and neither does a third team taking one of them"}}. It needs a different mix of players.</span></div>`) + `</div>`;
  box.querySelectorAll("button[data-f]").forEach(el => el.onclick = () => {{
    const f = fs[+el.dataset.f];
    undo = {{sel: {{a: [...sel.a], b: [...sel.b], c: [...sel.c]}}, dest: {{...DEST}}, c: $("tc").value, text: done(f), fresh: true}};
    if (f.drop) sel[f.drop.s].delete(f.drop.k);
    if (f.turn) DEST[f.turn.k] = f.turn.d;
    if (f.third) {{ $("tc").value = f.third; sel.c.clear(); its.forEach(q => DEST[q.k] = q.d); DEST[f.it.k] = "c"; }}
    for (const x of f.third ? [f.back] : f.add || []) {{ sel[x.s].add(x.k); DEST[x.k] = x.d; }}
    drawAll(); calc();
    if (window.goatcounter && goatcounter.count) goatcounter.count({{path: "trade/fix", title: "trade/fix", event: true}});
  }});
}}
function calc() {{
  const res = $("res"), tm = teamsNow(), ss = slots(), its = items(), three = ss.length === 3;
  const stop = m => {{ $("verdict").textContent = m; $("deal").hidden = true; $("fix").innerHTML = ""; res.innerHTML = ""; undo = null; LAST = null; saveLink(); }};
  $("fix").innerHTML = "";
  if (new Set(Object.values(tm)).size < ss.length) return stop(`Pick ${{three ? "three" : "two"}} different teams.`);
  if (!its.length) return stop("Check players or picks on any side below.");
  const idle = ss.find(s => three ? !its.some(i => i.s === s || i.d === s) : !sel[s].size);
  if (idle) return stop(three ? `Now add what the ${{D.teams[tm[idle]].name}} send, or send them something.`
    : `Now add what the ${{D.teams[tm[idle]].name}} send back: a trade needs something going each way.`);
  const moves = its.filter(i => i.z.p).map(i => [i.z.p, tm[i.s], tm[i.d]]), sum = total;
  const sides = ss.map(s => {{
    const t = tm[s], give = sent(its, s), get = got(its, s), T = D.teams[t], dw = delta(t, moves), why = whyNot(its, s, tm);
    return {{s, t, net: netOf(its, s), ok: !why.length, why, inn: sum(get, "sal"), out: sum(give, "sal"), T, dw, after: T.proj + dw, give, get}};
  }});
  // the trade itself, above the verdict: someone who opens a shared link sees who goes where first
  $("deal").innerHTML = sides.map(x => `<div>${{x.T.name}} get <b>${{x.get.map(g => g.name).join(", ") || "nothing"}}</b></div>`).join("");
  $("deal").hidden = false;
  const bad = sides.flatMap(x => x.why.map(w => [x, w])), rank = [...sides].sort((x, y) => y.net - x.net), win = rank[0], by = Math.max(...sides.map(x => Math.abs(x.net))),
    near = by < 1 ? "less than $1M" : `about $${{Math.round(by)}}M`;      // an even trade: no false precision (Muse, Dec 22)
  $("verdict").innerHTML = bad.length
    ? `<span style="color:#F6AD55">This trade doesn’t work under the CBA.</span> <span style="font-size:16px;color:{MUTED}">`
      + bad.map(([x, w]) => `The ${{x.T.name}} ${{w}}`).join(" ") + (three ? ` The values below are as if it were allowed.` : by < 5 ? ` If it were allowed, it’d be about even on value.`
        : ` If it were allowed, the ${{win.T.name}} would win it by ${{fmt(by)}} of value.`) + `</span>`
    : three ? (by < 5 ? `About even for all three: nobody gains or loses more than ${{near}}. <span style="font-size:16px;color:{MUTED}">We call anything under $5M a toss-up.</span>`
      : `The <b>${{win.T.name}}</b> gain the most value: <b>${{fmt(win.net, 1)}}</b>. <span style="font-size:16px;color:{MUTED}">${{rank.slice(1).map(x => `<span style="white-space:nowrap">${{x.T.name}} ${{fmt(x.net, 1)}}</span>`).join(", ")}}.</span>`)
    : by < 5 ? `About even: within ${{near}} either way. <span style="font-size:16px;color:{MUTED}">We call anything under $5M a toss-up: our values aren’t that precise.</span>`
    : `The <b>${{win.T.name}}</b> win this trade by <b>${{fmt(by)}}</b> of value.`;
  showFix(sides, bad.length > 0, its, tm);
  const each = (x, way) => its.filter(i => i[way === "get" ? "d" : "s"] === x.s).map(i => [i, i.z.name
    + (three ? ` <span style="color:{DIM};font-weight:400">${{way === "get" ? "from" : "to"}} ${{D.teams[tm[way === "get" ? i.s : i.d]].name}}</span>` : "")]);
  const list = (x, way) => each(x, way).map(q => `<span style="display:block;text-align:right;line-height:1.5">${{q[1]}}</span>`).join("") || "nothing";
  const gives = x => each(x, "give").map(([i, t]) => `<span class="gv"><span>${{t}}</span><button class="rm" data-s="${{i.s}}" data-k="${{i.k}}" aria-label="Take ${{i.z.name.replace(/<[^>]*>/g, "").replace(/"/g, "")}} out of the trade" title="Take out">×</button></span>`).join("") || "nothing";
  const notes = x => {{
    const un = x.get.filter(g => g.p && g.p.un).map(g => g.name), n = x.get.filter(g => g.p).length - x.give.filter(g => g.p).length;
    return [un.length ? `${{un.join(" and ")}} ${{un.length > 1 ? "haven’t" : "hasn’t"}} played enough to be rated, so ${{un.length > 1 ? "they count" : "he counts"}} for $0 here.` : "",
            n > 0 ? `They’d need ${{n === 1 ? "an open roster spot" : n + " open roster spots"}}.` : ""].filter(Boolean)
      .map(t => `<p class="sub" style="margin:0;line-height:1.5">${{t}}</p>`).join("");
  }};
  // a player who has stepped away offers only his cap number: what a buyout would have to take off to get his new team
  // under the tax or an apron (what he gives back comes off its payroll), against the salary he has left this season
  const buyout = x => x.get.filter(g => g.p && g.p.gone).map(g => {{
    const pay = payroll(x.t) - x.out + x.inn, rest = g.p.sal * {SEASON_LEFT[0]:.4f}, later = g.p.sal * {SEASON_LEFT[1]:.4f};
    const more = apAfter(x) - pay;         // bonuses: the aprons count them, the tax doesn’t
    const lines = [[C.apron2 - more, "the 2nd apron"], [C.apron1 - more, "the 1st apron"], [C.tax, "the luxury tax"]].filter(l => pay > l[0]);
    const m = v => "$" + v.toFixed(1) + "M", can = lines.filter(l => pay - l[0] <= rest);
    const txt = !lines.length ? `The ${{x.T.name}} would already be under the tax, so a buyout would save them only cash.`
      : can.length ? `To get the ${{x.T.name}} under ` + can.map(l => `${{l[1]}}, he’d have to give back ${{m(pay - l[0])}} in a buyout`).join("; under ") + `. He has about ${{m(rest)}} left this season, and he’d have to agree.`
      : `They’d be ${{m(pay - lines[lines.length - 1][0])}} over ${{lines[lines.length - 1][1]}}, more than a buyout could take off: he has about ${{m(rest)}} left this season.`;
    const wait = lines.length && later && later < rest - 0.5 ? ` What’s left is the most a buyout can take off, and it shrinks every day: about ${{m(later)}} by the {DEADLINE_DAY} deadline.` : "";
    return `<p class="sub" style="margin:0;line-height:1.5"><b style="color:{INK}">${{g.name}}</b> has stepped away and isn’t expected back, so he counts for $0 of value. ${{txt}}${{wait}}</p>`;
  }}).join("");
  const card = x => `<div class="card"><div class="sub">${{x.T.name}}</div>
<div class="big num" style="color:${{by < 5 ? "{INK}" : x.net >= 0 ? "#6EA8FF" : "#F6AD55"}}">${{fmt(x.net, 1)}}</div>
<div class="kv"><span>Gets</span><b>${{list(x, "get")}}</b></div>
<div class="kv"><span>Gives</span><b>${{gives(x)}}</b></div>
<div class="kv"><span>Value in / out</span><b class="num">${{fmt(sum(x.get, "val"), 1)}} / ${{fmt(sum(x.give, "val"), 1)}}</b></div>
<div class="kv"><span>Salary in / out</span><b class="num">${{two(x.inn, x.out, " / ")}}</b></div>
<div class="kv"><span>CBA check</span><b style="color:${{x.ok ? "#34D399" : "#F6AD55"}}">${{x.ok ? "works" : "doesn’t work"}}</b></div>
<div class="kv"><span>Payroll after</span><b class="num">$${{(payroll(x.t) - x.out + x.inn).toFixed(1)}}M <span style="color:{DIM};font-weight:400">${{tier(payroll(x.t) - x.out + x.inn, apAfter(x))}}</span></b></div>
${{apAfter(x) - payroll(x.t) + x.out - x.inn > 0.05 ? `<div class="kv"><span>For the aprons</span><b class="num">$${{apAfter(x).toFixed(1)}}M <span style="color:{DIM};font-weight:400">with bonuses that count</span></b></div>` : ""}}
${{C.hard[x.t] ? `<div class="kv"><span>Hard cap</span><b class="num">${{fmt(C.hard[x.t] === "second" ? C.apron2 : C.apron1)}} <span style="color:{DIM};font-weight:400">can’t go over the ${{C.hard[x.t] === "second" ? "2nd" : "1st"}} apron this season</span></b></div>` : ""}}
<div class="kv"><span>Projected wins</span><b class="num">${{Math.round(x.T.proj)}} → ${{Math.round(x.after)}} (${{Math.abs(x.dw) < 0.5 ? "about the same" : (x.dw >= 0 ? "+" : "−") + Math.round(Math.abs(x.dw))}})</b></div>${{buyout(x)}}${{notes(x)}}</div>`;
  res.innerHTML = sides.map(card).join("");
  res.querySelectorAll(".rm").forEach(el => el.onclick = () => {{ sel[el.dataset.s].delete(el.dataset.k); touched = el.dataset.k; drawAll(); calc(); }});
  $("sticky-text").innerHTML = bad.length ? `<span style="color:#F6AD55">Doesn’t work under the CBA</span>` : three && by >= 5 ? `<span style="font-size:16px">${{rank.map(x => `${{x.T.name}} <b>${{fmt(x.net, 1)}}</b>`).join(", ")}}</span>` : $("verdict").innerHTML;   // the reason is long: on a phone it filled the screen
  LAST = {{sides, ok: !bad.length, three}};
  saveLink();
  if (window.trackVerdict) trackVerdict();
}}
// Save image: the trade on screen as a picture (trade_image.js). A phone gets its share sheet, which can save or post it; a computer downloads it.

const TEAM_INK = {json.dumps(IMAGE_COLORS)};
{(Path(__file__).parent / "save_image.js").read_text()}
{(Path(__file__).parent / "trade_image.js").read_text()}
function tradeCanvas() {{
  const {{sides, ok, three}} = LAST, inks = teamInks(sides.map(x => TEAM_INK[x.t] || ["#6EA8FF", "#EEF0F3"]));
  const from = (x, g) => {{ const o = sides.find(y => y.give.some(q => q.name === g.name && q.p === g.p)); return three && o ? "from the " + o.T.name : ""; }};
  return tradeImage({{
    head: tradeHead(sides.map(x => ({{name: x.T.name, net: x.net, dw: x.dw}})), ok, fmt),
    sub: "Value: what each is worth from here on, minus what’s owed." + (PW === 1 ? " Picks as our model values them." : ""),
    sides: sides.map((x, i) => ({{name: x.T.name, c: inks[i], net: x.net, netText: fmt(x.net, 1), wins: `${{x.T.proj.toFixed(1)}} → ${{x.after.toFixed(1)}}`, pay: "$" + (payroll(x.t) - x.out + x.inn).toFixed(1) + "M",
      items: x.get.map(g => {{
        const [name, small] = g.p ? [g.name, `$${{g.p.sal.toFixed(1)}}M this season`] : splitPick(g.name);
        return {{name, val: fmt(g.val, 1), note: [small, from(x, g), g.p && g.p.gone ? "stepped away, counts for $0" : g.p && g.p.un ? "not rated yet, counts for $0" : ""].filter(Boolean).join(" · ")}};
      }})}})),
    ok, legal: ok ? "Passes our salary cap check" : sides.filter(x => x.why.length).map(x => `The ${{x.T.name}} ${{x.why[0]}}`)[0], through: "Games through {day(d['today'])}"}});
}}
$("saveimg").onclick = () => {{ if (LAST) saveButton($("saveimg"), "trade", () => [tradeCanvas(), LAST.sides.map(x => x.T.name.toLowerCase().replace(/ /g, "-")).join("-") + "-trade.png"]); }};
// The trade lives in the address (?a=GSW&b=ORL&ga=...&gb=..., and c, gc with a third team), so a link reopens it. Players by name and picks by
// their label, not by position in today's lists, so a link still works after the lists change; anything no longer
// on that team is dropped. A pick: "K:label~protected~fallback~fallback~the first fallback's protection"; a swap: "S:label~protected".
function token(key) {{
  if (key[0] === "p") return "P:" + P[+key.slice(1)].name;
  const o = PR[key], lab = k => pick(k)[0];
  if (key[0] === "w") return "S:" + lab(key) + (o && o.n ? "~" + o.n : "");
  return "K:" + lab(key) + (o && (o.n || o.f[0] || o.f[1]) ? "~" + o.n + "~" + (o.f[0] ? lab(o.f[0]) : "") + "~" + (o.f[1] ? lab(o.f[1]) : "") + (o.r ? "~" + o.r : "") : "");
}}
function saveLink() {{
  const u = new URLSearchParams(teamsNow());
  for (const s of slots()) if (sel[s].size) u.set("g" + s, [...sel[s]].map(k => token(k) + ($("tc").value ? ">" + goes(k, s) : "")).join("|"));
  if (PW === 1) u.set("picks", "model");
  history.replaceState(null, "", "?" + u.toString());
  const any = slots().some(s => sel[s].size);
  for (const id of ["edit", "share", "reset"]) $(id).style.display = any ? "" : "none";
  $("back").style.display = !any && cleared ? "" : "none";
  $("saveimg").style.display = LAST ? "" : "none";
}}
// What a link asks for that isn't on that team any more (traded since, mostly) is left out, and said above the verdict.
// Only names found in today's data are shown, never text from the address.
let lost = [];
function lostNote() {{
  const g = $("gone"); g.hidden = !lost.length;
  if (!lost.length) return;
  const join = x => x.length < 3 ? x.join(" and ") : x.slice(0, -1).join(", ") + " and " + x[x.length - 1];
  const by = {{}}, other = lost.filter(x => !x).length;
  for (const [what, t] of lost.filter(Boolean)) (by[t] = by[t] || []).push(what);
  const parts = Object.entries(by).map(([t, x]) => `${{join(x)}} ${{x.length > 1 ? "are" : "is"}} with the ${{D.teams[t].name}} now`);
  if (other) parts.push(other === 1 ? "one player or pick is no longer available" : `${{other}} players or picks are no longer available`);
  const list = parts.join("; ");
  g.textContent = `This trade has changed since the link was made: ${{list}}. Left out below.`;
}}
function loadLink(q) {{
  const movedPick = (t, lab) => {{ const o = Object.keys(D.picks).find(x => x !== t && D.picks[x].some(k => k[0] === lab)); lost.push(o ? [`the ${{lab}} pick`, o] : null); }};
  const pk = (t, lab) => {{ const j = (D.picks[t] || []).findIndex(x => x[0] === lab); return j < 0 ? null : `k${{t}}|${{j}}`; }};
  for (const s of slots()) {{
    const t = $("t" + s).value;
    for (const full of (q.get("g" + s) || "").split("|").filter(Boolean)) {{
      const [tok, d] = full.split(">"), way = k => {{ if (["a", "b", "c"].includes(d)) DEST[k] = d; }};     // ">c": where it goes, with three teams
      if (tok.startsWith("P:")) {{ const p = P.find(x => x.team === t && x.name === tok.slice(2)); if (p) {{ sel[s].add("p" + p.i); way("p" + p.i); }}
        else {{ const m = P.find(x => x.name === tok.slice(2)); lost.push(m ? [m.name, m.team] : null); }}
        continue; }}
      const [lab, n, f0, f1, r] = tok.slice(2).split("~"), key = pk(t, lab);
      if (!key) {{ movedPick(t, lab); continue; }}
      if (tok.startsWith("S:")) {{
        const w = "w" + key.slice(1);
        if (pick(w)[3] === 1 && !sel[s].has(key)) {{ sel[s].add(w); way(w); oneSwap(w); if (+n) PR[w] = {{n: +n, f: ["", ""], r: 0}}; }}
        continue;
      }}
      sel[s].add(key); way(key);
      if (n !== undefined) PR[key] = {{n: +n || 0, f: [f0 ? pk(t, f0) || "" : "", f1 ? pk(t, f1) || "" : ""], r: +r || 0}};
    }}
  }}
  if (q.get("picks") === "model") {{ PW = 1; document.querySelectorAll(".pw").forEach(x => x.setAttribute("aria-pressed", x.dataset.w === "model" ? "true" : "false")); }}
}}
// the verdict pinned to the bottom of the screen while it's scrolled out of view (picking players happens below it)
// the bar shows when there's a result and the verdict is off screen, whichever happens second
let seen = true;
const bar = () => {{ $("sticky").style.display = seen || !$("res").innerHTML ? "none" : "flex"; }};
new IntersectionObserver(([en]) => {{ seen = en.isIntersecting; bar(); }}).observe($("verdict"));
new MutationObserver(bar).observe($("res"), {{childList: true}});
$("share").onclick = () => {{
  const done = () => {{ $("share").textContent = "Link copied"; setTimeout(() => $("share").textContent = "Copy link to this trade", 2000); }};
  (navigator.clipboard ? navigator.clipboard.writeText(location.href) : Promise.reject()).then(done, () => prompt("Copy this link", location.href));
  if (window.goatcounter && goatcounter.count) goatcounter.count({{path: "share/trade", title: "share/trade", event: true}});
}};
for (const s of ["a", "b", "c"]) $("t" + s).onchange = () => {{ sel[s].clear(); drawAll(); calc(); }};
// The verdict and the side-by-side sit above the lists and change size with every pick: scroll by the difference, so the
// row just checked stays under the cursor. (The browser's own anchoring is off; Safari hasn't always had it.)
let held = null;
$("pick").addEventListener("change", ev => {{ cleared = null; lost = []; lostNote(); if (ev.target.dataset.k) touched = ev.target.dataset.k; }}, true);
$("edit").onclick = () => {{       // to the side still missing something, else the last row changed, else the top of the lists
  const need = slots().find(s => !sel[s].size), row = !need && touched && [...$("pick").querySelectorAll("input[data-k]")].find(x => x.dataset.k === touched);
  if (row) row.closest(".opt").scrollIntoView({{block: "center", behavior: "smooth"}});
  else (need ? $("list" + need).closest("#pick > *") : $("pick")).scrollIntoView({{behavior: "smooth"}});
}};
$("reset").onclick = () => {{
  cleared = {{sel: {{a: [...sel.a], b: [...sel.b], c: [...sel.c]}}, dest: {{...DEST}}, c: $("tc").value}};
  for (const s of ["a", "b", "c"]) sel[s].clear();
  touched = null; lost = []; lostNote(); drawAll(); calc();
}};
$("back").onclick = () => {{ setTrade(cleared); cleared = null; drawAll(); calc(); }};
$("pick").addEventListener("change", ev => {{ const c = ev.target.closest("#pick > *"); held = c && [c, c.getBoundingClientRect().top]; }}, true);
$("pick").addEventListener("change", () => {{ if (held) scrollBy({{top: held[0].getBoundingClientRect().top - held[1], behavior: "instant"}}); held = null; }});
$("add3b").onclick = () => {{ open3 = true; layout(); $("tc").focus(); }};
$("rm3").onclick = () => {{ cleared = null; open3 = false; $("tc").value = ""; sel.c.clear(); drawAll(); calc(); }};
const q = new URLSearchParams(location.search);
$("ta").value = D.teams[q.get("a")] ? q.get("a") : "BKN"; $("tb").value = D.teams[q.get("b")] ? q.get("b") : "NOP";
$("tc").value = D.teams[q.get("c")] ? q.get("c") : "";
loadLink(q);
drawAll(); calc(); lostNote();
</script>
</body>
</html>
"""


CARDS = [None]               # the build's share cards (cards.Cards), set in main(); None: every page shares og.png


def _card_name(path):
    return (path or "index.html").replace("/", "-").removesuffix(".html")


NAMED_MPG = 10             # expected minutes a game (his usual x availability) to be named in a standings move


def share_meta(title, desc, path="", card=None, eyebrow="", weekly=False):
    """Share tags, so a posted link shows as a card (title, the day's headline, its picture) instead of a bare URL.
    card: the picture's spec (cards.py) beyond the headline: tiles, colors. Without one the picture is the headline
    alone, under the eyebrow."""
    url = SITE_URL + path
    t, dsc = e(title), e(desc)
    img = f"{SITE_URL}og.png"
    if CARDS[0] is not None:
        spec = {"eyebrow": eyebrow, "head": title, "tiles": [], "colors": ["#6EA8FF", "#6EA8FF"], **(card or {})}
        spec["head"] = accent_names(spec["head"])
        spec["tiles"] = [[accent_names(a), accent_names(b), c] for a, b, c in spec["tiles"]]
        spec["colors"] = list(spec["colors"])
        img = SITE_URL + CARDS[0].url(_card_name(path), spec, weekly)
    return (f'<meta name="description" content="{dsc}">\n<meta property="og:type" content="website">\n'
            f'<meta property="og:site_name" content="Nothing But Numbers">\n<meta property="og:title" content="{t}">\n'
            f'<meta property="og:description" content="{dsc}">\n<meta property="og:url" content="{url}">\n'
            f'<meta property="og:image" content="{img}">\n<meta property="og:image:width" content="1200">\n'
            f'<meta property="og:image:height" content="630">\n<meta name="twitter:card" content="summary_large_image">\n'
            f'<meta name="twitter:title" content="{t}">\n<meta name="twitter:description" content="{dsc}">\n'
            f'<meta name="twitter:image" content="{img}">')


def _md(t):
    """Just enough markdown for the method page: **bold**, *italic*, [links](url)."""
    import re
    t = e(t)
    t = re.sub(r"\*\*(.+?)\*\*", r'<strong style="color: #EEF0F3; font-weight: 600">\1</strong>', t)
    t = re.sub(r"\*(.+?)\*", r"<em>\1</em>", t)
    return re.sub(r"\[(.+?)\]\((.+?)\)", r'<a href="\2" style="color: #EEF0F3; text-decoration: underline">\1</a>', t)


# extra words the nav search matches but doesn't show: nicknames fans type, and each team's city, code and short name
NICKNAMES = {"Victor Wembanyama": "wemby", "Shai Gilgeous-Alexander": "sga", "Karl-Anthony Towns": "kat",
             "Anthony Edwards": "ant antman", "Nikola Jokic": "joker", "Anthony Davis": "ad", "Kevin Durant": "kd",
             "Paul George": "pg13", "Chris Paul": "cp3", "Stephen Curry": "steph chef", "Damian Lillard": "dame",
             "Devin Booker": "book", "Donovan Mitchell": "spida", "Jaren Jackson Jr.": "jjj", "Joel Embiid": "jojo",
             "Giannis Antetokounmpo": "greek freak", "Tyrese Haliburton": "hali", "Jimmy Butler": "jimmy buckets",
             "Domantas Sabonis": "domas", "Jayson Tatum": "jt", "Kawhi Leonard": "the claw", "LeBron James": "bron king",
             "Bam Adebayo": "bam", "Herbert Jones": "herb", "D'Angelo Russell": "dlo", "Alperen Sengun": "sengun baby jokic",
             "Cooper Flagg": "flagg", "Tyrese Maxey": "maxey"}
TEAM_WORDS = {"ATL": "atlanta", "BOS": "boston celts", "BKN": "brooklyn", "CHA": "charlotte", "CHI": "chicago",
              "CLE": "cleveland cavs", "DAL": "dallas mavs", "DEN": "denver nugs", "DET": "detroit", "GSW": "golden state dubs gs",
              "HOU": "houston", "IND": "indiana", "LAC": "la clips clipps", "LAL": "la los angeles", "MEM": "memphis grizz",
              "MIA": "miami", "MIL": "milwaukee", "MIN": "minnesota wolves twolves", "NOP": "new orleans pels", "NYK": "new york ny",
              "OKC": "oklahoma city okc", "ORL": "orlando", "PHI": "philadelphia philly sixers", "PHX": "phoenix", "POR": "portland blazers",
              "SAC": "sacramento", "SAS": "san antonio", "TOR": "toronto", "UTA": "utah", "WAS": "washington wiz"}


def search_index(d):
    """Every player with a page and every team, for the nav's search box: [[label, file, team]]."""
    names = {}
    for src, col in ((d.get("contracts"), "Player"), (d.get("players"), "Player")):
        if src is not None:
            for r in src.itertuples():
                k = A.norm_name(getattr(r, col))
                if k in PLAYER_FILES and k not in names:
                    names[k] = [accent_names(show(getattr(r, col))), PLAYER_FILES[k], r.TEAM, _nick(getattr(r, col))]
    for k, who in PLAYER_EXTRA.items():
        names.setdefault(k, [accent_names(show(who["name"])), PLAYER_FILES[k], who["team"], _nick(who["name"])])
    rows = list(names.values()) + [[team_name(t), team_file(t), "team", t.lower() + " " + TEAM_WORDS.get(t, "")] for t in _ALL_TEAMS]
    try:
        import stats_page
        rows += stats_page.search_rows()
    except Exception as ex:
        print(f"⚠️ stats left out of the search box ({type(ex).__name__}: {ex})")
    return json.dumps(rows, ensure_ascii=False, separators=(",", ":"))


def _nick(name):
    k = A.norm_name(name)
    return next((v for n, v in NICKNAMES.items() if A.norm_name(n) == k), "")


NAV_SEARCH = """<div class="navs" style="position: relative"><input id="navq" type="search" placeholder="Search players, stats" autocomplete="off"
aria-label="Search players, teams and stats" style="width: 190px; background: #14161B; border: 1px solid #23262D; border-radius: 8px; color: #EEF0F3;
font: inherit; font-size: 13px; padding: 6px 10px"><div id="navr" style="display: none; position: absolute; right: 0; top: 36px; z-index: 30; min-width: 260px;
background: #14161B; border: 1px solid #23262D; border-radius: 8px; padding: 6px; flex-direction: column"></div></div>
<script>(function () {
  var q = document.getElementById("navq"), box = document.getElementById("navr"), all = null, hits = [];
  var fold = function (x) { return x.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase(); };
  function load() { if (!all) { all = []; fetch("search.json").then(function (r) { return r.json(); }).then(function (j) { all = j; show(); }); } }
  function show() {
    var v = fold(q.value.trim());
    if (!v) { box.style.display = "none"; return; }
    var parts = v.split(/[ .'-]+/).filter(Boolean);           // every word typed starts a word of the name ("corner 3")
    hits = all.filter(function (x) { var w = fold(x[0] + " " + (x[3] || "")).split(/[ .'-]+/);
      return fold(x[0]).indexOf(v) === 0 || (parts.length && parts.every(function (p) { return w.some(function (y) { return y.indexOf(p) === 0; }); })); });
    var exact = function (x) { return (" " + fold(x[3] || "") + " ").indexOf(" " + v + " ") >= 0 ? 0 : 1; };   // "steph" -> Curry first
    hits = hits.map(function (x, i) { return [exact(x), i, x]; }).sort(function (a, b) { return a[0] - b[0] || a[1] - b[1]; })
      .map(function (z) { return z[2]; }).slice(0, 8);
    var near = false;
    if (!hits.length && v.length >= 4) {                       // a typo ("jokich", "wembanyamma"): names one or two letters off
      var ed = function (a, b) { var r = [], i, j, p; for (j = 0; j <= b.length; j++) r[j] = j;
        for (i = 1; i <= a.length; i++) { p = r[0]; r[0] = i; for (j = 1; j <= b.length; j++) { var t = r[j]; r[j] = Math.min(r[j] + 1, r[j - 1] + 1, p + (a[i - 1] === b[j - 1] ? 0 : 1)); p = t; } }
        return r[b.length]; };
      var best = all.map(function (x) { var w = fold(x[0]).split(/[ .'-]+/), d = 99;
        parts.forEach(function (p) { if (p.length < 4) return; w.forEach(function (y) { d = Math.min(d, ed(p, y)); }); });
        return [d, x]; }).filter(function (z) { return z[0] <= (v.length >= 7 ? 2 : 1); }).sort(function (a, b) { return a[0] - b[0]; });
      hits = best.slice(0, 5).map(function (z) { return z[1]; }); near = hits.length > 0;
    }
    box.innerHTML = (near ? '<span style="padding: 4px 10px; color: #969CA7; font-size: 12px">Did you mean</span>' : "") + (hits.length ? hits.map(function (x, i) { return '<a href="' + x[1] + '" style="padding: 7px 10px; border-radius: 6px; display: flex; justify-content: space-between; gap: 12px"' + (i ? '' : ' class="navhit"') + '><span style="color: #EEF0F3">' + x[0].replace(/&/g, "&amp;").replace(/</g, "&lt;") + '</span><span style="color: #969CA7; font-size: 12px">' + (x[2] === "team" ? "team" : x[2]) + '</span></a>'; }).join("")
      : '<span style="padding: 7px 10px; color: #969CA7">No player, team or stat by that name</span>');
    box.style.display = "flex";
  }
  q.addEventListener("focus", load);
  q.addEventListener("input", function () { load(); show(); });
  q.addEventListener("keydown", function (ev) { if (ev.key === "Enter" && hits.length) location.href = hits[0][1]; if (ev.key === "Escape") { q.value = ""; box.style.display = "none"; } });
  document.addEventListener("click", function (ev) { if (!ev.target.closest(".navs") || ev.target.closest("#navr a")) box.style.display = "none"; });
})();</script>"""


NAV_ON = [False]            # the search box, with the player pages


# On phones the menu is one line that swipes: bring the open page's name into view when it starts off the edge.
NAV_HERE = """<script>(function () { var l = document.querySelector(".navl"), a = l && l.querySelector('[aria-current]');
  if (a && l.scrollWidth > l.clientWidth && a.offsetLeft + a.offsetWidth - l.offsetLeft > l.clientWidth - 40) l.scrollLeft = a.offsetLeft - l.offsetLeft - 60; })();</script>"""


def nav(here):
    teams_lbl = 'Teams<span class="ddc" aria-hidden="true">▾</span>'
    players_lbl = 'Players<span class="ddc" aria-hidden="true">▾</span>'
    menu = [x for x in PLAYER_NAV if x[2] != "contracts"]                # Contracts has its own top item (Dec 25: 115 visits from X in a morning)
    top = "players" if here in {k for _, _, k in menu} else here             # Compare and Skills sit under Players
    link = lambda href, name, key: f'<a href="{href}"' + (f' aria-current="page" style="color: {INK}"' if key == top else "") + f">{name}</a>"
    pmenu = "".join(f'<a href="{h}" role="menuitem">{t}</a>' for h, t, _ in menu)
    return (f'<nav style="display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; font-size: 13px">'
            f'<a href="./" style="font-weight: 700; color: {INK}; letter-spacing: -0.01em">Nothing But Numbers</a>'
            f'<div class="navr" style="display: flex; gap: 12px 24px; flex-wrap: wrap; align-items: center"><div class="navl">{link("./", "Awards", "awards")}{link("latest-games.html", "Games", "games")}<span class="navdd">{link("standings.html", teams_lbl, "teams")}<span class="ddm" role="menu" aria-label="Teams pages"><a href="standings.html" role="menuitem">Projected standings</a><a href="ball-screens.html" role="menuitem">Ball-screen coverage</a><a href="play-types.html" role="menuitem">Play types</a><a href="shots.html" role="menuitem">Shot profile</a>' + (('<span class="ddt" aria-label="Every team">' + "".join('<span class="ddg"><b>' + side + '</b>' + "".join(f'<a href="{team_file(t)}" role="menuitem">{team_name(t)}</a>' for t in sorted((x for x in _ALL_TEAMS if (x in EAST_TEAMS) == (side == "East")), key=team_name)) + '</span>' for side in ("East", "West")) + '</span>') if _ALL_TEAMS else "") + '</span></span>'
            f'<span class="navdd">{link("players.html", players_lbl, "players")}<span class="ddm" role="menu" aria-label="Players pages">{pmenu}</span></span>{link("contracts.html", "Contracts", "contracts")}{link("trade.html", "Trades", "trade")}'
            f'{link("stats.html", "Stats", "stats")}{link("lineups.html", "Lineups", "lineups")}</div>{NAV_SEARCH if NAV_ON[0] else ""}</div></nav>' + NAV_HERE)


# ---------------------------------------------------------------- page

CSS = """
body{margin:0;background:#0C0D10}
a{color:#A3A8B2;text-decoration:none}a:hover{color:#EEF0F3}
a.plink{color:inherit;text-decoration:underline;text-decoration-color:rgba(163,168,178,.35);text-underline-offset:3px}a.plink:hover{text-decoration-color:currentColor}
@media (min-width:900px){html{scroll-padding-top:64px}.page{overflow:clip !important}.wrap>nav{position:sticky;top:0;z-index:25;padding:12px 0;margin:-12px 0}
.wrap>nav::before{content:"";position:absolute;inset:0 calc(50% - 50vw);background:rgba(12,13,16,.86);backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px);z-index:-1}}
.navl{display:flex;gap:12px 24px;flex-wrap:wrap;align-items:center}
.navdd{position:relative;display:inline-flex}.ddm{display:none;position:absolute;top:100%;left:-14px;padding-top:10px;z-index:40}
.ddm::before{content:"";position:absolute;inset:10px 0 0;background:#15171C;border:1px solid #2A2E36;border-radius:10px;box-shadow:0 10px 30px rgba(0,0,0,.45);z-index:-1}
.ddm a{display:block;padding:8px 14px;white-space:nowrap;color:#A3A8B2}.ddt{display:grid;grid-template-columns:repeat(2,auto);gap:0 8px;margin:4px 6px 8px;padding-top:6px;border-top:1px solid #2A2E36}.ddg{display:flex;flex-direction:column}.ddg b{font-size:10.5px;font-weight:600;letter-spacing:.08em;text-transform:uppercase;color:#6B7180;padding:6px 8px 3px}.ddm .ddt a{padding:3px 8px;margin:0;font-size:13px}.ddm a:first-child{margin-top:6px}.ddm a:last-child{margin-bottom:6px}.ddm a:hover{color:#EEF0F3;background:#1E2128}
.ddc{display:none;margin-left:4px;font-size:10px;color:#6B7180}
@media (hover:hover){.navdd:hover .ddm,.navdd:focus-within .ddm{display:block}.ddc{display:inline}}
.num{font-family:'JetBrains Mono',ui-monospace,monospace;font-variant-numeric:tabular-nums}
.page{font-family:Inter,system-ui,sans-serif;color:#EEF0F3;background:#0C0D10;padding:40px 24px 64px;box-sizing:border-box}
.wrap{max-width:1120px;margin:0 auto;display:flex;flex-direction:column;gap:40px}
h1{margin:0;font-size:56px;line-height:1;font-weight:700;letter-spacing:-0.035em}
h2{margin:0;font-size:15px;font-weight:600}
.sub{font-size:12px;color:#969CA7}
section{border-top:1px solid #23262D;padding-top:28px}
.pair{display:flex;flex-wrap:wrap;gap:32px 48px}
.main{flex:999 1 560px;display:flex;flex-direction:column;gap:12px;min-width:0}
.side{flex:1 1 280px;display:flex;flex-direction:column;gap:12px;font-size:13px;line-height:1.6;color:#A3A8B2;padding-top:4px}
.side p,.card p{margin:0}.foot{font-size:12px;color:#969CA7}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,460px),1fr));gap:40px 48px}
.card{display:flex;flex-direction:column;gap:12px;min-width:0;font-size:12px;line-height:1.6;color:#A3A8B2}
.trow{display:grid;gap:8px;align-items:baseline;font-size:14px;padding:9px 0;border-bottom:1px solid #1A1C21;color:#EEF0F3}
.thead{font-size:11px;letter-spacing:0.06em;text-transform:uppercase;color:#969CA7;padding:0 0 8px;border-bottom:1px solid #23262D !important}
.trow .num{font-size:13px}.r{text-align:right}
.ttag:hover{color:#EEF0F3 !important;text-decoration:underline}
.tlink{color:#EEF0F3;text-decoration:underline dotted #4A505B;text-underline-offset:3px}.tlink:hover{text-decoration-color:#EEF0F3}
.who{min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.bar{display:flex;flex-direction:column;gap:5px}
.barline{display:flex;justify-content:space-between;align-items:baseline;gap:8px;font-size:14px}
.key{display:inline-block;width:12px;height:2px;vertical-align:middle;margin-right:6px}
.legend{display:flex;flex-wrap:wrap;gap:16px;font-size:12px;color:#A3A8B2}
.pill{padding:6px 12px;border:1px solid #23262D;border-radius:999px;color:#A3A8B2}
.chart{overflow-x:auto}
.tip{position:absolute;pointer-events:none;z-index:2;min-width:180px;padding:8px 10px;border-radius:8px;border:1px solid rgba(255,255,255,.08);
  background:rgba(18,20,25,.78);backdrop-filter:blur(6px);-webkit-backdrop-filter:blur(6px);box-shadow:0 6px 24px rgba(0,0,0,.35);
  font-size:12px;color:#EEF0F3;display:flex;flex-direction:column;gap:5px}
.tip[hidden]{display:none}
.tipd{font-size:11px;letter-spacing:.06em;text-transform:uppercase;color:#969CA7;margin-bottom:1px}
.tipr{display:flex;justify-content:space-between;gap:14px;align-items:baseline}
.tipk{display:inline-block;width:8px;height:8px;border-radius:2px;margin-right:7px;vertical-align:0}
#movers:empty{display:none}
.mcard{display:flex;flex-direction:column;gap:14px;font-size:14px;line-height:1.65;color:#A3A8B2}
.mcard h2{color:#EEF0F3}.mcard p{margin:0}.prose{color:#C9CDD4;font-size:15px}
.strip{display:flex;flex-wrap:wrap;gap:6px}
.sc{display:flex;flex-direction:column;align-items:center;gap:2px;min-width:44px;padding:6px 4px;border-radius:6px;border:1px solid #23262D;font-size:12px;color:#969CA7}
.sc.hit{border-color:var(--a);color:#EEF0F3;background:color-mix(in srgb,var(--a) 14%,transparent)}
.scy{font-size:10px;color:#969CA7}
#track a{color:#A3A8B2;text-decoration:underline;text-decoration-color:#3A3F48}#track a:hover{color:#EEF0F3}
.mv{display:flex;flex-direction:column;gap:7px}#movers.left{display:grid !important;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px 40px;max-width:640px}#movers.left>:first-child{grid-column:1/-1}.mvh{font-size:11px;letter-spacing:.06em;text-transform:uppercase}
.view[hidden],.trow[hidden]{display:none}
.seg{display:flex;flex-wrap:wrap;gap:6px;margin:2px 0 4px}
.cseg{margin:0}.cseg[hidden]{display:none}
.segb{all:unset;cursor:pointer;font-size:12px;padding:5px 12px;border-radius:999px;border:1px solid #23262D;color:#A3A8B2}
.segb:hover{color:#EEF0F3}
.segb.on{color:var(--tc);background:var(--tb);border-color:var(--tc)}
.segb:focus-visible{outline:2px solid #6EA8FF;outline-offset:2px}
.hero{position:relative}
.hero::before{content:"";position:absolute;inset:-260px -400px -200px -400px;z-index:-1;pointer-events:none;
  background:radial-gradient(closest-side at 32% 48%,rgba(110,168,255,.15),transparent),
             radial-gradient(closest-side at 55% 40%,rgba(183,148,246,.10),transparent),
             radial-gradient(closest-side at 72% 58%,rgba(246,195,67,.06),transparent)}
.page{position:relative;z-index:0;overflow:hidden}
button.pill{font:inherit;font-size:13px;background:transparent;cursor:pointer;display:inline-flex;align-items:center;gap:8px}
button.pill:hover{color:#EEF0F3;border-color:#3A3F48}
.dot{width:8px;height:8px;border-radius:50%;display:inline-block}
.tabs{display:flex;flex-wrap:wrap;gap:10px 22px;font-size:13px}
.tabg{display:flex;align-items:center;gap:10px;min-width:0}
.tabl{font-size:10.5px;letter-spacing:.12em;text-transform:uppercase;color:#969CA7}
.tabr{display:flex;flex-wrap:wrap;gap:8px}
.tabr .pill{white-space:nowrap}
.mark{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:8px;vertical-align:-1px}
.heat{display:inline-block;padding:2px 6px;border-radius:4px;margin:-2px -6px -2px 0}
.dsub{display:block;font-size:11px;line-height:1.25;font-weight:400;color:#969CA7;margin-top:1px;white-space:nowrap}
.dsub.split{white-space:normal}
.tan .heat{margin-right:0}
.taphint{margin:0;font-size:13px;color:#A3A8B2}.taphint span{display:inline-block;width:7px;height:7px;border:solid #A3A8B2;border-width:0 2px 2px 0;transform:rotate(45deg) translate(-2px,-2px);margin:0 9px 0 3px}
.tap{cursor:pointer}.tap:hover{background:rgba(238,240,243,.06)}.tap:hover .more{color:#EEF0F3}
.more{all:unset;cursor:pointer;display:inline-block;width:24px;text-align:center;color:#A3A8B2}.more::before{content:"";display:inline-block;width:8px;height:8px;border:solid currentColor;border-width:0 2px 2px 0;transform:rotate(45deg) translate(-2px,-2px)}
.more[aria-expanded=true]{color:#EEF0F3}.more[aria-expanded=true]::before{transform:rotate(225deg) translate(-1px,-1px)}.more:focus-visible{outline:2px solid #6EA8FF;border-radius:4px}
.pstat{grid-column:1/-1;display:grid;grid-template-columns:repeat(9,auto);justify-content:space-between;gap:8px;padding:10px 12px;margin-top:4px;background:#14161B;border-radius:8px;cursor:default}.pstat[hidden]{display:none}
.pstat div{display:flex;flex-direction:column;gap:1px}.pstat b{font-size:15px !important;font-weight:600;color:#EEF0F3}.pstat span{font-size:11px;color:#969CA7}.pstat .allst{grid-column:1/-1;font-size:13px;color:#6EA8FF;padding-top:4px;justify-self:start}.pstat .allst:hover{text-decoration:underline}
.chip{display:inline-block;padding:2px 7px;border-radius:999px;font-size:12px;font-weight:500}
.arr{margin-left:4px;color:#EEF0F3}
button.sort{all:unset;cursor:pointer;display:inline-flex;align-items:center;gap:4px;text-transform:uppercase;letter-spacing:inherit}
button.sort:hover{color:#EEF0F3}
button.sort.on{color:var(--accent)}
button.sort .arrow::after{content:"";}
button.sort.on .arrow::after{content:"▼";font-size:8px}
button.sort.on.up .arrow::after{content:"▲"}
button.sort:focus-visible,button.pill:focus-visible{outline:2px solid #6EA8FF;outline-offset:2px}
#herotrack b{color:#EEF0F3;font-weight:600}
:has(> svg.wpc){container-type:inline-size}
@container (max-width: 330px){svg.wpc text[y="51.0"],svg.wpc text[y="121.0"]{display:none}}
@media (max-width:600px){
.page{padding-top:24px}.wrap{gap:28px}
.navr{display:contents !important}.navs{order:1}#navq{width:176px !important}
.navl{order:2;flex:0 0 100%;min-width:0;flex-wrap:nowrap;gap:20px;overflow-x:auto;scrollbar-width:none;white-space:nowrap;padding:6px 28px 6px 0;box-sizing:border-box;
  -webkit-mask-image:linear-gradient(90deg,#000 calc(100% - 28px),transparent);mask-image:linear-gradient(90deg,#000 calc(100% - 28px),transparent)}
.navl::-webkit-scrollbar{display:none}
.navl a{order:2;padding:4px 0}.navl>a:first-child{order:0}.navl a[href$="stats.html"],.navl a[href$="trade.html"],.navl a[href$="contracts.html"]{order:1}
.wrap>nav,#yourteam,.hero,#chart{order:-1}
.signup-hero{display:none}
.signup-late{display:block}
h1{font-size:40px}
.tabs{flex-direction:column;flex-wrap:nowrap;gap:8px}
.tabg{gap:8px}
.tabl{flex:0 0 58px}
.tabr{flex-wrap:wrap;row-gap:8px}.tabg{align-items:flex-start}.tabl{padding-top:7px}
.tabr::-webkit-scrollbar{display:none}

.tbl .trow{gap:6px;font-size:13px}
.tbl .who{white-space:normal;overflow:visible}
.tbl .thead{font-size:9.5px;letter-spacing:.02em}
.tbl .thead .arrow{display:none}
.pstat{grid-template-columns:repeat(5,1fr);gap:10px 6px}
.t3 .trow{grid-template-columns:minmax(0,1fr) 48px 48px 64px !important}
.t4 .trow{grid-template-columns:minmax(0,1fr) 42px 44px 58px 64px !important}
.tan .trow{grid-template-columns:20px minmax(0,1fr) 54px 54px 40px !important}
.tst .trow{grid-template-columns:15px minmax(0,1fr) 40px 46px 63px 40px !important;gap:4px !important}.tst .trow>:nth-child(5),.tst .who{white-space:nowrap}.tst .who{overflow:hidden;text-overflow:ellipsis}.tst .thead>span{white-space:normal;hyphens:manual;line-height:1.25}.tst .who .sub{display:block;margin-left:0 !important;font-size:11px;line-height:1.2}
.tst .trow>:last-child{display:none}
.tct .trow{grid-template-columns:22px minmax(0,1fr) 34px 54px 54px 62px !important}
.tct .trow>:nth-child(3),.tct .trow>:nth-child(5),.tct .trow>:nth-child(6){display:none}
}
"""


def hero_track(track, key):
    """The hero's credibility line: the shown race's record on seasons its model never saw."""
    if not track:
        return ""
    return (f"Tested on seasons the model never saw: <b>{e(track[0].lower() + track[1:])}</b>. "
            f'<a href="method.html#{key}" style="color: inherit; text-decoration: underline">How it\'s tested</a>')


def page(d):
    wide, lead, chart, legend = mvp_chart(d)
    h, sub = headline(wide, lead)
    chart_inner = chart.split(">", 2)[2].rsplit("</svg>", 1)[0] if "<svg" in chart else ""      # no-script fallback: MVP
    mvp_t, mvp_n = mvp_table(d)
    mip_t, mip_n = mip_table(d)
    roy_t, roy_n = roy_table(d)
    dpoy_t, dpoy_n = dpoy_table(d)
    nba_t, nba_n, nba_h = allnba_table(d)
    def_t, def_n, def_h = alldef_table(d)
    rook_t, rook_n, rook_h = allrookie_table(d)
    coy_t, coy_n = coy_table(d)
    clutch_t, clutch_n = clutch_table(d)
    star_t, star_h, star_n = allstar_table(d)
    smoy_t, smoy_n = smoy_table(d)
    races = race_data(d, {"allnba": nba_h, "alldef": def_h, "allstar": star_h, "allrookie": rook_h})
    mdays = [m[1] for m in d["markets"].values() if m[1] is not None]
    mday = day(max(mdays)) if mdays else "—"
    pstats = table_stats("".join((mvp_t, roy_t, mip_t, dpoy_t, nba_t, def_t, rook_t, clutch_t, star_t, smoy_t)))
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
{share_meta(h, sub, eyebrow="NBA awards race · " + SEASON, card={"colors": [ACCENT["mvp"], ACCENT["mvp"]], "tiles": [[("MVP · " if i == 0 else "") + last_name(show(p)), short(v), ACCENT["mvp"] if i == 0 else None] for i, (p, v) in enumerate(wide.iloc[-1].sort_values(ascending=False).head(3).items())]})}
<title>NBA Awards Race {SEASON}: MVP, DPOY &amp; ROY Chances · Nothing But Numbers</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&amp;family=JetBrains+Mono:wght@500&amp;display=swap" rel="stylesheet">
<style>{CSS}</style>
</head>
<body>
<div class="page"><div class="wrap">

{nav("awards")}

{your_team(d)}

<header class="hero" style="display: flex; flex-direction: column; gap: 14px">
<div style="font-size: 12px; letter-spacing: 0.12em; text-transform: uppercase; color: {DIM}">NBA awards race · {SEASON} · games through {day(d['today'])}</div>
<h1 id="headline">{e(h)}</h1>
<p id="headsub" style="margin: 0; font-size: 19px; line-height: 1.5; max-width: 720px; color: {MUTED}">{e(sub)}</p>
{changes_strip(d)}
<div role="tablist" aria-label="Award shown in the chart" class="tabs">
{tab_groups()}
</div>
</header>

<section id="chart" style="display: flex; flex-wrap: wrap; gap: 40px">
<div style="flex: 999 1 560px; display: flex; flex-direction: column; gap: 16px; min-width: 0">
<div style="display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 8px">
<div style="display: flex; flex-wrap: wrap; align-items: center; gap: 10px 14px"><h2 id="chart-title">MVP · chance of winning, day by day</h2>
<div class="seg cseg" id="modeseg" role="group" aria-label="What the chart shows"><button type="button" class="segb on" data-m="voters">Voters</button><button type="button" class="segb" data-m="des">Most deserving</button></div><div class="seg cseg" id="chart-seg" role="group" aria-label="Team shown in the chart" hidden></div></div><div class="legend" id="chart-legend">{legend}</div>
</div>
<div class="chartwrap" style="position: relative"><div class="chart"><svg id="chart-svg" viewBox="0 0 700 300" style="width: 100%; height: auto" role="img">{chart_inner}</svg></div>
<div id="tip" class="tip" hidden></div></div>
<div style="display: flex; justify-content: flex-end; align-items: center; gap: 10px; flex-wrap: wrap">{share_button("#chart-title", "Share this race")}<button type="button" id="saverace" style="cursor: pointer; font: inherit; font-size: 13px; color: {INK}; background: transparent; border: 1px solid {LINE}; border-radius: 999px; padding: 5px 12px; white-space: nowrap">Save image</button><select id="savewho" aria-label="Player on the saved image" hidden style="font: inherit; font-size: 13px; color: {INK}; background: #0C0D10; border: 1px solid {LINE}; border-radius: 999px; padding: 5px 10px; max-width: 190px"></select></div>
<!-- the track record sits under the chart, not in the hero (user, Dec 26) -->
<p id="herotrack" class="sub" style="margin: 8px 0 0; line-height: 1.5; max-width: 640px">{hero_track(track_record("mvp", d["models"]["mvp"])[3] if "mvp" in d.get("models", {}) else "", "mvp")}</p>
<div id="movers-left"></div>
</div>
<div style="flex: 1 1 280px; display: flex; flex-direction: column; gap: 14px">
<div style="display: flex; flex-direction: column; gap: 3px"><h2 id="today-title">Today</h2><div class="sub" id="today-sub"></div></div>
<div id="today-bars" style="display: flex; flex-direction: column; gap: 14px"></div>
<div id="track" class="sub" style="line-height: 1.5"></div>
<div id="movers" style="display: flex; flex-direction: column; gap: 12px; border-top: 1px solid #23262D; padding-top: 16px; margin-top: 6px"></div>
</div>
</section>
<div class="signup-late">{signup(compact=True)}</div>
<div id="changes">{changes_card(d, "awards")}</div>

<section class="pair view" data-view="mvp" id="mvp-views">
<div class="main">{section_head('MVP · four ways to call it', 'Our voter model, the betting market, Basketball-Reference’s tracker, and who deserves it: rank by wins added so far', ACCENT['mvp'])}{mvp_t}</div>
<div class="side">{mvp_n}</div>
</section>

<section class="pair view" data-view="roy" id="roy-view">
<div class="main">{section_head('Rookie of the Year · who wins it, and who has earned it', 'Our voter model’s chance of winning, beside wins added so far among rookies', ACCENT['roy'])}{roy_t}</div>
<div class="side">{roy_n}</div>
</section>

<section class="pair view" data-view="mip" id="mip-view">
<div class="main">{section_head('Most Improved · three ways to call it', 'Our voter model’s chance of winning, beside the market and who has improved most', ACCENT['mip'])}{mip_t}</div>
<div class="side">{mip_n}</div>
</section>

<section class="pair view" data-view="dpoy" id="dpoy-view">
<div class="main">{section_head('Defensive Player · four ways to call it', 'Our voter model’s chance of winning, the market, who deserves it, and how hard his assignments are', ACCENT['dpoy'])}{dpoy_t}</div>
<div class="side">{dpoy_n}</div>
</section>

<section class="pair view" data-view="smoy" id="smoy-view">
<div class="main">{section_head('Sixth Man · ' + ('three' if d['markets']['smoy'][0] else 'two') + ' ways to call it', 'Our voter model’s chance of winning' + (', the market,' if d['markets']['smoy'][0] else '') + ' and who has done the most off the bench (wins added in bench minutes)', ACCENT['smoy'])}{smoy_t}</div>
<div class="side">{smoy_n}</div>
</section>

<section class="pair view" data-view="allstar" id="allstar-table">
<div class="main">{section_head('All-Star · who voters will pick, and who has earned it', 'Twelve a conference; wins added so far for who deserves it', ACCENT['allstar'])}{star_t}</div>
<div class="side">{star_n}</div>
</section>

<section class="pair view" data-view="coy" id="coy-table">
<div class="main">{section_head('Coach of the Year · voters, the betting line, and who has earned it', 'Chance of winning; record against the preseason betting line; deserving ranks wins beyond what the players explain', ACCENT['coy'])}{coy_t}</div>
<div class="side">{coy_n}</div>
</section>

<section class="pair view" data-view="clutch" id="clutch-table">
<div class="main">{section_head('Clutch Player of the Year · voters and who has earned it', 'Voters’ chance next to the efficiency rank, in the last five minutes with the score within five', ACCENT['clutch'])}{clutch_t}</div>
<div class="side">{clutch_n}</div>
</section>

<section class="pair view" data-view="allnba" id="allnba-table">
<div class="main">{section_head('All-NBA · who deserves it, and where voters will put him', 'Ranked by wins added so far; five a team, no positions', ACCENT['allnba'])}{nba_t}</div>
<div class="side">{nba_n}</div>
</section>

<section class="pair view" data-view="allrookie" id="allrookie-table">
<div class="main">{section_head('All-Rookie · who deserves it, and where voters will put him', 'Ranked by wins added so far among rookies; five a team, no positions', ACCENT['allrookie'])}{rook_t}</div>
<div class="side">{rook_n}</div>
</section>

<section class="pair view" data-view="alldef" id="alldef-table">
<div class="main">{section_head('All-Defensive · who deserves it, and where voters will put him', 'Ranked by defensive wins added so far; five a team, no positions', ACCENT['alldef'])}{def_t}</div>
<div class="side">{def_n}</div>
</section>

<footer style="font-size: 12px; color: {DIM}; line-height: 1.6; border-top: 1px solid {LINE}; padding-top: 20px; max-width: 760px">
<span style="color: {MUTED}">How to read this.</span> The chart, the list beside it and every “Voters” column predict how voters
will vote, from models trained on every vote since 2015-16. “Deserving” ranks who has actually earned it, and the two can disagree.
“Market” is the Polymarket price on {mday}, with the house margin taken out for MVP; elsewhere only players with real betting behind their price are shown, and a dash means there isn’t any.
Early in the season a hot or cold week moves these a lot.
</footer>

</div></div>
<script>{"".join((Path(__file__).parent / f).read_text() for f in ("save_image.js", "award_image.js"))}{CHART_JS.replace("__PSTATS__", json.dumps(pstats)).replace("__THROUGH__", day(d["today"])).replace("__RACES__", races).replace("__TIERC__", json.dumps(TIER))}</script>
</body>
</html>
"""


FREEZE = [False]          # set by --publish: only the nightly run makes the weekly frozen copy


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(SITE / "index.html"))
    ap.add_argument("--players", action="store_true", help="build the player pages, links and search even while PLAYER_PAGES is off")
    ap.add_argument("--publish", action="store_true", help="commit and push the page (only with the default --out)")
    ap.add_argument("--refit", action="store_true", help="refit the latest award snapshot first (new absence overrides; "
                    "saved data and the saved injury report only, no network), replacing that night's snapshot")
    args = ap.parse_args()
    if args.refit:
        import update_master as UM
        os.environ["NBN_OFFLINE"] = "1"             # saved data only (nba_viz_utils.cached_fetch, the injury report)
        try:
            UM.award_snapshot(refresh=False, day=pd.read_parquet(A.AWARD_HISTORY, columns=["DATE"])["DATE"].max())
        finally:
            os.environ.pop("NBN_OFFLINE", None)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    FREEZE[0] = args.publish
    d = gather()
    import cards as CARD_LIB
    CARDS[0] = CARD_LIB.Cards(out.parent, pd.Timestamp(d["today"]))
    import player_pages as PP
    me = sys.modules[__name__]
    players_on = PLAYER_PAGES or args.players
    if players_on:
        NAV_ON[0] = True
        for k, who in PP.roster(d, me).items():
            PLAYER_FILES[k] = PP.page_path(show(who["name"]))
            PLAYER_EXTRA.update({k: who} if who.get("extra") else {})
    pages = [(out, accent_names(page(d))), (out.with_name("method.html"), accent_names(method_page(d))),
             (out.with_name("about.html"), about_page(d))]
    if d.get("contracts") is not None:
        pages.append((out.with_name("contracts.html"), accent_names(contracts_page(d))))
    if d.get("standings") is not None:
        pages.append((out.with_name("standings.html"), standings_page(d)))
        pages.append((out.with_name("teams.html"), TEAMS_REDIRECT))     # the old hub (Dec 18): old links land on the standings
        _bsp = ball_screens_page(d)
        if _bsp:
            pages.append((out.with_name("ball-screens.html"), _bsp))
        _ptp = play_types_page(d)
        if _ptp:
            pages.append((out.with_name("play-types.html"), _ptp))
        _shp = shots_page(d)
        if _shp:
            pages.append((out.with_name("shots.html"), _shp))
        _n = _night()
        if _n and _n[0]:
            for _dt in _n[0]:
                pages.append((out.parent / night_file(_dt), night_page(d, _dt)))
                for _s in _n[0][_dt]:
                    pages.append((out.parent / game_file(_s), game_page(d, _s)))
            pages.append((out.with_name("latest-games.html"), night_page(d, list(_n[0])[-1], latest=True)))
            pages.append((out.with_name("last-night.html"), LAST_NIGHT_REDIRECT))     # its name for its first hour (Dec 19)
    if d.get("trade") is not None:
        pages.append((out.with_name("trade.html"), trade_page(d)))
    if d.get("players") is not None:
        pages.append((out.with_name("players.html"), accent_names(players_page(d))))
        for _k in (2, 3):
            _p3 = players3_page(d, _k)
            if _p3:
                pages.append((out.with_name(f"players-{_k}yr.html"), accent_names(_p3)))
    try:                                             # once, for the team pages, the player pages and lineups.html
        import lineups_page as LU
        d["lineups"] = LU.table(d, me, pd.read_parquet(ROOT / "data" / "df_master_current.parquet"))
    except Exception as ex:
        print(f"⚠️ lineups left out ({type(ex).__name__}: {ex})")
    if d.get("standings") is not None and d.get("roster") is not None:
        for t in d["standings"]["TEAM"]:
            try:
                pages.append((out.with_name(team_file(t)), accent_names(team_page(d, t))))
            except Exception as ex:
                print(f"⚠️ {t} page left out ({type(ex).__name__}: {ex})")
    if players_on:
        try:
            master = pd.read_parquet(ROOT / "data" / "df_master_current.parquet")
            for rel, text in PP.build(d, me, master):
                pages.append((out.parent / rel, accent_names(text)))
        except Exception as ex:
            print(f"⚠️ player pages left out ({type(ex).__name__}: {ex})")
        (out.parent / "search.json").write_text(search_index(d))
        try:                                         # the stat leaders: the page, and the full lists it fetches
            import stats_page
            for rel, text in stats_page.build(d, me, master):
                pages.append((out.with_name(rel), accent_names(text))) if rel.endswith(".html") else out.with_name(rel).write_text(text)
        except Exception as ex:
            print(f"⚠️ stats page left out ({type(ex).__name__}: {ex})")
        try:
            import compare as CMP
            pages.append((out.with_name(CMP.FILE), CMP.page(d, me, master)))
        except Exception as ex:
            print(f"⚠️ comparison page left out ({type(ex).__name__}: {ex})")
        if d.get("lineups") is not None:
            try:
                pages.append((out.with_name(LU.FILE), LU.page(d, me, master)))
            except Exception as ex:
                print(f"⚠️ lineups page left out ({type(ex).__name__}: {ex})")
    try:                                             # skill leaderboards: the hub and one page per skill
        import skills as SK
        sk_master = pd.read_parquet(ROOT / "data" / "df_master_current.parquet")
        for rel, text in SK.build(d, me, sk_master):
            pages.append((out.parent / rel, accent_names(text)))
    except Exception as ex:
        print(f"⚠️ skill pages left out ({type(ex).__name__}: {ex})")
    try:                                             # Ask's data files (site ask/ folder; not published until Ask launches)
        import ask_data
        print(ask_data.build(d, sk_master, out.parent / "ask"))
    except Exception as ex:
        print(f"⚠️ Ask data left out ({type(ex).__name__}: {ex})")
    try:                                             # a link per award race with its own preview card (Dec 27)
        print(f"wrote {race_share_pages(out.parent, d.get('star_des_lead'))} award share links")
    except Exception as ex:
        print(f"⚠️ award share links left out ({type(ex).__name__}: {ex})")
    try:                                             # the hot and cold table's own link and card (Dec 29)
        import stats_page
        print(f"wrote {stats_page.hot_cold_share_page(out.parent, sys.modules[__name__])} hot-cold share link")
    except Exception as ex:
        print(f"⚠️ hot-cold share link left out ({type(ex).__name__}: {ex})")
    for path, text in pages:
        path.parent.mkdir(parents=True, exist_ok=True)
        text = finish_page(path, text, out.parent)
        path.write_text(with_counter(with_icons(text)))
        if path.parent == out.parent:
            print(f"wrote {path}")
    print(f"wrote {sum(1 for x, _ in pages if x.parent.name == 'players')} player pages, "
          f"{sum(1 for x, _ in pages if x.parent.name == 'skills')} skill pages")
    mine = {x.resolve() for x, _ in pages if x.parent.name == "players"}
    if len(mine) > 300:                              # a player who's gone (retired, waived) loses his page; a short run removes nothing
        for f in (out.parent / "players").glob("*.html"):
            if f.resolve() not in mine:
                f.unlink()
                print(f"removed {f.name}: no longer a page")
    import shutil
    for f in (ROOT / "site" / "icons").glob("*"):                 # the site icon, at the site's root
        shutil.copy(f, out.parent / f.name)
    if out.parent.resolve() == SITE.resolve():                   # search engines: every page, and leave to crawl
        import seo
        print(f"sitemap lists {seo.write(out.parent)} pages")
    if CARDS[0] is not None:
        label = "Games through " + day(d["today"])
        print(f"drew {CARDS[0].write(label)} share cards")
    if args.publish:
        # hold the publish when today's numbers are broken (the site keeps yesterday's); warnings still go out
        sys.path.insert(0, str(ROOT / "pipeline"))
        import health
        e1, w1 = health.check_snapshot(pd.read_parquet(A.AWARD_HISTORY))
        e2, w2 = health.check_standings(d.get("standings"))
        try:                                     # pages against each other and the data, stale pages and data (warnings)
            _, w3 = health.check_site(out.parent, pd.read_parquet(A.AWARD_HISTORY))
        except Exception as ex:
            w3 = [f"site check failed ({type(ex).__name__}: {ex})"]
        for w in w3:
            print("⚠️ site check:", w)
        # Ask regression test (site/tests/ask_regress.js): real questions and phrasing sweeps replayed through the
        # answer code, free. A failure warns (it shouldn't hold the nightly numbers back), and says which question.
        try:
            import shutil
            node = shutil.which("node") or str(Path.home() / ".local" / "node" / "bin" / "node")
            rt = subprocess.run([node, str(ROOT / "site" / "tests" / "ask_regress.js")], capture_output=True, text=True, timeout=180)
            print(rt.stdout.strip().splitlines()[-1] if rt.stdout.strip() else "Ask regression test: no output")
            if rt.returncode:
                w3.append("Ask regression test failed: " + " | ".join(l for l in rt.stdout.splitlines() if l.startswith("FAIL"))[:400])
        except Exception as ex:
            print(f"⚠️ Ask regression test didn't run ({type(ex).__name__}: {ex})")
        if w1 + w2 + w3:
            health.notify("Awards site: check these", "; ".join(w1 + w2 + w3))
        if e1 + e2:
            health.notify("Awards site NOT published", "; ".join(e1 + e2))
            sys.exit(1)
        publish(out)


# GoatCounter (goatcounter.com): free, no cookies, no consent banner needed. The site's code is the part before
# .goatcounter.com in its dashboard address; empty means no counter on the pages.
GOATCOUNTER = "nothingbutnumbers"


# Besides page views: an event per award tab opened ("tab/mvp"), per trade machine verdict shown ("trade/verdict"),
# and how long a page stayed in front, in buckets ("time/standings/1-3m"), sent once when the visitor leaves.
# GoatCounter keeps no visitor IDs, so these are counts, not sessions.
COUNTER_EVENTS = """<script>
(function () {
  var page = (location.pathname.split("/").pop() || "index.html").replace(".html", "");
  function ev(path) { if (window.goatcounter && goatcounter.count) goatcounter.count({path: path, title: path, event: true}); }
  document.addEventListener("click", function (x) {
    var t = x.target.closest && x.target.closest("[role=tab][data-race]");
    if (t) ev("tab/" + t.dataset.race);
  });
  var seen = 0, since = Date.now(), sent = false;
  document.addEventListener("visibilitychange", function () {
    if (document.visibilityState === "hidden") { seen += Date.now() - since; send(); } else since = Date.now();
  });
  function send() {
    if (sent) return; sent = true;
    var s = seen / 1000, b = s < 10 ? "0-10s" : s < 30 ? "10-30s" : s < 60 ? "30-60s" : s < 180 ? "1-3m" : s < 600 ? "3-10m" : "10m+";
    ev("time/" + page + "/" + b);
  }
  window.trackVerdict = function () { if (!window._tv) { window._tv = 1; ev("trade/verdict"); } };
})();
</script>"""


# Buttondown (buttondown.com): the newsletter. Its username is the part after buttondown.com/ in the newsletter's
# address; empty means no signup form on the pages.
BUTTONDOWN = "nothingbutnumbers"
SIGNUP_PITCH = ("The NBA week in your inbox: who moved in every award race, which teams' projections rose and fell, "
                "and the trades. Once a week, free.")


SIGNUP_HOOKS = {  # (lead line, the rest) by what the page is about; every one is a section the weekly email always has
    "awards": ("Who moved in every award race, in one weekly email.", "Plus the standings and the trades."),
    "standings": ("Which teams rose and fell, in one weekly email.", "Plus the award races and the trades."),
    "trades": ("The week's trades and what they changed, in one weekly email.", "Plus the award races and the standings."),
}


def signup(compact=False, hook="awards"):
    """The email signup form: a slim bar on the first screen (compact), a line above the footer."""
    if not BUTTONDOWN:
        return ""
    if compact:
        return (f'<form class="signup-bar" action="https://buttondown.com/api/emails/embed-subscribe/{BUTTONDOWN}" method="post" '
                f'target="_blank" style="display: flex; flex-wrap: wrap; align-items: center; gap: 8px 12px; margin: 0; '
                f'border: 1px solid {LINE}; border-radius: 10px; padding: 10px 12px 10px 16px; max-width: 720px">'
                f'<span style="flex: 1 1 220px; font-size: 14px; color: {MUTED}"><b style="color: {INK}; font-weight: 600">'
                f'{SIGNUP_HOOKS[hook][0]}</b> {SIGNUP_HOOKS[hook][1]} Free, unsubscribe anytime. We’ll email you a link to confirm.</span>'
                f'<span style="display: flex; gap: 8px; flex: 1 1 300px">'
                f'<input type="email" name="email" required placeholder="you@example.com" aria-label="Email address" autocomplete="email" '
                f'style="flex: 1 1 auto; min-width: 0; background: #0C0D10; border: 1px solid {LINE}; border-radius: 6px; color: {INK}; '
                f'padding: 8px 10px; font: inherit; font-size: 14px">'
                f'<input type="hidden" name="embed" value="1">'
                f'<button type="submit" style="background: {INK}; color: #0C0D10; border: 0; border-radius: 6px; padding: 8px 14px; '
                f'font: inherit; font-size: 14px; font-weight: 600; cursor: pointer; white-space: nowrap">Get the email</button></span></form>')
    form = (f'<form action="https://buttondown.com/api/emails/embed-subscribe/{BUTTONDOWN}" method="post" target="_blank" '
            f'style="display: flex; gap: 8px; flex-wrap: wrap; margin: 0">'
            f'<input type="email" name="email" required placeholder="you@example.com" aria-label="Email address" autocomplete="email" '
            f'style="flex: 1 1 220px; min-width: 0; background: #0C0D10; border: 1px solid {LINE}; border-radius: 6px; color: {INK}; '
            f'padding: 10px 12px; font: inherit; font-size: 14px">'
            f'<input type="hidden" name="embed" value="1">'
            f'<button type="submit" style="background: {INK}; color: #0C0D10; border: 0; border-radius: 6px; padding: 10px 16px; '
            f'font: inherit; font-size: 14px; font-weight: 600; cursor: pointer">Get the email</button></form>'
            f'<div style="font-size: 12px; color: {DIM}; margin-top: 6px">One email a week. Unsubscribe anytime; your address is used for nothing else.</div>')
    return (f'<div class="signup" style="display: flex; flex-wrap: wrap; gap: 12px 24px; align-items: center; '
            f'border-top: 1px solid {LINE}; padding: 20px 0 4px; font-size: 14px; color: {MUTED}">'
            f'<span style="flex: 1 1 280px">{SIGNUP_PITCH}</span><div style="flex: 1 1 340px">{form}</div></div>')


ICON_TAGS = ('<link rel="icon" href="/favicon.ico" sizes="any">\n<link rel="icon" type="image/png" sizes="32x32" href="/favicon-32.png">\n'
             '<link rel="apple-touch-icon" href="/apple-touch-icon.png">')


def with_icons(text):
    """The site icon (site/icons, a placeholder until a designed logo) on every page."""
    return text if 'rel="icon"' in text else text.replace("</head>", ICON_TAGS + "\n</head>", 1)


_REL = re.compile(r'\b(href|src|action)="(?!https?:|/|#|\.\./|mailto:|data:|javascript:|[\'$+{])(?:\./)?([^"]*)"')


def with_parent_links(text):
    """A page one folder down (players/) spells its links out as ../x rather than leaning on <base href="../">:
    browsers honor the base tag, but link checkers, crawlers and reader tools often read the raw href."""
    head, sep, body = text.partition("<body")
    return head + sep + _REL.sub(lambda m: f'{m[1]}="../{m[2]}"', body)


def share_button(text_from="h1", label="Share"):
    """A Share button: the phone's share sheet where there is one, else copies the link. The link unfurls into the
    page's share card. text_from: a CSS selector whose text goes along with the link."""
    return (f'<button type="button" class="share-btn" data-from="{text_from}" style="cursor: pointer; font: inherit; '
            f'font-size: 13px; color: {INK}; background: transparent; border: 1px solid {LINE}; border-radius: 999px; '
            f'padding: 5px 12px; white-space: nowrap">↗ {label}</button>')


def save_button(id="savetop"):
    """The button beside Share that saves the page's list as a picture (top_script wires it up)."""
    return (f'<button type="button" id="{id}" style="cursor: pointer; font: inherit; font-size: 13px; color: {INK}; background: transparent; '
            f'border: 1px solid {LINE}; border-radius: 999px; padding: 5px 12px; white-space: nowrap">Save image</button>')


def top_js():
    return "".join((Path(__file__).parent / f).read_text() for f in ("save_image.js", "top_image.js"))


def top_script(spec, what, name):
    """The script that draws a fixed top-10 list (top_image.js's t) when Save image is pressed."""
    t = json.dumps(spec, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    return (f"<script>{top_js()}\nconst TOP = {t};\n"
            f"document.getElementById('savetop').onclick = function () {{ saveButton(this, '{what}', () => [topImage(TOP), '{name}.png']); }};</script>")


SHARE_JS = """<script>
document.querySelectorAll('.share-btn').forEach(b => {
  const label = b.textContent;
  b.onclick = async () => {
    const url = location.origin + location.pathname + (document.getElementById('lrows') ? location.search : '') + location.hash;   // the lineups page keeps its view
    const el = document.querySelector(b.dataset.from), text = el ? el.textContent.trim() : document.title;
    if (window.goatcounter && goatcounter.count) goatcounter.count({path: 'share' + location.pathname, title: 'share', event: true});
    if (navigator.share && matchMedia('(pointer: coarse)').matches) {
      try { await navigator.share({title: document.title, text: text, url: url}); } catch (e) {}
      return;
    }
    try { await navigator.clipboard.writeText(url); b.textContent = 'Link copied'; }
    catch (e) { prompt('Copy this link', url); }
    setTimeout(() => b.textContent = label, 2000);
  };
});
</script>"""


ASK_TAB = [os.environ.get("NBN_ASK_TAB") != "0"]   # the floating Ask tab (site/ask_widget.py): on since the soft launch, Dec 21, 2026; "0" builds without it


def race_share_pages(site_dir, star_lead=None):
    """One link per award race (awards/mip.html, awards/mvp.html...) with its own preview card, drawn nightly, that sends
    the visitor on to that race on the home page. Dec 27: a Most Improved post linked /#mip, and X showed the home page's
    MVP card (X ignores the #), a week old at that. Reads the Ask files just written (awards.json, deserving.json)."""
    f = Path(site_dir) / "ask" / "f"
    odds, worth = json.loads((f / "awards.json").read_text())["races"], json.loads((f / "deserving.json").read_text())
    n = 0
    for key, short_name, race, _, color in RACES:
        rows = odds.get(race) or []
        if key in ("allnba", "alldef", "allrookie", "allstar") or len(rows) < 3:
            continue
        top = rows[:3]
        des = (worth.get(race.replace(" (win)", "")) or {}).get("rows") or []
        best = des[0]["name"] if des else None
        lead = last_name(show(top[0]["player"]))
        if best and A.norm_name(best) != A.norm_name(top[0]["player"]):
            head = f"{lead} leads the {short_name} odds. {last_name(show(best))} deserves it most"
        else:
            head = f"{lead} leads the {short_name} race" + (" and deserves it most" if best else "")
        tiles = [[(f"{short_name} · " if i == 0 else "") + last_name(show(r["player"])), short(r["chance"]), color if i == 0 else None] for i, r in enumerate(top[:2])]
        tiles.append(["Deserves it most", last_name(show(best)), color] if best else [last_name(show(top[2]["player"])), short(top[2]["chance"]), None])
        desc = f"Who deserves {short_name} vs. who voters will pick: the odds for every candidate, updated every night."
        path = f"awards/{key}.html"
        meta = share_meta(head, desc, path, eyebrow=f"{short_name} · {SEASON}", card={"colors": [color, color], "tiles": tiles})
        go = f"/?ref=share-{key}#{key}"            # ref: GoatCounter lists the click under its referrers (the forward hides X)
        out = Path(site_dir) / path
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex">
{meta}
<title>{e(short_name)} race {SEASON} · Nothing But Numbers</title>
<meta http-equiv="refresh" content="0; url={go}">
<script>location.replace("{go}");</script>
</head><body><p><a href="{go}">The {e(short_name)} race</a></p></body></html>
""")
        n += 1
    return n + allstar_share_page(site_dir, star_lead, worth)


def allstar_share_page(site_dir, star_lead, worth, conf="East"):
    """awards/allstar-east.html: the All-Star deserving view's link (Dec 28: a post linking /#allstar-deserving showed the
    MVP card). The card: who the numbers would add, and their wins added; the link opens /#allstar-deserving (East)."""
    if not star_lead or conf not in star_lead:
        return 0
    head, desc = star_lead[conf]
    rows = [r for r in (worth.get("All-Star") or {}).get("rows") or [] if r.get("conf") == conf]
    wins = {A.norm_name(r["name"]): r["value"] for r in rows}
    named = [r["name"] for r in rows if r["name"] in head][:3]
    tiles = [[("Left off · " if i == 0 else "") + last_name(show(nm)), f"{wins[A.norm_name(nm)]:.1f} wins", ACCENT["allstar"] if i == 0 else None]
             for i, nm in enumerate(named)]
    if not tiles:
        tiles = [[("Most deserving · " if i == 0 else "") + last_name(show(r["name"])), f"{r['value']:.1f} wins", ACCENT["allstar"] if i == 0 else None]
                 for i, r in enumerate(rows[:3])]
    path, go = f"awards/allstar-{conf.lower()}.html", f"/?ref=share-allstar-{conf.lower()}#allstar-deserving"
    meta = share_meta(head, desc, path, eyebrow=f"{conf} All-Stars · who deserves it · {SEASON}",
                      card={"colors": [ACCENT["allstar"], ACCENT["allstar"]], "tiles": tiles})
    out = Path(site_dir) / path
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex">
{meta}
<title>{conf} All-Stars {SEASON}: who deserves it · Nothing But Numbers</title>
<meta http-equiv="refresh" content="0; url={go}">
<script>location.replace("{go}");</script>
</head><body><p><a href="{go}">The {conf} All-Stars who deserve it</a></p></body></html>
""")
    return 1


# Readability (Dec 27, 2026, a designer's read of the site: too much small, faint gray text). The faintest gray went
# from #7C828D to #969CA7 everywhere; section notes and footers go a step lighter and larger; table headers 10.5px.
READABLE_CSS = ('<style id="readable">.sub, .foot, footer { color: #A3A8B2 !important; font-size: 13px !important; line-height: 1.5; } '
                '.sort, .thead > span { font-size: 10.5px !important; } '
                'h1 { overflow-wrap: break-word; } @media (max-width: 340px) { h1 { font-size: 32px !important; } } '
                # the homepage's first screen on a phone (Dec 27, the user: "does this feel crowded"): a smaller headline and
                # summary, links up top marked by color and weight rather than dotted underlines, three change lines, the
                # followed team in two lines with the rest behind "more"
                '.hero a.tlink, #yourteam a.tlink, #yourteam a.plink { text-decoration: none !important; } '
                '@media (max-width: 600px) { .hero h1 { font-size: 32px !important; line-height: 1.1 !important; } '
                '#headsub { font-size: 17px !important; } .nteaser { display: none !important; } '
                '#yourteam:not(.open) .ytp ~ .ytp { display: none; } } #yourteam { border-top: 0 !important; padding-top: 0 !important; } .chg .sub { font-size: 12px !important; }</style>')


def signup_spot(text, start):
    """Where the slim signup bar goes: after the page's first content section, or its second when the first is a
    one-liner (a team page's "Since yesterday"), so it comes after something worth reading (Dec 27)."""
    end = text.find("</section>", start)
    if end < 0:
        return -1
    if end - start < 1500:
        nxt = text.find("</section>", end + 10)
        if nxt > 0:
            end = nxt
    return end + len("</section>")


# Win-probability chart labels at a steady size (Dec 27, designer pass): the chart's text is in viewBox units, so on a
# wide desktop card "LAC", "75%" and "Q1" scaled to ~32px. Undo the scale on the label group, ~12.5px at any width.
WPC_FIT_JS = """<script id="wpcfit">(function () {
  function fit() { document.querySelectorAll('svg.wpc').forEach(function (sv) {
    var k = sv.getBoundingClientRect().width / 600; if (!k) return;
    sv.querySelectorAll('g[font-size]').forEach(function (g) {
      g.setAttribute('font-size', (12.5 / k).toFixed(2));
      g.querySelectorAll('text[font-size]').forEach(function (t) { t.setAttribute('font-size', (11.5 / k).toFixed(2)); });
    });
  }); }
  fit(); addEventListener('resize', fit);
})();</script>"""


GAME_HOW = "the line climbs as the home team (top label) gets likelier to win, and blue marks the swing. Upset: the winner had under 35% at tip."     # shorter (user, Dec 27); the method page has the rest


# shared style and the Ask widget as files of their own (repo size plan step 2, user OK Dec 28): a design tweak changes
# 3 files, not ~1,150 pages. No ?v= on the links (a hash would change every page again); GitHub Pages caches 10 minutes.
EXTERNAL = [os.environ.get("NBN_EXTERNAL") != "0"]
SITE_CSS_LINK = '<link rel="stylesheet" href="/site.css">'
_STATIC_DONE = set()


def write_static(site_dir):
    """site.css, ask/widget.css and ask/widget.js in the site folder, rewritten only if they changed."""
    import ask_widget
    for rel, body in (("site.css", CSS), ("ask/widget.css", ask_widget.CSS), ("ask/widget.js", ask_widget.JS)):
        f = Path(site_dir) / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        if not f.exists() or f.read_text() != body:
            f.write_text(body)


def finish_page(path, text, site_dir):
    """What every page gets on its way out: footer links, the signup forms, ../ links one folder down."""
    if EXTERNAL[0]:
        if str(site_dir) not in _STATIC_DONE:
            write_static(site_dir)
            _STATIC_DONE.add(str(site_dir))
        text = text.replace(f"<style>{CSS}</style>", SITE_CSS_LINK, 1).replace(f"<style>{CSS}", SITE_CSS_LINK + "\n<style>", 1)
    if 'id="readable"' not in text:
        text = text.replace("</head>", READABLE_CSS + "\n</head>", 1)
    if ASK_TAB[0]:
        import ask_widget
        if not ask_widget.CODES:
            ask_widget.CODES.update({team_file(t): t for t in _ALL_TEAMS})
        text = ask_widget.add(path, text, {team_file(t): team_name(t) for t in _ALL_TEAMS}, live=True, external=EXTERNAL[0])
    here = {**{h: k for h, _, k in PLAYER_NAV}, "players-2yr.html": "players", "players-3yr.html": "players"}
    hero = text.find('<header class="hero"')
    if path.parent == site_dir and path.name in here and hero >= 0:          # the Players pages' link row, first thing on the page
        cut = text.index(">", hero) + 1
        text = text[:cut] + "\n" + players_subnav(here[path.name]) + text[cut:]
    foot = text.rfind("<footer")
    sect = {"standings.html": "m-standings", "players.html": "m-players", "players-2yr.html": "m-players", "players-3yr.html": "m-players", "compare.html": "m-players", "lineups.html": "m-lineups", "contracts.html": "m-contracts",
            "trade.html": "m-trades", "skills.html": "m-skills", "stats.html": "m-players", "teams.html": "m-standings", "ball-screens.html": "m-standings", "play-types.html": "m-standings", "shots.html": "m-standings", "latest-games.html": "m-standings"}.get(path.name, "m-players" if path.parent.name == "players" else
                                           "m-standings" if path.parent.name == "games" else
                                           "m-skills" if path.parent.name == "skills" else
                                           "m-standings" if path.name in {team_file(t) for t in _ALL_TEAMS} else "")
    if foot >= 0 and "foot-links" not in text[foot:]:            # the site's own links: a row of their own
        how = "How the models work, and how often they've been right" if path.name == "index.html" else "How it works"
        row = (f'<div class="foot-links" style="display: flex; flex-wrap: wrap; gap: 6px 20px; margin-top: 14px; padding-top: 12px; '
               f'border-top: 1px solid {LINE}; font-size: 13px">'
               f'<a href="method.html{"#" + sect if sect else ""}" style="color: {MUTED}; text-decoration: underline">{how}</a>'
               f'<a href="about.html" style="color: {MUTED}; text-decoration: underline">About this site</a></div>')
        text = text[:foot] + text[foot:].replace("</footer>", row + "</footer>", 1)
    foot = text.rfind("<footer")
    if foot >= 0 and path.name != "index.html":                   # a line above the footer (the homepage has its bar up top)
        text = text[:foot] + signup() + "\n" + text[foot:]
    # the slim signup bar right under the page's top section (the homepage places its own; the trade machine's
    # first screen belongs to the verdict)
    if (path.parent.name in ("players", "skills", "games") or path.name in {"standings.html", "players.html", "contracts.html", "skills.html", "stats.html", "teams.html", "ball-screens.html", "play-types.html", "shots.html", "latest-games.html"}
            or path.name in {team_file(t) for t in _ALL_TEAMS}) and "signup-bar" not in text:
        spot = "<!--signup-->" if "<!--signup-->" in text else "</header>"     # player pages: under his numbers
        hd = text.find(spot)
        if hd >= 0:
            hd = signup_spot(text, hd + len(spot))
        if hd >= 0:
            hook = ("standings" if path.name in ("standings.html", "teams.html", "ball-screens.html", "play-types.html", "shots.html", "latest-games.html") or path.parent.name == "games" or path.name in {team_file(t) for t in _ALL_TEAMS}
                    else "trades" if path.name == "contracts.html" else "awards")
            text = text[:hd] + "\n" + signup(compact=True, hook=hook) + text[hd:]
    if 'class="wpc"' in text and "svg.wpc" not in text:
        text = text.replace("</body>", GAME_JS + "\n</body>", 1)
    if 'class="wpc"' in text and 'id="wpcfit"' not in text:
        text = text.replace("</body>", WPC_FIT_JS + "\n</body>", 1)
    if 'class="share-btn"' in text and "querySelectorAll('.share-btn')" not in text:
        text = text.replace("</body>", SHARE_JS + "\n</body>", 1)
    if path.parent != site_dir:
        text = with_parent_links(text)
    return text


def with_counter(text):
    if not GOATCOUNTER:
        return text
    # count the page alone: "/?v=…" (cache-busting) and "/" are one page; events pass their own path and are unaffected
    # ?nocount on any page stops this browser's visits being counted, on every page from then on (count.js skips when
    # skipgc is 't'); ?count turns it back on. For our own devices and the AI reviewers.
    tag = ('<script>window.goatcounter = {path: function () { return location.pathname; }};\n'
           'try { var gq = new URLSearchParams(location.search); if (gq.has("nocount")) localStorage.setItem("skipgc", "t"); '
           'else if (gq.has("count")) localStorage.removeItem("skipgc"); } catch (e) {}</script>\n'
           f'<script data-goatcounter="https://{GOATCOUNTER}.goatcounter.com/count" async src="//gc.zgo.at/count.js"></script>')
    return text.replace("</head>", tag + "\n</head>", 1).replace("</body>", COUNTER_EVENTS + "\n</body>", 1)


def accent_names(text):
    for plain, accented in ACCENTS.items():                  # names come from the stats unaccented, in notes too
        text = text.replace(plain, accented).replace(last_name(plain), last_name(accented))
    return text


def _canonicals(rel):
    """Tell Google each page's one true address. GitHub Pages also serves /players for /players.html and
    /index.html for /, and without a canonical tag Google picks between them itself ("Duplicate without
    user-selected canonical" in Search Console). Pages that already name one (the redirect stubs) are left alone."""
    base = "https://nothingbutnumbers.net/"
    for r in rel:
        if not r.endswith(".html"):
            continue
        f = SITE / r
        text = f.read_text()
        if 'rel="canonical"' in text or "</head>" not in text:
            continue
        url = base if r == "index.html" else base + r
        f.write_text(text.replace("</head>", f'<link rel="canonical" href="{url}">\n</head>', 1))


def publish(out):
    """Commit the page alone and push it. Nothing else in the working tree is staged."""
    git = ["git", "-C", str(SITE)]
    rel = [str(f.resolve().relative_to(SITE)) for f in (out, out.with_name("method.html"), out.with_name("about.html"), out.with_name("standings.html"), out.with_name("teams.html"), out.with_name("ball-screens.html"), out.with_name("play-types.html"), out.with_name("shots.html"), out.with_name("latest-games.html"), out.with_name("last-night.html"), *sorted((out.parent / "games").glob("*.html")),
                                                       out.with_name("contracts.html"), out.with_name("trade.html"), out.with_name("og.png"),
                                                       out.with_name("players.html"), out.with_name("players-2yr.html"), out.with_name("players-3yr.html"), out.with_name("compare.html"), out.with_name("lineups.html"), out.with_name("search.json"), out.with_name("stats.html"), out.with_name("stats.json"),
                                                       out.with_name("sitemap.xml"), out.with_name("robots.txt"),
                                                       out.with_name("skills.html"), *sorted((out.parent / "skills").glob("*.html")),
                                                       *sorted((out.parent / "cards").glob("*")), *sorted((out.parent / "awards").glob("*.html")), *sorted((out.parent / "share").glob("*.html")),   # the award share links (race_share_pages)
                                                       *sorted((out.parent / "ask").rglob("*.json")), out.parent / "ask" / "answer.js",
                                                       out.with_name("site.css"), out.parent / "ask" / "widget.css", out.parent / "ask" / "widget.js",
                                                       *[out.parent / f.name for f in (ROOT / "site" / "icons").glob("*")],
                                                       *sorted((out.parent / "players").glob("*.html")),
                                                       *[out.with_name(team_file(t)) for t in _ALL_TEAMS])
           if f.exists()]
    _canonicals(rel)
    # player pages the build removed (a waived or retired player) go too; the list above only holds files that exist
    rel += subprocess.run(git + ["ls-files", "--deleted", "--", "players"], capture_output=True, text=True).stdout.split()
    if not subprocess.run(git + ["status", "--porcelain", "--"] + rel, capture_output=True, text=True).stdout.strip():
        print("page unchanged: nothing to publish")
        return
    stamp = pd.Timestamp.now(tz="America/Los_Angeles").strftime("%Y-%m-%d")
    subprocess.run(git + ["add", "--"] + rel, check=True)
    subprocess.run(git + ["commit", "-q", "-m", f"awards page: {stamp}", "--"] + rel, check=True)
    subprocess.run(git + ["-c", "credential.helper=", "-c", "credential.helper=!gh auth git-credential",
                          "push", "-q", "origin", "main"], check=True)
    print(f"🌐 pushed: {SITE_URL} (a minute or two to update)")


if __name__ == "__main__":
    main()
