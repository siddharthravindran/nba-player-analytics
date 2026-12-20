"""The data Ask reads: small static JSON files under the site's ask/ folder (docs/ask_design.md, section 2).

    import ask_data
    ask_data.build(d, master, SITE / "ask")      # from build_awards.main(), after gather()

Stats, one file per column, so a chart fetches only what it draws:
    ask/p/hist/_rows.json   2015-16 to last season: [season, playoffs (0/1), player, team] per row. Written once,
    ask/p/hist/<COL>.json   then only when the season rolls over (the folder is missing or names another season)
    ask/p/cur/_rows.json    this season, rewritten nightly
    ask/p/cur/<COL>.json
    Values keep 4 significant figures; a blank is null.

Facts, for answers that are a sentence rather than a chart ("jaden hardy salary", "who will win MVP", "how did Flagg
do last night"). The answer is filled in from these rows by code, so a number can't be made up:
    ask/f/players.json      the Players page's ranking: rank, rating, wins added (total and per 82), games, box line
    ask/f/contracts.json    every contract the Contracts page shows: salary now, through, worth and value
    ask/f/awards.json       today's chance in every award race, ranked, as on the award pages
    ask/f/standings.json    record, projected wins, 80% range, playoff and title chances
    ask/f/games.json        the latest night's games: final score and every player's line
    ask/f/deserving.json    each race's "deserves it" ranking (earned on the court), beside awards.json's voter odds
    ask/f/stories.json      the last month's game stories: favored, lowest point, swing, runs, leads, biggest plays, page
    ask/f/injuries.json     who's out and for how many more games, with the injury report's line and date
    ask/f/past_awards.json  past MVP, DPOY, Most Improved, Clutch and Coach of the Year results (top five a season)
    ask/manifest.json       what exists: columns per frame with label and lower-is-better, seasons, as-of date, floors
"""
import json
import math
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
IDENTITY = {"SEASON", "SEASON_TYPE", "PLAYER_NAME", "PLAYER_ID", "TEAM_ABBREVIATION", "TEAM_ID", "SEASON_ID",
            "PLAY_TYPE", "TYPE_GROUPING", "PLAYER_POSITION", "BBR_ID", "BBR_TEAM", "BBR_POS", "NICKNAME"}
# Synergy outcome splits: fans don't ask for them and they crowd the catalogue (design, section 2)
SKIP_SUFFIX = ("_FT_POSS_PCT", "_TOV_POSS_PCT", "_SF_POSS_PCT", "_PLUSONE_POSS_PCT", "_SCORE_POSS_PCT", "_FGMX")
SIG = 4


def fold(text):
    """Accent-folded, lower case: "Dončić" -> "doncic". The browser must fold the same way to match names."""
    return "".join(ch for ch in unicodedata.normalize("NFKD", str(text)) if not unicodedata.combining(ch)).lower()


def _num(x):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return None
    if isinstance(x, (np.integer, int)):
        return int(x)
    x = float(x)
    if x == 0:
        return 0
    v = float(f"{x:.{SIG}g}")
    return int(v) if v.is_integer() and abs(v) < 1e15 else v


def _dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, separators=(",", ":"), ensure_ascii=False))


def _master(master):
    """The master as Ask sees it: the notebook's profile and Basketball-Reference columns added (ask_plot.PlotAssistant)."""
    from ask_plot import PlotAssistant
    from ask_plot import _quiet
    return _quiet(lambda: PlotAssistant(master, verbose=False).master)


def stat_columns(m):
    num = m.select_dtypes(include="number").columns
    return [c for c in num if c not in IDENTITY and not c.endswith("_ID") and not c.endswith(SKIP_SUFFIX)]


def _write_frame(m, cols, folder):
    rows = [[s, int(t == "Playoffs"), n, tm] for s, t, n, tm in
            zip(m["SEASON"], m["SEASON_TYPE"], m["PLAYER_NAME"], m["TEAM_ABBREVIATION"].fillna(""))]
    _dump(folder / "_rows.json", rows)
    for c in cols:
        _dump(folder / f"{c}.json", [_num(v) for v in pd.to_numeric(m[c], errors="coerce").to_numpy()])
    return len(rows)


def _skills(d, B, raw):
    """Each skill's points added a game (the skills pages' VAL), as SKILL_<SLUG> columns for this season's rows."""
    import skills as SK
    out = {}
    for slug, t in SK.boards(d, B, raw).items():
        col = "SKILL_" + slug.upper().replace("-", "_")
        out[col] = dict(zip(t["Player"].map(fold), t["VAL"]))
    return out


def _contracts(d):
    c = d.get("contracts")
    if c is None:
        return []
    keep = [k for k in ("Player", "TEAM", "AGE", "SALARY_NOW_M", "THROUGH", "YEARS", "WORTH_NOW_M", "OWED_FULL_M",
                        "WORTH_FULL_M", "TRADE_VALUE_M") if k in c.columns]
    return [{k: (_num(v) if not isinstance(v, str) else v) for k, v in r.items()} for r in c[keep].to_dict("records")]


def _players(d):
    """The Players page's ranking (this season): rank, rating (offense/defense), wins added and per 82, games, box line."""
    p = d.get("players")
    if p is None:
        return []
    keep = [k for k in ("RANK", "Player", "TEAM", "GP", "MIN", "RATING", "O_RATING", "D_RATING", "WINS", "WINS_82", "WINS_RANK",
                        "PTS", "REB", "AST", "STL", "BLK", "TOV", "TS_PCT") if k in p.columns]
    return [{k: (_num(v) if not isinstance(v, str) else v) for k, v in r.items()} for r in p[keep].to_dict("records")]


def _awards(d):
    import awards as A
    h = d.get("hist")
    if h is None:
        h = pd.read_parquet(A.AWARD_HISTORY)
    day = h["DATE"].max()
    t = h[h["DATE"] == day].sort_values(["AWARD", "RANK"])
    out = {}
    for award, g in t.groupby("AWARD", sort=False):
        out[award] = [{"player": r.Player, "team": r.TEAM, "chance": _num(r.CHANCE), "rank": int(r.RANK)}
                      for r in g.itertuples() if r.CHANCE >= 0.001 or r.RANK <= 10]
    return f"{pd.Timestamp(day):%Y-%m-%d}", out


def _standings(d):
    st = d.get("standings")
    if st is None:
        return []
    cols = [k for k in ("TEAM", "CONF", "W", "L", "PROJ_W", "LOW_80", "HIGH_80", "PLAYOFFS", "TOP_6", "WIN_CONF", "TITLE")
            if k in st.columns]
    return [{k: (_num(v) if not isinstance(v, str) else v) for k, v in r.items()} for r in st[cols].to_dict("records")]


def _games():
    """The latest night in the per-game table: each game's score and every player's line."""
    f = ROOT / "data" / "player_games.parquet"
    if not f.exists():
        return None, []
    pg = pd.read_parquet(f)
    day = pg["DATE"].max()
    pg = pg[pg["DATE"] == day]
    box = ["PTS", "REB", "AST", "STL", "BLK", "TOV", "FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA"]
    games = []
    for gid, g in pg.groupby("GAME_ID"):
        pts = g.groupby("TEAM")["PTS"].sum()
        players = [{"name": r.NAME, "team": r.TEAM, **{k.lower(): _num(getattr(r, k)) for k in box}}
                   for r in g.sort_values("PTS", ascending=False).itertuples()]
        games.append({"game_id": str(gid), "score": {t: int(p) for t, p in pts.items()}, "players": players})
    return f"{pd.Timestamp(day):%Y-%m-%d}", games


# opponent columns: what a team allows, so lower is better, except what it forces (turnovers, fouls, its own blocks)
TEAM_OPP_GOOD = {"OPP_TOV", "OPP_TOV_PCT", "OPP_PF", "OPP_BLKA", "OPP_DREB"}


def _team_lower_better(c, rule):
    if c.startswith("OPP_"):
        return c not in TEAM_OPP_GOOD
    return c in ("E_DEF_RATING",) or bool(rule(c))


DESERVING = {"MVP": "mvp_des", "Defensive Player of the Year": "dpoy_des", "All-NBA": "nba_des", "All-Defensive": "def_des",
             "Rookie of the Year": "rook_des", "Most Improved": "mip_des", "Coach of the Year": "coy_des",
             "Clutch Player of the Year": "clutch_des", "All-Star": "star_des", "Sixth Man of the Year": "smoy_des"}


def _deserving(d):
    """Each race's "deserves it" ranking, as on the award pages: who has earned it on the court, not who voters will
    pick (the odds in awards.json). Top 15 (All-Star: top 15 per conference), with the page's own value column."""
    out = {}
    for award, key in DESERVING.items():
        t = d.get(key)
        if t is None or not len(t):
            continue
        name = "COACH" if "COACH" in t.columns else "Player"
        val = next((c for c in ("VALUE", "BENCH_VALUE", "UP_PER_POSS", "PTS_ADDED") if c in t.columns), None)
        groups = t.groupby("CONF") if "CONF" in t.columns else [(None, t)]
        rows = []
        for conf, g in groups:
            for r in g.sort_values("RANK").head(15).itertuples():
                row = {"rank": int(r.RANK), "name": getattr(r, name), "team": r.TEAM}
                if conf is not None:
                    row["conf"] = conf
                if "GP" in t.columns:
                    row["gp"] = _num(r.GP)
                if "DESERVES" in t.columns:
                    row["deserves"] = r.DESERVES
                if val:
                    row["value"] = _num(getattr(r, val))
                rows.append(row)
        out[award] = {"value": val, "rows": rows}
    return out


def _stories(B, days=30):
    """The last month's game stories, as on the game pages: final, who was favored, how low the winner fell, the swing,
    the three biggest runs, largest leads and lead changes, the five biggest plays, and the page to link."""
    import pickle
    f = ROOT / "data" / "wp_stories.pkl"
    if not f.exists():
        return []
    st = pickle.load(open(f, "rb")).get("stories", {})
    last = max((pd.Timestamp(v["date"]) for v in st.values() if v.get("date") is not None), default=None)
    out = []
    for gid, v in st.items():
        if v.get("date") is None or pd.Timestamp(v["date"]) < last - pd.Timedelta(days=days):
            continue
        r = lambda x: None if x is None else round(float(x), 3)
        out.append({
            "game_id": gid, "date": f"{pd.Timestamp(v['date']):%Y-%m-%d}", "home": v["home"], "away": v["away"],
            "home_pts": int(v["home_pts"]), "away_pts": int(v["away_pts"]), "ot": bool(v.get("ot")), "label": v.get("label"),
            "winner": v["winner"], "winner_chance_at_tip": r(v.get("pre_winner")), "winner_lowest_chance": r(v.get("low_winner")),
            "swing": {"team": v.get("team"), "run": f"{v.get('run_for')}-{v.get('run_against')}", "start": v.get("start"),
                      "end": v.get("end"), "before": r(v.get("before")), "after": r(v.get("after"))},
            "runs": [{**x, "before": r(x.get("before")), "after": r(x.get("after"))} for x in v.get("runs", [])],
            "shape": v.get("shape"),
            "plays": [{"desc": p["desc"], "clock": p["clock"], "team": p["team"], "before": r(p["before"]), "after": r(p["after"]),
                       "home": p["home"], "away": p["away"]} for p in v.get("plays", [])[:5]],
            "leaders": v.get("leaders"),
            "page": B.game_file(v),
        })
    return sorted(out, key=lambda x: (x["date"], x["game_id"]), reverse=True)


def _injuries():
    """Who the site has out, as on player pages and the standings: games still to miss (our count, from the injury
    report and the user's overrides) with the report's own line and date."""
    f = ROOT / "data" / "award_absences.parquet"
    if not f.exists():
        return None, []
    ab = pd.read_parquet(f)
    day = ab["DATE"].max()
    ab = ab[ab["DATE"] == day]
    rep = ROOT / "data" / "bbref_injuries.parquet"
    rep = pd.read_parquet(rep).drop_duplicates("Player", keep="last").set_index("Player") if rep.exists() else None
    try:
        from absence_overrides import INJURY
    except Exception:
        INJURY = {}
    out = []
    for r in ab.sort_values("GAMES", ascending=False).itertuples():
        row = {"player": r.Player, "games_out": _num(r.GAMES), "injury": INJURY.get(r.Player)}
        if rep is not None and r.Player in rep.index:
            row.update(team=rep.at[r.Player, "Team"], report=rep.at[r.Player, "Description"],
                       report_date=f"{pd.Timestamp(rep.at[r.Player, 'Update']):%Y-%m-%d}")
        out.append(row)
    return f"{pd.Timestamp(day):%Y-%m-%d}", out


def _past_awards():
    """Past results: each award's top five by vote share, by season (MVP, DPOY, MIP from 2015-16; Clutch from 2023-24;
    Coach of the Year). Winners of other awards aren't on disk yet."""
    out = {}
    for award, f in (("MVP", "mvp"), ("Defensive Player of the Year", "dpoy"), ("Most Improved", "mip")):
        v = pd.read_parquet(ROOT / "data" / f"{f}_voting.parquet")
        v["R"] = pd.to_numeric(v["Rank"].astype(str).str.rstrip("T"), errors="coerce")
        out[award] = {s: [{"player": r.Player, "team": r.Tm, "rank": int(r.R), "share": _num(pd.to_numeric(r.Share, errors="coerce"))}
                          for r in g.sort_values("R").head(5).itertuples()] for s, g in v.groupby("SEASON")}
    c = pd.read_parquet(ROOT / "data" / "clutch_voting.parquet")
    out["Clutch Player of the Year"] = {s: [{"player": r.key.title(), "rank": int(r.FINISH), "share": _num(r.SHARE)}
                                            for r in g.sort_values("FINISH").head(5).itertuples()] for s, g in c.groupby("SEASON")}
    k = pd.read_parquet(ROOT / "data" / "coy_voting.parquet")
    k = k[k["SEASON"] >= "2015-16"]
    out["Coach of the Year"] = {s: [{"coach": r.COACH, "team": r.TEAM, "rank": int(r.FINISH), "share": _num(r.SHARE)}
                                    for r in g.sort_values("FINISH").head(5).itertuples()] for s, g in k.groupby("SEASON")}
    return out


def build(d, master, out, B=None):
    """Write everything under `out` (the site's ask/ folder). Returns a short summary for the build log."""
    if B is None:
        import build_awards as B
    from nba_viz_utils import is_lower_better
    out = Path(out)
    raw = master.reset_index() if isinstance(master.index, pd.MultiIndex) else master
    m = _master(raw)
    cols = stat_columns(m)
    season = B.SEASON
    hist, cur = m[m["SEASON"] != season], m[m["SEASON"] == season].copy()

    # this season's skill columns, matched by folded name (the skills pages show the site's spelling)
    try:
        skills = _skills(d, B, raw)
    except Exception as ex:
        print(f"⚠️ Ask: skill columns left out ({type(ex).__name__}: {ex})")
        skills = {}
    key = cur["PLAYER_NAME"].map(fold)
    for col, vals in skills.items():
        cur[col] = np.where(cur["SEASON_TYPE"] == "Regular Season", key.map(vals), np.nan)

    hdir = out / "p" / "hist"
    stamp = hdir / "_season.json"
    if not stamp.exists() or json.loads(stamp.read_text()).get("before") != season:
        n_hist = _write_frame(hist, cols, hdir)
        _dump(stamp, {"before": season, "rows": n_hist})
    n_cur = _write_frame(cur, cols + list(skills), out / "p" / "cur")

    # team stats: only this season is on disk (team_stats.build_team_data), one row per team
    tf = ROOT / "data" / f"team_teams_{season.replace('-', '_')}_regular_season.parquet"
    team_cols = []
    if tf.exists():
        t = pd.read_parquet(tf)
        team_cols = [c for c in t.select_dtypes(include="number").columns if not c.endswith("_ID") and c not in ("GP_RANK",)]
        _dump(out / "t" / "cur" / "_rows.json", t["TEAM"].tolist() if "TEAM" in t.columns else t["TEAM_ABBREVIATION"].tolist())
        for c in team_cols:
            _dump(out / "t" / "cur" / f"{c}.json", [_num(v) for v in t[c].to_numpy()])

    ranking = _players(d)
    _dump(out / "f" / "players.json", ranking)
    contracts = _contracts(d)
    award_day, awards = _awards(d)
    standings = _standings(d)
    game_day, games = _games()
    _dump(out / "f" / "contracts.json", contracts)
    _dump(out / "f" / "awards.json", {"date": award_day, "races": awards})
    _dump(out / "f" / "standings.json", standings)
    _dump(out / "f" / "games.json", {"date": game_day, "games": games})
    deserving = _deserving(d)
    _dump(out / "f" / "deserving.json", deserving)
    stories = _stories(B)
    _dump(out / "f" / "stories.json", stories)
    inj_day, injuries = _injuries()
    _dump(out / "f" / "injuries.json", {"date": inj_day, "out": injuries})
    try:
        past = _past_awards()
    except Exception as ex:
        print(f"⚠️ Ask: past awards left out ({type(ex).__name__}: {ex})")
        past = {}
    _dump(out / "f" / "past_awards.json", past)

    active = cur[cur["SEASON_TYPE"] == "Regular Season"]
    max_gp = int(pd.to_numeric(active["GP"], errors="coerce").max()) if len(active) else 0
    manifest = {
        "season": season,
        "seasons": sorted(m["SEASON"].unique().tolist()),
        "through": f"{pd.Timestamp(d['today']):%Y-%m-%d}" if d.get("today") is not None else None,
        "max_gp": max_gp,
        "columns": {c: {"lower_better": bool(is_lower_better(c))} for c in cols},
        "team_columns": {c: {"lower_better": _team_lower_better(c, is_lower_better)} for c in team_cols},
        "skill_columns": {c: {"lower_better": False, "page": "skills/" + c[6:].lower().replace("_", "-") + ".html"}
                          for c in skills},
        "facts": {"contracts": len(contracts), "awards": sorted(awards), "standings": len(standings),
                  "games_date": game_day, "games": len(games),
                  "injuries": len(injuries), "players": len(ranking), "deserving": sorted(deserving), "stories": len(stories), "past_awards": {k: sorted(v) for k, v in past.items()}},
    }
    _dump(out / "manifest.json", manifest)
    size = sum(f.stat().st_size for f in out.rglob("*.json"))
    return (f"Ask data: {len(cols)} columns + {len(skills)} skills, {n_cur} rows this season; "
            f"{len(contracts)} contracts, {len(awards)} award races, {len(games)} games ({game_day}); {size / 1e6:.1f} MB")
