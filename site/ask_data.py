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
    ask/f/bio.json          every rostered player's age, height, weight, position, draft, college, country
    ask/f/contracts.json    every contract the Contracts page shows: salary now, through, worth and value
    ask/f/awards.json       today's chance in every award race, ranked, as on the award pages
    ask/f/team_paths.json   each team: what the simulated seasons where it finishes top 4, top 6, etc. look like
    ask/f/paths.json        MVP: what the simulated seasons each contender wins look like (awards/paths.py)
    ask/f/standings.json    record, projected wins, 80% range, playoff and title chances
    ask/f/recent.json       every finished game this season and each player's line in it, for "the last N games"
    ask/f/games.json        the latest night's games: final score and every player's line
    ask/f/deserving.json    each race's "deserves it" ranking (earned on the court), beside awards.json's voter odds
    ask/f/stories.json      the last month's game stories: favored, lowest point, swing, runs, leads, biggest plays, page
    ask/f/injuries.json     who's out and for how many more games, with the injury report's line and date
    ask/f/past_awards.json  past MVP, DPOY, Most Improved, Clutch and Coach of the Year results (top five a season)
    ask/manifest.json       what exists: columns per frame with label and lower-is-better, seasons, as-of date, floors
"""
import functools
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


ROWS_VERSION = 4          # bump when the row index changes shape, so the frozen history is rewritten


def positions(m):
    """Each row's position (PG SG SF PF C): Basketball-Reference's for that season, else the same player's from another
    season, else NBA.com's current one (G -> SG, F -> SF, C -> C, G-F -> SG, F-C -> PF), else blank."""
    pos = m["BBR_POS"].astype(str).str.split("-").str[0].where(m["BBR_POS"].notna(), None) if "BBR_POS" in m else pd.Series(None, index=m.index)
    pid = pd.to_numeric(m["PLAYER_ID"], errors="coerce")
    usual = pos.groupby(pid).agg(lambda x: x.dropna().mode().iloc[0] if x.notna().any() else None)
    pos = pos.fillna(pid.map(usual))
    try:
        from player_bio import load_bio
        nba = load_bio(refresh=False)["POSITION"].map({"G": "SG", "F": "SF", "C": "C", "G-F": "SG", "F-G": "SF", "F-C": "PF", "C-F": "C"})
        pos = pos.fillna(pid.map(nba))
    except Exception:
        pass
    return pos.where(pos.isin(["PG", "SG", "SF", "PF", "C"]), "")


def _team_now(names, teams):
    """Each player's team now: his stats team, or his new one from team_projection.KNOWN_MOVES."""
    try:
        from team_projection import KNOWN_MOVES
        moves = {fold(n): t for n, t in KNOWN_MOVES.items()}
    except Exception as ex:
        print(f"⚠️ Ask: trades not applied to teams ({type(ex).__name__}: {ex})")
        moves = {}
    return [moves.get(fold(n), t) if isinstance(n, str) else t for n, t in zip(names, teams)]


def _write_frame(m, cols, folder):
    """_rows: [season, playoffs (0/1), player, team, position] per row; then one file per column, aligned to it."""
    rows = [[s, int(t == "Playoffs"), n, tm, p] for s, t, n, tm, p in
            zip(m["SEASON"], m["SEASON_TYPE"], m["PLAYER_NAME"], m["TEAM_ABBREVIATION"].fillna(""), positions(m))]
    _dump(folder / "_rows.json", rows)
    for c in cols:
        _dump(folder / f"{c}.json", [_num(v) for v in pd.to_numeric(m[c], errors="coerce").to_numpy()])
    return len(rows)


OUR = {"OUR_RATING": "RATING", "OUR_O_RATING": "O_RATING", "OUR_D_RATING": "D_RATING"}


def _our_ratings(raw, seasons):
    """Our rating (points per 100 possessions over an average player, the Players page's model) for each past season's
    regular-season rotation players: {(season, player id): (rating, offense, defense)}. Dec 31, 2026 (user): past-season
    questions ranked by box plus-minus because our rating wasn't a column. ~25 s for 11 seasons, so it runs only when the
    frozen history is written. No requests."""
    import contextlib, io
    import player_ranking as P
    from nba_viz_utils import INDEX_COLS
    df = raw.set_index(INDEX_COLS).sort_index() if not isinstance(raw.index, pd.MultiIndex) else raw
    out = {}
    with contextlib.redirect_stdout(io.StringIO()):
        model = P.fit_rating_model(df)
        for se in seasons:
            try:
                r = P.rank_players(model, df, se)
            except Exception as ex:
                print(f"⚠️ Ask: our rating for {se} left out ({type(ex).__name__}: {ex})")
                continue
            for pid, a, o, dd in zip(r["PLAYER_ID"], r["RATING"], r["O_RATING"], r["D_RATING"]):
                out[(se, int(pid))] = (float(a), float(o), float(dd))
    return out


def _set_our(frame, vals):
    """Fill OUR_* on the regular-season rows from {(season, id): (rating, offense, defense)}; playoffs stay blank."""
    key = list(zip(frame["SEASON"], pd.to_numeric(frame["PLAYER_ID"], errors="coerce").fillna(-1).astype(int)))
    reg = (frame["SEASON_TYPE"] == "Regular Season").to_numpy()
    for i, c in enumerate(OUR):
        frame[c] = [vals.get(k, (np.nan,) * 3)[i] if ok else np.nan for k, ok in zip(key, reg)]


def _skills(d, B, raw):
    """Each skill's points added a game (the skills pages' VAL), as SKILL_<SLUG> columns for this season's rows."""
    import skills as SK
    out = {}
    for slug, t in SK.boards(d, B, raw).items():
        col = "SKILL_" + slug.upper().replace("-", "_")
        out[col] = dict(zip(t["Player"].map(fold), t["VAL"]))
    try:                       # rim points saved per 100 opponent shots (pipeline/rim_saved.py, Dec 29); left out if missing
        import rim_saved
        r = rim_saved.load()
        if r is not None and len(r):
            out[RIM_COL] = {fold(n): float(v) for n, v in r["saved"].items()}
    except Exception as ex:
        print(f"⚠️ Ask: rim points saved left out ({type(ex).__name__}: {ex})")
    try:                       # points saved switching onto the ball handler (the switching-bigs card, Jan 1, 2027)
        sw = _switch_saved()
        if sw:
            out[SWITCH_COL] = sw
    except Exception as ex:
        print(f"⚠️ Ask: switch points saved left out ({type(ex).__name__}: {ex})")
    try:                       # the non-center rim protectors card's stat (Jan 1, 2027)
        rp = _rim_prevented(raw)
        if rp:
            out[RIMPREV_COL] = rp
    except Exception as ex:
        print(f"⚠️ Ask: rim points prevented left out ({type(ex).__name__}: {ex})")
    try:                       # the point-of-attack defenders card's blend (Jan 1, 2027)
        pa = _poa_score(raw)
        if pa:
            out[POA_COL] = pa
    except Exception as ex:
        print(f"⚠️ Ask: point-of-attack score left out ({type(ex).__name__}: {ex})")
    return out


RIM_COL = "SKILL_RIM_POINTS_SAVED"
SWITCH_COL, SWITCH_MIN = "SKILL_SWITCH_POINTS_SAVED", 50
POA_COL, POA_MIN, POA_K = "SKILL_POINT_OF_ATTACK", 150, 150
RIMPREV_COL = "SKILL_RIM_POINTS_PREVENTED"


def _rim_prevented(raw, season=None):
    """Rim points prevented a game, as on the non-center rim protectors card: rim shots he contests a game x (league
    opponents' FG% at the rim - his) x 2. League = every player with 15+ games and 20+ minutes, weighted by contests.
    Ranked: 15+ games, 20+ minutes and 2+ rim contests a game; others blank. NBA.com shot tracking (the master)."""
    import build_awards as B
    season = season or B.SEASON
    need = ["DEF_RIM_FGA", "DEF_RIM_FG_PCT", "DEF_RIM_FGM", "GP", "MIN", "PLAYER_NAME"]
    m = raw[(raw["SEASON"] == season) & (raw["SEASON_TYPE"] == "Regular Season")]
    if not set(need) <= set(m.columns):
        return {}
    q = m[(m["GP"] >= 15) & (m["MIN"] >= 20) & (m["DEF_RIM_FGA"] > 0)].dropna(subset=need[:3])
    if len(q) < 20:
        return {}
    lg = (q["DEF_RIM_FGM"] * q["GP"]).sum() / (q["DEF_RIM_FGA"] * q["GP"]).sum()
    r = q[q["DEF_RIM_FGA"] >= 2.0]
    from player_bio import load_bio                    # the card ranks non-centers 6-9 and under (NBA.com's listed position
    bio = load_bio(refresh=False)                      # calls Giannis, Davis and Markkanen forwards)
    pos = r["BBR_POS"].astype(str).str.split("-").str[0] if "BBR_POS" in r else pd.Series("", index=r.index)   # Ask's own position
    def small(pid, p):
        try:
            f, i = str(bio.loc[int(pid)]["HEIGHT"]).split("-")
            return int(f) * 12 + int(i) <= 81 and p != "C"
        except Exception:
            return False
    r = r[[small(a, b) for a, b in zip(r["PLAYER_ID"], pos)]]
    return {fold(n): round(float(a * (lg - p) * 2), 2) for n, a, p in zip(r["PLAYER_NAME"], r["DEF_RIM_FGA"], r["DEF_RIM_FG_PCT"])}


def _poa_score(raw, season=None):
    """The point-of-attack card's ranking score: among players with 150+ pick-and-rolls guarding the ball handler, a
    blend of z-scores: points allowed per play there, steadied toward the league by 150 plays (35%, lower is better),
    points his matchups score vs their normal per 100 (35%, lower is better), assignment difficulty (15%) and
    deflections a game (15%). 0 = the average qualified player. Ball screens from disk; the rest from the master."""
    import build_awards as B
    season = season or B.SEASON
    f = ROOT / "data" / f"ball_screens_def_{season}.parquet"
    if not f.exists():
        return {}
    b = pd.read_parquet(f)
    a = b[b["COVERAGE"] == "All"].groupby("BALL_HANDLER_DEFENDER_PLAYER_ID")[["POSS", "PTS"]].sum()
    lg = a["PTS"].sum() / a["POSS"].sum()
    a = a[a["POSS"] >= POA_MIN]
    a["PPP_S"] = (a["PTS"] + POA_K * lg) / (a["POSS"] + POA_K)
    m = raw[(raw["SEASON"] == season) & (raw["SEASON_TYPE"] == "Regular Season")]
    m = m.assign(PID=pd.to_numeric(m["PLAYER_ID"], errors="coerce")).dropna(subset=["PID"]).drop_duplicates("PID").set_index("PID")
    need = ["PLAYER_NAME", "MU_PTS_VS_EXP_PER_100", "MU_DIFFICULTY_PER_100", "DEFLECTIONS"]
    x = a.join(m[need], how="inner").dropna(subset=need[1:])
    if len(x) < 10:
        return {}
    z = lambda v: (v - v.mean()) / v.std()
    sc = 0.35 * z(-x["PPP_S"]) + 0.35 * z(-x["MU_PTS_VS_EXP_PER_100"]) + 0.15 * z(x["MU_DIFFICULTY_PER_100"]) + 0.15 * z(x["DEFLECTIONS"])
    return {fold(n): round(float(v), 2) for n, v in zip(x["PLAYER_NAME"], sc)}


def _switch_saved(season=None):
    """Points a screener's defender saved on the pick-and-rolls where he switched onto the ball handler, vs the league's
    points per switch: (league - his) x his switches, season total. 50+ switches (the card's minimum); others blank.
    From data/ball_screens_def_<season>.parquet (NBA.com ball-screen tracking, read from disk)."""
    import build_awards as B
    f = ROOT / "data" / f"ball_screens_def_{season or B.SEASON}.parquet"
    if not f.exists():
        return {}
    b = pd.read_parquet(f)
    s = b[b["COVERAGE"] == "Switch"].groupby("SCREENER_DEFENDER_PLAYER_NAME")[["POSS", "PTS"]].sum()
    if not len(s) or s["POSS"].sum() == 0:
        return {}
    lg = s["PTS"].sum() / s["POSS"].sum()
    q = s[s["POSS"] >= SWITCH_MIN]
    return {fold(n): round(float((lg - r.PTS / r.POSS) * r.POSS), 1) for n, r in q.iterrows()}


def cap_table(B):
    """The Contracts page's "Teams vs the cap" rows (build_awards.team_cap_rows) for Ask's cap answers, with next season's
    money already committed (salary by year, waived players' money included, traded players on their new team): all of
    it, and the part not tied to a player or team option or a non-guaranteed deal. Dec 29 (Muse): "worst cap situation"
    was answered with contract value."""
    r, cba = B.team_cap_rows()
    from bbref_stats import fetch_contract_years, name_key
    import team_projection as TP
    import trade_value as T
    y = fetch_contract_years()
    seasons = sorted(y["SEASON"].unique())
    nxt = seasons[1] if len(seasons) > 1 else None
    out = {"season": B.SEASON, "next": nxt, "cap": cba["cap"], "tax": cba["tax"], "apron1": cba["apron1"], "apron2": cba["apron2"],
           "levels": [x[0] for x in B.CAP_LEVELS], "rows": []}
    nx = y[y["SEASON"] == nxt].assign(TEAM=lambda x: x["Tm"].replace(T.BBR_TEAM)) if nxt else None
    if nx is not None:
        moved = {name_key(n): t for n, t in TP.KNOWN_MOVES.items()}
        nx["TEAM"] = nx["Player"].map(name_key).map(moved).fillna(nx["TEAM"])
        firm = nx["OPTION"].fillna("") == ""
        all_m, firm_m = nx.groupby("TEAM")["Salary"].sum() / 1e6, nx[firm].groupby("TEAM")["Salary"].sum() / 1e6
    for x in r.itertuples():
        out["rows"].append({"TEAM": x.TEAM, "ROSTER": int(x.ROSTER), "PAY": round(float(x.PAY), 2), "APRON": round(float(x.APRON), 2),
                            "LEVEL": int(x.LEVEL), "TAX_BILL": round(float(x.TAX_BILL), 1), "REPEATER": bool(x.REPEATER),
                            "HARD": x.HARD or None, "HARD_LEFT": None if x.HARD_LEFT is None or pd.isna(x.HARD_LEFT) else round(float(x.HARD_LEFT), 2),
                            "NEXT_M": round(float(all_m.get(x.TEAM, 0.0)), 1) if nx is not None else None,
                            "NEXT_FIRM_M": round(float(firm_m.get(x.TEAM, 0.0)), 1) if nx is not None else None})
    return out


def _skill_info(col):
    """A skill column's label (the Skills page's title and ranking unit) and its one-line meaning, from skills.SKILLS, so
    Ask describes it the way the page does."""
    if col == RIMPREV_COL:
        return {"label": "Rim points prevented, non-centers (per game)", "dec": 2,
                "means": "Rim shots he contests a game x (league opponents' FG% at the rim minus opponents' FG% against him) x 2: "
                         "points he keeps off the board at the rim each game, so volume counts. NBA.com shot tracking (closest "
                         "defender). Ranks non-centers 6-9 and under with 15+ games, 20+ minutes and 2+ rim contests a game; for bigs "
                         "use rim protection.",
                "needs": "a non-center 6-9 or under, with 15+ games, 20+ minutes and 2+ rim contests a game"}
    if col == POA_COL:
        return {"label": "Point-of-attack defense (score)", "dec": 2,
                "means": "Guarding the ball handler: a blend of points allowed per pick-and-roll guarding the ball (35%), points his "
                         "matchups score vs their normal (35%), how tough his assignments are (15%) and deflections (15%). 0 = average "
                         "of the 150+ pick-and-roll defenders ranked; higher is better. NBA.com tracking.",
                "needs": "150+ pick-and-rolls guarding the ball handler"}
    if col == SWITCH_COL:
        return {"label": "Switch points saved (season)", "dec": 1,
                "means": "Points he saved on pick-and-rolls where he switched onto the ball handler, compared with the league's "
                         "points per switch, times how often he switched (so volume counts). 50+ switches. NBA.com ball-screen tracking.",
                "needs": "50+ switches onto the ball handler"}
    if col == RIM_COL:
        return {"label": "Rim points saved (per 100 opponent shots)", "dec": 1,
                "means": "Points he saves per 100 opponent shots while he's on the floor, by keeping shots away from the rim and "
                         "making the ones taken there miss; adjusted for teammates and the offense, steadied by his last four seasons."}
    import skills as SK
    for row in SK.SKILLS:
        if "SKILL_" + row[0].upper().replace("-", "_") == col:
            first = row[5].split(". ")[0].rstrip(".") + "."
            return {"label": f"{row[1]} ({row[7][0]})", "means": first}
    return {"label": col[6:].replace("_", " ").capitalize() + " (skill)"}


def _contracts(d):
    c = d.get("contracts")
    if c is None:
        return []
    c = c.copy()
    # Worth and Value exactly as the Contracts page shows them: Worth includes the edge of holding his rights when
    # the deal ends, and Value is computed from the rounded Worth and Owed, so Ask and the page never disagree
    rnd = lambda v: round(v) if abs(v) >= 9.95 else round(v, 1)
    if {"WORTH_FULL_M", "OWED_FULL_M"} <= set(c.columns):
        res = c["RESIGN_M"] if "RESIGN_M" in c.columns else 0
        c["WORTH_M"] = (c["WORTH_FULL_M"] + res).map(rnd)
        c["OWED_M"] = c["OWED_FULL_M"].map(rnd)
        c["VALUE_M"] = c["WORTH_M"] - c["OWED_M"]
    keep = [k for k in ("Player", "TEAM", "AGE", "SALARY_NOW_M", "THROUGH", "YEARS", "WORTH_M", "OWED_M", "VALUE_M",
                        "TRADE_VALUE_M", "CORE_WINS_3", "RATING_IN_3", "AVAILABILITY", "MPG") if k in c.columns]
    rows = [{k: (_num(v) if not isinstance(v, str) else v) for k, v in r.items()} for r in c[keep].to_dict("records")]
    # rookie deals, by the Contracts page's "Hide rookie deals" rule (build_awards, Dec 24): first-round picks of the last
    # four drafts, plus second-rounders still on a cheap first deal (under $5M). Dec 26: two visitors asked Ask about rookie deals
    try:
        from nba_viz_utils import norm_name
        dh = pd.read_parquet(Path(__file__).resolve().parents[1] / "cache" / "draft_history.parquet")
        import build_awards as B
        first = int(B.SEASON[:4]) - 3
        recent = dh[dh["SEASON"].astype(int) >= first]
        r1 = set(recent[recent["ROUND_NUMBER"] == 1]["PLAYER_NAME"].map(norm_name))
        r2 = set(recent[recent["ROUND_NUMBER"] == 2]["PLAYER_NAME"].map(norm_name))
        for r in rows:
            n = norm_name(r["Player"])
            r["ROOKIE"] = int(n in r1 or (n in r2 and (r.get("SALARY_NOW_M") or 99) < 5))
    except Exception as ex:
        print(f"⚠️ Ask: rookie deals not marked ({type(ex).__name__}: {ex})")
    try:                       # the Contracts page's own note (a league penalty, a voided year), word for word
        from cap_fixes import CONTRACT_NOTES
        for r in rows:
            if r["Player"] in CONTRACT_NOTES:
                r["NOTE"] = CONTRACT_NOTES[r["Player"]]
    except Exception:
        pass
    # contracts too new to value (the Contracts page's "Not valued yet" list): salary and length only
    cy = d.get("contract_years")
    if cy is not None and len(cy):
        have = {fold(r["Player"]) for r in rows}
        fix = {"CHO": "CHA", "BRK": "BKN", "PHO": "PHX"}
        live = cy[cy["SEASON"] >= cy["SEASON"].min()]
        if "DEAD" in live:
            live = live[~live["DEAD"].fillna(False).astype(bool)]
        for name, g in live.sort_values("SEASON").groupby("Player"):
            if fold(name) in have or "(waived)" in name:
                continue
            g0 = g.iloc[0]
            rows.append({"Player": name, "TEAM": fix.get(g0["Tm"], g0["Tm"]), "SALARY_NOW_M": _num(g0["Salary"] / 1e6),
                         "THROUGH": g["SEASON"].iloc[-1], "YEARS": len(g), "NOT_VALUED": True})
    return rows


def _starts(p):
    """Adds G_S (games he played for his current team, B-Ref) and GS (starts there) to the ranking rows, in place, so Ask
    can split a team into starters and bench (Dec 27). B-Ref's file is refreshed by the nightly (awards.py)."""
    try:
        s = pd.read_parquet(ROOT / "cache" / "bbref_starts_current.parquet")
    except Exception as ex:
        print(f"⚠️ Ask: starts left out ({type(ex).__name__})")
        return
    bb = {"CHO": "CHA", "BRK": "BKN", "PHO": "PHX"}
    key = lambda n: "".join(c for c in unicodedata.normalize("NFKD", str(n)) if c.isalnum()).lower().removesuffix("jr").removesuffix("iii").removesuffix("ii")
    s = s.assign(KEY=s["Player"].map(key), TM=s["Team"].map(lambda t: bb.get(t, t)))
    by = {}
    for r in s.itertuples():
        by.setdefault(r.KEY, []).append(r)
    g, gs = [], []
    for name, team in zip(p["Player"], p["TEAM"]):
        rows = by.get(key(name), [])
        row = next((r for r in rows if r.TM == team), None) or (max(rows, key=lambda r: r.G) if rows else None)
        g.append(int(row.G) if row is not None and pd.notna(row.G) else None)
        gs.append(int(row.GS) if row is not None and pd.notna(row.GS) else None)
    p["G_S"], p["GS"] = g, gs


def _starting_fives(season="2026-27", last_n=10):
    """Each team's starting five, from the play-by-play (Dec 27, the user: "go off the 5-10 most recent starting lineups,
    so we know both the current starting lineup and the one from the start of the year"): opening night, the five who
    started most of the last N games, and each player's starts in those N. Local files only, no NBA.com calls."""
    import sys
    sys.path.insert(0, str(ROOT / "pipeline"))
    from starting_fives import game_fives
    names_ix = pd.read_parquet(ROOT / "data" / f"player_index_{season}.parquet")
    full = {int(i): f"{a} {b}".strip() for i, a, b in zip(names_ix["PERSON_ID"], names_ix["PLAYER_FIRST_NAME"], names_ix["PLAYER_LAST_NAME"])}
    games = {}
    for r in game_fives(season).itertuples(index=False):
        games.setdefault(r.team, []).append((r.game, [full.get(int(x)) for x in r.five if int(x) in full]))
    out = {}
    for t, gl in games.items():
        gl.sort()
        last = gl[-last_n:]
        cnt = {}
        for i, (_, five) in enumerate(last):
            for n in five:
                c = cnt.setdefault(n, [0, -1]); c[0] += 1; c[1] = i
        recent = sorted(cnt, key=lambda n: (-cnt[n][0], -cnt[n][1]))[:5]
        out[t] = {"games": len(gl), "last_n": len(last), "opening": gl[0][1], "latest": gl[-1][1], "recent": recent,
                  "recent_starts": {n: c[0] for n, c in cnt.items()}}
    return out


def _players(d):
    """The Players page's ranking (this season): rank, rating (offense/defense), wins added and per 82, games, box line."""
    p = d.get("players")
    if p is None:
        return []
    keep = [k for k in ("RANK", "Player", "TEAM", "GP", "MIN", "RATING", "O_RATING", "D_RATING", "WINS", "WINS_82", "WINS_RANK",
                        "PTS", "REB", "AST", "STL", "BLK", "TOV", "TS_PCT") if k in p.columns]
    p = p[keep].copy()
    _starts(p)
    # ranks come from the whole pool before low-games players are dropped, so renumber 1..N over the rows kept:
    # a bottom-of-list answer read 361, 359, 357... (Dec 27). Player pages count the same N ("126th of 329").
    for c in ("RANK", "WINS_RANK"):
        if c in p:
            p[c] = p[c].rank(method="first").astype(int)
    return [{k: (_num(v) if not isinstance(v, str) else v) for k, v in r.items()} for r in p.to_dict("records")]


def _bio(raw, season):
    """Every rostered player's height, weight, position, draft, college, country (NBA.com player index) and season age
    (Basketball-Reference's: his age on Feb 1 of the season, so it can run a year ahead of today)."""
    try:
        from player_bio import load_bio, POSITIONS, _path
        bio = load_bio(refresh=False)
        names = pd.read_parquet(_path(season))[["PERSON_ID", "PLAYER_FIRST_NAME", "PLAYER_LAST_NAME", "TEAM_ABBREVIATION"]]
    except Exception as ex:
        print(f"⚠️ Ask: bio left out ({type(ex).__name__}: {ex})")
        return []
    reg = raw[raw["SEASON_TYPE"] == "Regular Season"].assign(_PID=pd.to_numeric(raw["PLAYER_ID"], errors="coerce"))
    career = {pid: [[s, t] for s, t in zip(g["SEASON"], g["TEAM_ABBREVIATION"])]
              for pid, g in reg.sort_values("SEASON").groupby("_PID")}
    try:                                   # only players new to the league (or the file) are fetched
        from player_bio import birthdates
        bdays = birthdates()
    except Exception as ex:
        print(f"⚠️ Ask: birthdays not updated ({type(ex).__name__})")
        try:
            bdays = dict(zip(*[pd.read_parquet(ROOT / "data" / "player_birthdates.parquet")[c] for c in ("PLAYER_ID", "BIRTHDATE")]))
        except Exception:
            bdays = {}
    cur = raw[raw["SEASON"] == season]
    age = dict(zip(pd.to_numeric(cur["PLAYER_ID"], errors="coerce"), cur["BBR_AGE"])) if "BBR_AGE" in cur else {}
    out = []
    for r in names.itertuples():
        pid = int(r.PERSON_ID)
        if pid not in bio.index:
            continue
        b = bio.loc[pid]
        teams = [list(x) for x in career.get(pid, [])]
        if r.TEAM_ABBREVIATION and (not teams or teams[-1] != [season, r.TEAM_ABBREVIATION]):
            teams.append([season, r.TEAM_ABBREVIATION])           # traded this season: NBA.com's current team comes last
        bd = bdays.get(pid)
        age_now = None
        if bd:
            b0, t0 = pd.Timestamp(bd), pd.Timestamp.today()
            age_now = t0.year - b0.year - ((t0.month, t0.day) < (b0.month, b0.day))
        out.append({"player": f"{r.PLAYER_FIRST_NAME} {r.PLAYER_LAST_NAME}", "team": r.TEAM_ABBREVIATION or None, "age": age_now,
                    "season_age": _num(age.get(pid)), "height": b.HEIGHT, "weight": _num(b.WEIGHT),
                    "position": POSITIONS.get(b.POSITION, b.POSITION), "draft": b.DRAFT, "college": b.COLLEGE, "country": b.COUNTRY,
                    "birthdate": bd, "teams_since_2015_16": teams})
    return out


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


@functools.lru_cache(maxsize=1)
def _log():
    """Every player's official line in every standings game this season (NBA.com's game log, saved each build by
    awards._last_played), or None if it isn't there or is an old copy without the box score."""
    import awards as A
    from nba_viz_utils import CACHE_DIR
    import build_awards as B
    f = Path(CACHE_DIR) / f"player_games_{B.SEASON}_regular.parquet"
    log = pd.read_parquet(f) if f.exists() else pd.DataFrame()
    results = ROOT / "data" / "player_games.parquet"      # the play-by-play table knows the latest night
    newest = pd.read_parquet(results, columns=["DATE"])["DATE"].max() if results.exists() else None
    if not set(A.LOG_COLS) <= set(log.columns) or (newest is not None and pd.to_datetime(log["GAME_DATE"]).max() < newest):
        try:
            log = A.player_log(B.SEASON)
        except Exception as ex:
            print(f"⚠️ Ask: player game log not read ({type(ex).__name__}: {ex})")
    if not set(A.LOG_COLS) <= set(log.columns):
        return None
    log = log[log["MIN"] > 0].copy()
    log["GAME_ID"], log["DATE"] = log["GAME_ID"].astype(str), pd.to_datetime(log["GAME_DATE"]).dt.normalize()
    return log.sort_values(["DATE", "GAME_ID"])


# Ask's "last N games": the stats it can average over a stretch, and how each is read
RECENT_BOX = ["MIN", "PTS", "REB", "AST", "STL", "BLK", "TOV", "FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA"]


def _recent(cur, pages):
    """Every finished standings game and each player's line in it, so Ask can add up any stretch of games in the browser.

    games: [date, home, away, home points, away points, 1 if it has a page here] in date order; players: {name: {pos, g: [[index into games,
    team, *RECENT_BOX], ...]}} in date order. Only games in both the standings' results and the player log."""
    from team_projection import load_games
    import build_awards as B
    log = _log()
    if log is None:
        return None
    g = load_games(B.SEASON).sort_values(["DATE", "GAME_ID"])
    g["GAME_ID"] = g["GAME_ID"].astype(str)
    logged = set(log["GAME_ID"])
    g = g[g["GAME_ID"].isin(logged)].reset_index(drop=True)
    at = dict(zip(g["GAME_ID"], g.index))
    games = [[f"{r.DATE:%Y-%m-%d}", r.HOME, r.AWAY, int(r.HOME_PTS), int(r.AWAY_PTS),
              int((pages / f"{r.DATE:%Y-%m-%d}-{r.AWAY.lower()}-{r.HOME.lower()}.html").exists())] for r in g.itertuples()]
    who = cur[cur["SEASON_TYPE"] == "Regular Season"].assign(PID=lambda x: x["PLAYER_ID"].astype(str)).drop_duplicates("PID").set_index("PID")
    pos = positions(who.reset_index())
    pos = dict(zip(who.index, pos))
    names = who["PLAYER_NAME"].to_dict()
    players = {}
    for pid, p in log[log["GAME_ID"].isin(at)].groupby(log["PLAYER_ID"].astype(str)):
        rows = [[at[r.GAME_ID], r.TEAM_ABBREVIATION] + [int(round(getattr(r, c))) for c in RECENT_BOX] for r in p.itertuples()]
        players[names.get(pid, p["PLAYER_NAME"].iloc[-1])] = {"pos": pos.get(pid), "g": rows}
    return {"box": RECENT_BOX, "games": games, "players": players}


def _games():
    """The latest night in the per-game table: each game's score and every player's line."""
    f = ROOT / "data" / "player_games.parquet"
    if not f.exists():
        return None, []
    pg = pd.read_parquet(f)
    log = _log()                                     # the official lines: play-by-play text loses some assists ("Jokic" for Jokić)
    if log is not None:
        pg = pg[~pg["GAME_ID"].astype(str).isin(set(log["GAME_ID"]))]
        pg = pd.concat([pg, log.rename(columns={"TEAM_ABBREVIATION": "TEAM", "PLAYER_NAME": "NAME"})], ignore_index=True)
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
            # deeper for the defensive races, so "best defensive bigs" still has a full list after the position filter
            for r in g.sort_values("RANK").head(60 if award == "Defensive Player of the Year" else 15).itertuples():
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
    games = dict(zip(ab["Player"], ab["GAMES"]))
    newest = pd.Timestamp(day)
    try:                       # news since that run wins, the same rule the pages use (build_awards: overrides dated on
        import awards as A     # or after the last nightly run), so Ask's injury list matches the player pages
        for n, v in A.load_overrides().items():
            if pd.Timestamp(v[1]) >= pd.Timestamp(day):
                games[n] = int(v[0])
                newest = max(newest, pd.Timestamp(v[1]))
    except Exception as e:
        print(f"Ask: overrides not read ({type(e).__name__}: {e})")
    out = []
    for name, g in sorted(games.items(), key=lambda kv: -kv[1]):
        if not g:
            continue
        r = type("R", (), {"Player": name, "GAMES": g})
        row = {"player": r.Player, "games_out": _num(r.GAMES), "injury": INJURY.get(r.Player)}
        if rep is not None and r.Player in rep.index:
            row.update(team=rep.at[r.Player, "Team"], report=rep.at[r.Player, "Description"],
                       report_date=f"{pd.Timestamp(rep.at[r.Player, 'Update']):%Y-%m-%d}")
        out.append(row)
    return f"{newest:%Y-%m-%d}", out


def _next_games(day, n=90):
    """Each team's remaining game dates after day (Eastern dates), from the saved schedule: read directly, since
    team_projection._schedule fetches when its copy is old."""
    s = pd.read_parquet(ROOT / "cache" / "schedule_2026-27.parquet")
    s = s[s["gameId"].astype(str).str[:3].isin(["002", "006"])]        # regular season and NBA Cup games
    s = s.assign(D=pd.to_datetime(s["gameDateEst"]).dt.strftime("%Y-%m-%d"))
    s = s[s["D"] > str(day)].sort_values("D")
    out = {}
    for side in ("homeTeam", "awayTeam"):
        for t, g in s.groupby(f"{side}_teamTricode"):
            out.setdefault(t, []).extend(g["D"].tolist())
    return {t: sorted(v)[:n] for t, v in out.items() if t}


def _day_to_day(out, day):
    """Day-to-day players on the injury report (Basketball-Reference's copy), not already counted as out: Muse Rockets,
    Dec 29 ("who's hurt or missing games rn" said none, with day-to-day left out). Updated in the last week only."""
    f = ROOT / "data" / "bbref_injuries.parquet"
    if not f.exists() or not day:
        return []
    rep = pd.read_parquet(f).drop_duplicates("Player", keep="last")
    have = {r["player"] for r in out}
    rep = rep[rep["Description"].astype(str).str.startswith("Day To Day") & ~rep["Player"].isin(have)]
    rep = rep[pd.to_datetime(rep["Update"]) >= pd.Timestamp(day) - pd.Timedelta(days=7)]
    return [{"player": r.Player, "team": r.Team, "report": str(r.Description), "report_date": f"{pd.Timestamp(r.Update):%Y-%m-%d}"}
            for r in rep.itertuples()]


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


WORDS = {"PTS": "points", "REB": "rebounds", "OREB": "offensive rebounds", "DREB": "defensive rebounds", "AST": "assists",
         "STL": "steals", "BLK": "blocks", "TOV": "turnovers", "PF": "fouls", "PFD": "fouls drawn", "GP": "games", "GS": "starts",
         "MIN": "minutes", "W": "wins", "L": "losses", "FGM": "field goals made", "FGA": "field goal attempts", "FG": "field goal",
         "FG3M": "threes made", "FG3A": "three-point attempts", "FG3": "three-point", "FG2": "two-point", "FTM": "free throws made",
         "FTA": "free throw attempts", "FT": "free throw", "PCT": "%", "USG": "usage", "TS": "true shooting", "EFG": "effective FG",
         "ORB": "offensive rebound", "DRB": "defensive rebound", "TRB": "rebound", "BPM": "box plus-minus", "OBPM": "offensive box plus-minus",
         "DBPM": "defensive box plus-minus", "VORP": "VORP", "WS": "win shares", "WS48": "win shares per 48", "OWS": "offensive win shares",
         "DWS": "defensive win shares", "PER": "PER", "OFF": "offensive", "DEF": "defensive", "NET": "net", "RATING": "rating",
         "PACE": "pace", "PIE": "PIE", "DRIVES": "drives", "DRIVE": "drive", "CLUTCH": "clutch", "ADJ": "adjusted", "PER36": "per 36",
         "RIM": "rim", "E": "estimated", "PLUSMINUS": "plus-minus", "PLUS": "plus", "MINUS": "minus", "POSS": "possessions",
         "PTS_OFF": "points off", "TOUCH": "touch", "TOUCHES": "touches", "PAINT": "paint", "POST": "post", "ELBOW": "elbow",
         "PASSES": "passes", "PASS": "pass", "MADE": "made", "RECEIVED": "received", "CHANCE": "chance", "CONTESTED": "contested",
         "UNCONTESTED": "uncontested", "SCREEN": "screen", "ASSISTS": "assists", "DEFLECTIONS": "deflections", "CHARGES": "charges",
         "DRAWN": "drawn", "LOOSE": "loose", "BALLS": "balls", "RECOVERED": "recovered", "BOX": "box", "OUTS": "outs",
         "DIST": "distance", "SPEED": "speed", "AVG": "average", "TM": "team", "RATIO": "ratio", "TO": "turnover", "PCT_": "%",
         "SECOND": "second", "CHANCE_PTS": "second-chance points", "FB": "fast-break", "PTS_FB": "fast-break points",
         "OPP": "opponent", "AT": "at", "THE": "the", "CATCH": "catch", "SHOOT": "shoot", "PULL": "pull", "UP": "up",
         "ISO": "isolation", "PNR": "pick-and-roll", "TRANSITION": "transition", "CUT": "cut", "SPOTUP": "spot-up",
         "HANDOFF": "handoff", "PUTBACK": "putback", "MID": "mid-range", "CORNER": "corner", "ABOVE": "above", "BREAK": "break",
         "RA": "restricted area", "AREA": "area", "LONG": "long", "SHORT": "short", "PPP": "points per play", "FREQ": "frequency",
         "SALARY": "salary", "LT": "under", "GT": "over", "RM": "roll-man", "CLOSESTDEF": "closest defender", "DRIBB": "dribbles",
         "FREQUENCY": "share", "SC": "shot clock", "PERCENTILE": "percentile", "REBS": "rebounds", "PTS_PCT": "points %", "AGE": "age", "HEIGHT": "height", "WEIGHT": "weight", "RANK": "rank", "VALUE": "value", "WINS": "wins"}


# names that don't come out right word by word (Dec 21: "opponent points paint", "rebounds %")
PLAIN = {
    "OUR_RATING": "Our rating", "OUR_O_RATING": "Our offense rating", "OUR_D_RATING": "Our defense rating",
    "WINS_VS_POINTS": "Wins above what their point margin predicts",
    "REB_PCT": "Rebound %", "OREB_PCT": "Offensive rebound %", "DREB_PCT": "Defensive rebound %",
         "PTS_PAINT": "Points in the paint", "OPP_PTS_PAINT": "Opponent points in the paint",
         "PTS_2ND_CHANCE": "Second-chance points", "OPP_PTS_2ND_CHANCE": "Opponent second-chance points",
         "OPP_PTS_FB": "Opponent fast-break points", "PTS_OFF_TOV": "Points off turnovers", "OPP_PTS_OFF_TOV": "Opponent points off turnovers"}


# each team's play types, as play-types.html shows them (Dec 29: the page's Ask buttons answered with players)
PT_KEYS = {"Spot up": "SPOT_UP", "Transition": "TRANSITION", "P&R handler": "PNR_HANDLER", "Cut": "CUT", "Isolation": "ISOLATION",
           "P&R roll man": "PNR_ROLL_MAN", "Putback": "PUTBACK", "Handoff": "HANDOFF", "Off screen": "OFF_SCREEN", "Post up": "POST_UP"}
_PT_NAME = {"Spot up": "Spot-up", "Transition": "Transition", "P&R handler": "Pick-and-roll ball handler", "Cut": "Cut",
            "Isolation": "Isolation", "P&R roll man": "Pick-and-roll roll man", "Putback": "Putback", "Handoff": "Handoff",
            "Off screen": "Off-screen", "Post up": "Post-up"}
PT_LABEL = {}
for _k, _c in PT_KEYS.items():
    PT_LABEL[f"PT_{_c}_PPP"] = f"{_PT_NAME[_k]} points per play"
    PT_LABEL[f"OPP_PT_{_c}_PPP"] = f"{_PT_NAME[_k]} points per play allowed"
    PT_LABEL[f"PT_{_c}_POSS_PCT"] = f"{_PT_NAME[_k]} share of plays"
PLAIN.update(PT_LABEL)

# the Shots page (where shots come from, how open they are) and ball-screen coverage, per team (Dec 29: Ask couldn't see them)
ZONE_KEYS = {"Rim": "RIM", "Paint (non-rim)": "PAINT", "Mid-range": "MID_RANGE", "Corner 3": "CORNER3", "Above-break 3": "ABOVE_BREAK3"}
_ZONE_NAME = {"Rim": "rim", "Paint (non-rim)": "paint (not rim)", "Mid-range": "mid-range", "Corner 3": "corner three",
              "Above-break 3": "above-the-break three"}
CONTEST_KEYS = {"Very tight (0-2 ft)": "VERY_TIGHT", "Tight (2-4 ft)": "TIGHT", "Open (4-6 ft)": "OPEN", "Wide open (6+ ft)": "WIDE_OPEN"}
_CONTEST_NAME = {"Very tight (0-2 ft)": "very tight (defender 0-2 ft)", "Tight (2-4 ft)": "tight (2-4 ft)",
                 "Open (4-6 ft)": "open (4-6 ft)", "Wide open (6+ ft)": "wide-open (6+ ft)"}
BS_KEYS = {"Drop": "DROP", "Switch": "SWITCH", "Blitz": "BLITZ", "Level": "LEVEL"}
_BS_NAME = {"Drop": "drop", "Switch": "switch", "Blitz": "blitz", "Level": "up to touch, show or contain"}
TEAM_PAGE = {c: "play-types.html" for c in PT_LABEL}
for _k, _c in ZONE_KEYS.items():
    n = _ZONE_NAME[_k]
    for pre, who in (("SHOT_", ""), ("OPP_SHOT_", "Opponent ")):
        three = _c in ("CORNER3", "ABOVE_BREAK3")
        where = f"at the {n}" if _c in ("RIM", "PAINT") else f"on {n}s" if three else f"from {n}"
        PLAIN[f"{pre}{_c}_SHARE"] = (f"{who}{'s' if who else 'S'}hare of shots that are {n}s" if three
                                     else f"{who}{'s' if who else 'S'}hare of shots {where}")
        PLAIN[f"{pre}{_c}_FG_PCT"] = f"{who}FG% {where}"
        TEAM_PAGE[f"{pre}{_c}_SHARE"] = TEAM_PAGE[f"{pre}{_c}_FG_PCT"] = "shots.html"
for _k, _c in CONTEST_KEYS.items():
    n = _CONTEST_NAME[_k]
    for pre, who in (("SHOT_", ""), ("OPP_SHOT_", "Opponent ")):
        PLAIN[f"{pre}{_c}_SHARE"] = f"{who}{'s' if who else 'S'}hare of shots that are {n}"
        PLAIN[f"{pre}{_c}_EFG_PCT"] = f"{who}{'e' if who else 'E'}ffective FG% on {n} shots"
        TEAM_PAGE[f"{pre}{_c}_SHARE"] = TEAM_PAGE[f"{pre}{_c}_EFG_PCT"] = "shots.html"
for _k, _c in BS_KEYS.items():
    PLAIN[f"BS_{_c}_PCT"] = f"Share of ball screens defended with {_BS_NAME[_k]}"
    TEAM_PAGE[f"BS_{_c}_PCT"] = "ball-screens.html"
PLAIN["OPP_BS_PPP"] = "Points per play allowed on ball screens"
TEAM_PAGE["OPP_BS_PPP"] = "ball-screens.html"


def _team_lower(c, rule):
    """Shares (how often) have no better direction: ranked most first. The rest follow the team rule (OPP_ = lower is better)."""
    if c in TEAM_PAGE and (c.endswith("_SHARE") or c.startswith("BS_") or c.endswith("_POSS_PCT")):
        return False
    return _team_lower_better(c, rule)


def _with_shots_and_screens(t, season):
    """The team frame plus each team's shot zones and openness (team_zones / team_contest, both sides) and its ball-screen
    coverage (data/ball_screens_def_<season>.parquet, read from disk: Ask never fetches)."""
    key = "TEAM" if "TEAM" in t.columns else "TEAM_ABBREVIATION"
    t = t.copy()
    sfx = f"{season.replace('-', '_')}_regular_season.parquet"
    for name, col, keys, fields in (("zones", "ZONE", ZONE_KEYS, ("SHARE", "FG_PCT")), ("contest", "CONTEST", CONTEST_KEYS, ("SHARE", "EFG_PCT"))):
        f = ROOT / "data" / f"team_{name}_{sfx}"
        if not f.exists():
            continue
        x = pd.read_parquet(f)
        for (side, k), g in x[x[col].isin(keys)].groupby(["SIDE", col]):
            g = g.set_index("TEAM")
            pre = "SHOT_" if side == "offense" else "OPP_SHOT_"
            for fld in fields:
                t[f"{pre}{keys[k]}_{fld}"] = t[key].map(g[fld])
    f = ROOT / "data" / f"ball_screens_def_{season}.parquet"
    if f.exists():
        try:
            import ball_screens as BS
            tm = BS.team_coverage(pd.read_parquet(f))
            for k, c in BS_KEYS.items():
                t[f"BS_{c}_PCT"] = t[key].map(tm[k])
            t["OPP_BS_PPP"] = t[key].map(tm["PPP"])
        except Exception as ex:
            print(f"⚠️ Ask: ball-screen coverage left out ({type(ex).__name__}: {ex})")
    return t


def _with_play_types(t, season):
    """The team frame plus PT_<type>_PPP (offense), OPP_PT_<type>_PPP (defense, lower is better) and PT_<type>_POSS_PCT."""
    f = ROOT / "data" / f"team_play_types_{season.replace('-', '_')}_regular_season.parquet"
    key = "TEAM" if "TEAM" in t.columns else "TEAM_ABBREVIATION"
    if not f.exists():
        return t
    pt = pd.read_parquet(f)
    pt = pt[pt["PLAY_TYPE"].isin(PT_KEYS)]
    t = t.copy()
    for (side, k), g in pt.groupby(["SIDE", "PLAY_TYPE"]):
        g = g.set_index("TEAM")
        pre = "PT_" if side == "offense" else "OPP_PT_"
        t[f"{pre}{PT_KEYS[k]}_PPP"] = t[key].map(g["PPP"])
        if side == "offense":
            t[f"PT_{PT_KEYS[k]}_POSS_PCT"] = t[key].map(g["POSS_PCT"])
    return t


def _label(c):
    """A column's plain name: the site's own label where there is one, else built word by word ("BBR_USG_PCT" ->
    "Usage % (B-Ref)")."""
    if c in PLAIN:
        return PLAIN[c]
    try:
        import player_profiles
        lab = player_profiles.label(c)
        if lab != c.replace("_", " ").capitalize():
            return lab
    except Exception:
        pass
    bbr = c.startswith("BBR_")
    parts = (c[4:] if bbr else c).split("_")
    words = [WORDS.get(x, x.lower()) for x in parts]
    out = " ".join(words).replace(" %", " %").strip()
    out = out[:1].upper() + out[1:]
    return out + (" (B-Ref)" if bbr else "")


def _col_info(frame, c, lower):
    """How the answer display names and prints a column: its label, and whether it's a share (0-1 shown as a
    percent), a percent already on 0-100, or a plain number."""
    lab = _label(c)
    fmt = "num"
    if "PCT" in c or c.endswith("_RATE") or c.endswith("FREQUENCY") or "_SHARE" in c or c.startswith("SKILL_"):
        v = pd.to_numeric(frame[c], errors="coerce").dropna() if c in frame else pd.Series(dtype=float)
        if c.startswith("SKILL_"):
            fmt = "num"
        elif len(v) and v.abs().quantile(0.99) <= 1.5:
            fmt = "pct"
        elif "PCT" in c:
            fmt = "pct100"
    return {"lower_better": bool(lower), "label": lab, "fmt": fmt}


def _tab_info(info, c):
    """A stat on the All stats tab keeps the tab's name and direction, and is marked so an answer can link there."""
    import all_stats
    for _, _, stats in all_stats.GROUPS:
        for label, col, f, vol, _, low in stats:
            if col == c:
                info = {**info, "lower_better": low, "tab": label}
                if f in ("ppp", "n2"):
                    info["dec"] = 2
                if vol:
                    info["unit"] = all_stats.UNIT.get(vol) or ("plays" if vol.endswith("_POSS") else "free throws" if vol == "FTA" else "shots")
    return info


def _lineups(d, B):
    """Two- to five-man groups, as lineups.html lists them (lineups_page.table): every group with a third of its size's
    minutes floor or more; `ranked` is 1 at the full floor. Columns: size, team, players (best rated first), minutes,
    games, adjusted, net, offense, defense, expected."""
    x = d.get("lineups")
    if x is None or not len(x):
        return None
    show = lambda n: B.ACCENTS.get(B.show(n), B.show(n))
    rows = [[int(r.N), r.TEAM, [show(n) for n in r.PLAYERS], round(float(r.MIN), 1), int(r.GP), round(float(r.ADJ), 1),
             round(float(r.NET_RATING), 1), round(float(r.OFF_RATING), 1), round(float(r.DEF_RATING), 1), round(float(r.EXP), 1),
             int(r.MIN >= r.FLOOR)] for r in x.itertuples()]
    return {"through": f"{pd.Timestamp(x['THROUGH'].iloc[0]):%Y-%m-%d}",
            "floor": {int(n): int(f) for n, f in x.groupby("N")["FLOOR"].first().items()}, "rows": rows}



CAREER_COLS = ["GP", "MIN", "PTS", "REB", "AST", "STL", "BLK", "TOV", "FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA"]


def career_table(log=None, season="2026-27"):
    """Regular-season career totals for every player since 2003-04 (Ask's career answers, Dec 30): the saved season
    totals (cache/player_box_totals_<season>.parquet) for past seasons plus this season's box scores (the game log), so
    no requests. A player already in the league in 2003-04 has a partial career here (PARTIAL): his all-time rank comes
    from NBA.com's list (data/alltime_leaders.parquet, pipeline/alltime.py) instead."""
    from nba_viz_utils import CACHE_DIR
    first = int(season[:4])
    seasons = [f"{y}-{str(y + 1)[2:]}" for y in range(2003, first)]
    parts = []
    for s in seasons:
        f = Path(CACHE_DIR) / f"player_box_totals_{s}.parquet"
        if not f.exists():
            raise FileNotFoundError(f.name)
        b = pd.read_parquet(f, columns=["PLAYER_ID", "PLAYER_NAME"] + CAREER_COLS).assign(SEASON=s)
        parts.append(b)
    if log is None:
        log = _log()
    if log is not None and len(log):
        g = log.groupby("PLAYER_ID")
        cur = g[[c for c in CAREER_COLS if c not in ("GP",)]].sum().assign(GP=g.size(), PLAYER_NAME=g["PLAYER_NAME"].last()).reset_index()
        played = log[log["MIN"] > 0].groupby("PLAYER_ID").size()
        cur["GP"] = cur["PLAYER_ID"].map(played).fillna(0).astype(int)
        parts.append(cur[cur["GP"] > 0].assign(SEASON=season))
    a = pd.concat(parts, ignore_index=True)
    a["PLAYER_ID"] = a["PLAYER_ID"].astype(int)
    tot = a.groupby("PLAYER_ID")[CAREER_COLS].sum()
    info = a.sort_values("SEASON").groupby("PLAYER_ID").agg(NAME=("PLAYER_NAME", "last"), FIRST=("SEASON", "first"),
                                                            LAST=("SEASON", "last"), SEASONS=("SEASON", "nunique"))
    t = info.join(tot)
    t["PARTIAL"] = t["FIRST"].eq(seasons[0])                 # in the league in 2003-04: did he start before it?
    cap = Path(CACHE_DIR) / "common_all_players.parquet"     # NBA.com's player list (FROM_YEAR = first season's start year)
    if cap.exists():
        fy = pd.read_parquet(cap, columns=["PERSON_ID", "FROM_YEAR"]).assign(PERSON_ID=lambda x: x["PERSON_ID"].astype(int))
        fy = pd.to_numeric(fy.set_index("PERSON_ID")["FROM_YEAR"], errors="coerce")
        t["PARTIAL"] = t["PARTIAL"] & ~t.index.map(fy).fillna(0).astype(int).isin([2003])
    t["ACTIVE"] = t["LAST"].eq(season)
    rows = [[int(i), r.NAME, r.FIRST, r.LAST, int(r.SEASONS), int(r.PARTIAL), int(r.ACTIVE)] + [round(float(r[c]), 1) if c == "MIN" else int(r[c]) for c in CAREER_COLS]
            for i, r in t.iterrows()]
    out = {"since": seasons[0], "season": season, "through": f"{pd.to_datetime(log['GAME_DATE']).max():%Y-%m-%d}" if log is not None and len(log) else None,
           "cols": ["id", "name", "first", "last", "seasons", "partial", "active"] + CAREER_COLS, "players": rows}
    lead = ROOT / "data" / "alltime_leaders.parquet"
    if lead.exists():
        L = pd.read_parquet(lead)
        out["alltime_date"] = f"{L['FETCHED'].max():%Y-%m-%d}"
        out["alltime_source"] = str(L["SOURCE"].iloc[0]) if "SOURCE" in L else "NBA.com"     # alltime_bbref.py since Dec 31
        out["alltime"] = {m: {s: [[int(r.PLAYER_ID), r.PLAYER_NAME, float(r.VALUE), int(bool(r.ACTIVE))] for r in g.sort_values("VALUE", ascending=False).itertuples()]
                              for s, g in gm.groupby("STAT")} for m, gm in L.groupby("MODE")}
    return out

def build(d, master, out, B=None):
    """Write everything under `out` (the site's ask/ folder). Returns a short summary for the build log."""
    if B is None:
        import build_awards as B
    from nba_viz_utils import is_lower_better
    out = Path(out)
    raw = master.reset_index() if isinstance(master.index, pd.MultiIndex) else master
    m = _master(raw)
    import all_stats                       # the stats tab's open/contested threes and its rule for who can be ranked
    m = all_stats._derived(m)
    m["ROTATION"], m["FLOOR"] = all_stats.rotation(m).astype(int), all_stats.floor(m).astype(int)
    for c in OUR:
        m[c] = np.nan
    cols = stat_columns(m)
    season = B.SEASON
    hist, cur = m[m["SEASON"] != season].copy(), m[m["SEASON"] == season].copy()
    # this season's rating: the Players page's own numbers, so Ask and the page never disagree
    ranking = _players(d)
    try:
        ids = dict(zip(d["players"]["Player"], d["players"]["PLAYER_ID"])) if "PLAYER_ID" in d["players"] else {}
        _set_our(cur, {(season, int(ids[r["Player"]])): (r["RATING"], r.get("O_RATING"), r.get("D_RATING"))
                       for r in ranking if r["Player"] in ids and r.get("RATING") is not None})
    except Exception as ex:
        print(f"⚠️ Ask: this season's rating column left out ({type(ex).__name__}: {ex})")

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
    old = json.loads(stamp.read_text()) if stamp.exists() else {}
    if old.get("before") != season or old.get("v") != ROWS_VERSION:
        _set_our(hist, _our_ratings(raw, sorted(hist["SEASON"].unique())))
        n_hist = _write_frame(hist, cols, hdir)
        _dump(stamp, {"before": season, "rows": n_hist, "v": ROWS_VERSION})
    elif not (hdir / "OUR_RATING.json").exists():        # added Dec 31, 2026: write just these columns, aligned to the frozen rows
        _set_our(hist, _our_ratings(raw, sorted(hist["SEASON"].unique())))
        rows = json.loads((hdir / "_rows.json").read_text())
        if len(rows) == len(hist) and all(r[0] == s_ and r[2] == n for r, s_, n in zip(rows, hist["SEASON"], hist["PLAYER_NAME"])):
            for c in OUR:
                _dump(hdir / f"{c}.json", [_num(v) for v in pd.to_numeric(hist[c], errors="coerce").to_numpy()])
        else:
            print("⚠️ Ask: history rows don't line up; our rating for past seasons left out (bump ROWS_VERSION to rewrite)")
    # a traded player counts for his new team (team_projection.KNOWN_MOVES) before he's played for it (Dec 29: "Warriors
    # rim protection" listed Draymond Green, traded to Washington, and left out Anthony Davis)
    cur["TEAM_ABBREVIATION"] = _team_now(cur["PLAYER_NAME"], cur["TEAM_ABBREVIATION"])
    n_cur = _write_frame(cur, cols + list(skills), out / "p" / "cur")

    # team stats: only this season is on disk (team_stats.build_team_data), one row per team
    tf = ROOT / "data" / f"team_teams_{season.replace('-', '_')}_regular_season.parquet"
    team_cols, t = [], pd.DataFrame()
    if tf.exists():
        t = pd.read_parquet(tf)
        if {"PTS", "OPP_PTS", "W", "GP"} <= set(t.columns):   # "fraudulent" / "lucky": record vs point margin (Pythagorean, exponent 14)
            e = t["PTS"] ** 14 / (t["PTS"] ** 14 + t["OPP_PTS"] ** 14)
            t["WINS_VS_POINTS"] = (t["W"] - t["GP"] * e).round(1)
        t = _with_shots_and_screens(_with_play_types(t, season), season)
        team_cols = [c for c in t.select_dtypes(include="number").columns if not c.endswith("_ID") and c not in ("GP_RANK",)]
        _dump(out / "t" / "cur" / "_rows.json", t["TEAM"].tolist() if "TEAM" in t.columns else t["TEAM_ABBREVIATION"].tolist())
        for c in team_cols:
            _dump(out / "t" / "cur" / f"{c}.json", [_num(v) for v in t[c].to_numpy()])

    bio = _bio(raw, season)
    _dump(out / "f" / "bio.json", bio)
    _dump(out / "f" / "players.json", ranking)
    contracts = _contracts(d)
    award_day, awards = _awards(d)
    standings = _standings(d)
    game_day, games = _games()
    _dump(out / "f" / "contracts.json", contracts)
    try:                       # market inefficiencies (what teams pay for vs what wins), from the two facts just written
        import market
        market.build(contracts, ranking, out / "f", season=season)
    except Exception as ex:
        print(f"⚠️ Ask: market inefficiencies left out ({type(ex).__name__}: {ex})")
    # every team's picks with the Trade machine's values (Dec 26, a blind test: "rui + a first for herb jones" was graded
    # without the pick). [label, model value $M, year, round]; Ask counts them at pick_w, the machine's default view
    tr = d.get("trade") or {}
    if tr.get("picks"):
        _dump(out / "f" / "picks.json", {"pick_w": tr.get("pick_w"), "picks": {t: [x[:4] for x in v] for t, v in tr["picks"].items()}})
    # the Trade machine's wins estimate, for Ask's trade checks (Dec 29, the user: Brunson for Clowney + Murphy passed a
    # check that added up three-season wins; two players can't both play one starter's minutes). Per player: rating,
    # minutes a game, games out; per team: bench rating and games left; k: wins per unit (trade.html's delta())
    if tr.get("players"):
        _dump(out / "f" / "tradewins.json", {"k": tr.get("k"), "t": {t: [v["bench"], v["left"]] for t, v in tr["teams"].items()},
                                             "p": {x[0]: [x[6], x[7], x[8]] for x in tr["players"] if len(x) > 8}})
    # each team's contracts added up, exactly as the Contracts page's team picker shows them ("Hawks contracts add up
    # to +$422M, 5th of 30"): Dec 25, asked four times in a morning ("Which team has the best contracts")
    c0 = d.get("contracts")
    if c0 is not None and {"WORTH_FULL_M", "OWED_FULL_M", "TEAM"} <= set(c0.columns):
        v = c0["WORTH_FULL_M"] + (c0["RESIGN_M"] if "RESIGN_M" in c0.columns else 0) - c0["OWED_FULL_M"]
        tot = v.groupby(c0["TEAM"]).sum().sort_values(ascending=False)
        _dump(out / "f" / "contract_teams.json", [{"TEAM": k, "VALUE_M": int(round(x)), "N": int((c0["TEAM"] == k).sum())} for k, x in tot.items()])
    _dump(out / "f" / "awards.json", {"date": award_day, "races": awards})
    if d.get("paths"):                         # simulated paths to winning (awards/paths.py), for "what would it take"
        _dump(out / "f" / "paths.json", {"date": award_day, **d["paths"]})
    _dump(out / "f" / "standings.json", standings)
    if d.get("team_paths"):                    # the simulated seasons where each team reaches a goal (team/team_paths.py)
        _dump(out / "f" / "team_paths.json", d["team_paths"])
    _dump(out / "f" / "games.json", {"date": game_day, "games": games})
    try:
        recent = _recent(cur, out.parent / "games")
    except Exception as ex:
        recent = None
        print(f"⚠️ Ask: last-N-games data not refreshed ({type(ex).__name__}: {ex})")
    if recent:
        _dump(out / "f" / "recent.json", recent)
    deserving = _deserving(d)
    _dump(out / "f" / "deserving.json", deserving)
    try:
        _dump(out / "f" / "starters.json", _starting_fives())
    except Exception as ex:
        print(f"⚠️ Ask: starting lineups not refreshed ({type(ex).__name__}: {ex})")
    stories = _stories(B)
    _dump(out / "f" / "stories.json", stories)
    inj_day, injuries = _injuries()
    try:                       # an override newer than the injury report has no team yet: take it from the roster
        names = {"ATL": "Atlanta Hawks", "BOS": "Boston Celtics", "BKN": "Brooklyn Nets", "CHA": "Charlotte Hornets", "CHI": "Chicago Bulls",
                 "CLE": "Cleveland Cavaliers", "DAL": "Dallas Mavericks", "DEN": "Denver Nuggets", "DET": "Detroit Pistons",
                 "GSW": "Golden State Warriors", "HOU": "Houston Rockets", "IND": "Indiana Pacers", "LAC": "LA Clippers",
                 "LAL": "Los Angeles Lakers", "MEM": "Memphis Grizzlies", "MIA": "Miami Heat", "MIL": "Milwaukee Bucks",
                 "MIN": "Minnesota Timberwolves", "NOP": "New Orleans Pelicans", "NYK": "New York Knicks", "OKC": "Oklahoma City Thunder",
                 "ORL": "Orlando Magic", "PHI": "Philadelphia 76ers", "PHX": "Phoenix Suns", "POR": "Portland Trail Blazers",
                 "SAC": "Sacramento Kings", "SAS": "San Antonio Spurs", "TOR": "Toronto Raptors", "UTA": "Utah Jazz", "WAS": "Washington Wizards"}
        key = lambda n: "".join(c for c in unicodedata.normalize("NFKD", n) if c.isalnum()).lower()
        roster = {key(b["player"]): b["team"] for b in json.loads((out / "f" / "bio.json").read_text()) if b.get("team")}
        for r in injuries:
            tm = roster.get(key(r["player"]))           # not "t": that's the team stats frame, used for team_columns below (Dec 27)
            if not r.get("team") and tm:
                r["team"] = names.get(tm, tm)
    except Exception as ex:
        print(f"⚠️ Ask: injury teams not filled ({type(ex).__name__}: {ex})")
    try:                                     # each team's next games, so Ask can say when a player is due back (Muse, Dec 29)
        # from the last day of games the counts cover (the nightly's absences date): an override dated today counts
        # tonight's game, so tonight must stay in the list
        nxt = _next_games(f"{pd.read_parquet(ROOT / 'data' / 'award_absences.parquet')['DATE'].max():%Y-%m-%d}")
        tm = dict(zip(cur["PLAYER_NAME"], cur["TEAM_ABBREVIATION"]))
        for r in injuries + (dtd := _day_to_day(injuries, inj_day)):
            if tm.get(r["player"]):
                r["abbr"] = tm[r["player"]]
    except Exception as ex:
        nxt, dtd = None, _day_to_day(injuries, inj_day)
        print(f"⚠️ Ask: next games left out ({type(ex).__name__}: {ex})")
    _dump(out / "f" / "injuries.json", {"date": inj_day, "out": injuries, "dtd": dtd, "next": nxt})
    try:                                     # careers since 2003-04 + NBA.com's all-time leaders (Dec 30)
        _dump(out / "f" / "career.json", career_table(season=B.SEASON))
    except Exception as ex:
        print(f"⚠️ Ask: careers left out ({type(ex).__name__}: {ex})")
    try:                                     # every team against the cap (the Contracts page's Teams tab), plus next season
        _dump(out / "f" / "cap.json", cap_table(B))
    except Exception as ex:
        print(f"⚠️ Ask: cap table left out ({type(ex).__name__}: {ex})")
    try:
        past = _past_awards()
    except Exception as ex:
        print(f"⚠️ Ask: past awards left out ({type(ex).__name__}: {ex})")
        past = {}
    _dump(out / "f" / "past_awards.json", past)
    try:
        lineups = _lineups(d, B)
    except Exception as ex:
        print(f"⚠️ Ask: lineups left out ({type(ex).__name__}: {ex})")
        lineups = None
    if lineups:
        _dump(out / "f" / "lineups.json", lineups)

    active = cur[cur["SEASON_TYPE"] == "Regular Season"]
    max_gp = int(pd.to_numeric(active["GP"], errors="coerce").max()) if len(active) else 0
    manifest = {
        "season": season,
        "seasons": sorted(m["SEASON"].unique().tolist()),
        "row_fields": ["season", "playoffs", "player", "team", "position"],
        "positions": {"PG": "point guard", "SG": "shooting guard", "SF": "small forward", "PF": "power forward", "C": "center",
                      "G": ["PG", "SG"], "F": ["SF", "PF"], "BIG": ["PF", "C"], "WING": ["SG", "SF"]},
        "through": f"{pd.Timestamp(d['today']):%Y-%m-%d}" if d.get("today") is not None else None,
        "max_gp": max_gp,
        # who Ask ranks: the same as a player page's All stats tab (all_stats.GROUPS), so the two never disagree
        "minimums": {"rotation": "ROTATION", "floor": "FLOOR", "min": all_stats.MIN_MIN, "gp_share": all_stats.GP_SHARE,
                     "columns": all_stats.minimums()},
        "columns": {c: _tab_info(_col_info(m, c, is_lower_better(c)), c) for c in cols if c not in ("ROTATION", "FLOOR")},
        "team_columns": {c: {**_col_info(t, c, _team_lower(c, is_lower_better)), **({"dec": 2} if c.endswith("_PPP") else {}),
                             **({"page": TEAM_PAGE[c]} if c in TEAM_PAGE else {})} for c in team_cols},
        "skill_columns": {c: {**_col_info(cur, c, False), **_skill_info(c),
                              "page": "skills/rim-protection.html" if c in (RIM_COL, RIMPREV_COL) else "ball-screens.html" if c in (SWITCH_COL, POA_COL) else "skills/" + c[6:].lower().replace("_", "-") + ".html"} for c in skills},
        "facts": {"contracts": len(contracts), "awards": sorted(awards), "standings": len(standings),
                  "games_date": game_day, "games": len(games),
                  "injuries": len(injuries), "players": len(ranking), "bio": len(bio), "deserving": sorted(deserving), "stories": len(stories), "past_awards": {k: sorted(v) for k, v in past.items()},
                  "lineups": len(lineups["rows"]) if lineups else 0},
    }
    _dump(out / "manifest.json", manifest)
    import shutil
    shutil.copyfile(Path(__file__).with_name("ask_answer.js"), out / "answer.js")     # the answer display, loaded on first question
    try:
        import ask_prompt
        ask_prompt.build(manifest, out)
    except Exception as ex:
        print(f"⚠️ Ask: prompt.json not written ({type(ex).__name__}: {ex})")
    size = sum(f.stat().st_size for f in out.rglob("*.json"))
    return (f"Ask data: {len(cols)} columns + {len(skills)} skills, {n_cur} rows this season; "
            f"{len(contracts)} contracts, {len(awards)} award races, {len(games)} games ({game_day}); {size / 1e6:.1f} MB")
