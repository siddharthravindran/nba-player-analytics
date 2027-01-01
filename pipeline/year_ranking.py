"""The best players of a calendar year, for Ask ("who were the best players of 2026", "where did Brunson rank in 2026").

    python3 pipeline/year_ranking.py            # 2026 -> ~/nothing-but-numbers/ask/f/year2026.json

A calendar year spans two seasons: January to April is the end of one, October to December the start of the next. Each
player's rating for the year is his two season ratings (ratings/player_ranking.py, the site's model) weighted by his
regular-season games in that year. Games: the earlier season's from its saved play-by-play (a player counts in a game he
has any play in), the current season's from the master (GP). A part he wasn't rated in (too few games that season to
qualify) counts in his games but not in his rating; the file marks him "partial". Ranked: MIN_GAMES or more regular-season games in the year and MIN_MPG or more minutes a game.
The 2026 playoffs count: each playoff game weighs like a regular-season game, rated by P._playoff_ratings (the regular-season scale, shifted for tougher playoff defenses). No NBA.com requests. Dec 31, 2026: built for the "best players of 2026" card (user).
"""
import contextlib
import io
import json
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / x) for x in ("", "pipeline", "ratings", "awards", "team")]
OUT = ROOT.parent / "nothing-but-numbers" / "ask" / "f"
MIN_GAMES = 45
MIN_MPG = 25.0          # Dec 31 (user): a 20-minute role player (Alex Caruso) isn't one of the "best players"


def year_ranking(year=2026):
    import nba_paths  # noqa: F401
    import player_ranking as P
    from bbref_stats import name_key
    from nba_viz_utils import INDEX_COLS
    from team_projection import load_games
    prev, cur = f"{year - 1}-{str(year)[2:]}", f"{year}-{str(year + 1)[2:]}"
    df = pd.read_parquet(ROOT / "data" / "df_master_current.parquet").set_index(INDEX_COLS).sort_index()
    with contextlib.redirect_stdout(io.StringIO()):
        model = P.fit_rating_model(df)
        r_prev = P.rank_players(model, df, prev)
        r_cur = P.rank_players(model, df, cur)
        r_po = P._playoff_ratings(model, df, prev)          # the 2026 playoffs (April to June), on the regular-season scale
        games = load_games(prev)
    # the earlier season's games in this calendar year, from its play-by-play
    games = games[pd.to_datetime(games["DATE"]) >= f"{year}-01-01"]
    seen = []
    for gid in games["GAME_ID"]:
        d = pd.read_parquet(ROOT / "data" / "pbp" / prev / f"{gid}.parquet", columns=["personId"])
        seen += [int(i) for i in set(d["personId"]) if 0 < i < 1e9]             # team rows carry the team id
    g_prev = pd.Series(seen).value_counts()
    cap = pd.read_parquet(ROOT / "cache" / "common_all_players.parquet")
    names = dict(zip(cap["PERSON_ID"].astype(int), cap["DISPLAY_FIRST_LAST"]))
    gp = pd.Series({names.get(i, str(i)): n for i, n in g_prev.items()})
    gp = gp.groupby(gp.index.map(name_key)).sum()
    m = df.reset_index()
    m = m[(m["SEASON"] == cur) & (m["SEASON_TYPE"] == "Regular Season")]
    m = m.assign(k=m["PLAYER_NAME"].map(name_key), GP=pd.to_numeric(m["GP"], errors="coerce"))
    g_cur, team = m.groupby("k")["GP"].max(), m.groupby("k")["TEAM_ABBREVIATION"].last()
    # minutes a game in each season (the master's season average): the year's is weighted by his games in each part
    mp = df.reset_index()
    mp = mp[(mp["SEASON"] == prev) & (mp["SEASON_TYPE"] == "Regular Season")]
    min_prev = pd.to_numeric(mp["MIN"], errors="coerce").groupby(mp["PLAYER_NAME"].map(name_key)).max()
    min_cur = pd.to_numeric(m["MIN"], errors="coerce").groupby(m["k"]).max()
    # the 2026 playoffs: every game counts in games and minutes; the rating counts where he has a playoff rating
    # (P.PLAYOFF_MIN_GP+ games at the pool's minutes), like a regular-season part he wasn't rated in (Dec 31, user: "that was
    # a part of 2026", Brunson's title run)
    po = df.reset_index()
    po = po[(po["SEASON"] == prev) & (po["SEASON_TYPE"] == "Playoffs")]
    pk = po["PLAYER_NAME"].map(name_key)
    g_po = pd.to_numeric(po["GP"], errors="coerce").groupby(pk).max()
    min_po = pd.to_numeric(po["MIN"], errors="coerce").groupby(pk).max()
    rpo = (r_po.assign(k=r_po["Player"].map(name_key)).set_index("k")["RATING"] if r_po is not None else pd.Series(dtype=float))
    through = str(pd.read_parquet(ROOT / "data" / "player_games.parquet", columns=["DATE"])["DATE"].max())[:10]
    # the site's current team for each player (the master lags trades: Dec 30, Anthony Davis)
    pl = json.loads((OUT / "players.json").read_text())
    site_team = {name_key(p["Player"]): p["TEAM"] for p in pl}
    rp = r_prev.assign(k=r_prev["Player"].map(name_key)).set_index("k")["RATING"]
    rc = r_cur.assign(k=r_cur["Player"].map(name_key)).set_index("k")["RATING"]
    shown = {name_key(n): n for n in list(r_prev["Player"]) + list(r_cur["Player"]) + list(m["PLAYER_NAME"])}
    rows = []
    for k in set(gp.index) | set(g_cur.index):
        a, b, c = float(gp.get(k, 0)), float(g_cur.get(k, 0) or 0), float(g_po.get(k, 0) or 0)
        ra, rb, rc_ = rp.get(k), rc.get(k), rpo.get(k)
        wa, wb, wc = (a if ra is not None else 0), (b if rb is not None else 0), (c if rc_ is not None else 0)
        if wa + wb + wc == 0:
            continue
        rating = ((ra or 0) * wa + (rb or 0) * wb + (rc_ or 0) * wc) / (wa + wb + wc)
        ma, mb, mc = float(min_prev.get(k, 0) or 0), float(min_cur.get(k, 0) or 0), float(min_po.get(k, 0) or 0)
        mpg = (ma * a + mb * b + mc * c) / (a + b + c) if a + b + c else 0.0
        rows.append(dict(name=shown.get(k, k), team=site_team.get(k) or team.get(k), games=int(a + b + c), mpg=round(mpg, 1), rating=round(rating, 2),
                         partial=int((a > 0 and ra is None) or (b > 0 and rb is None)), g_prev=int(a), g_cur=int(b), g_po=int(c), r_po=None if rc_ is None else round(float(rc_), 2),
                         r_prev=None if ra is None else round(float(ra), 2), r_cur=None if rb is None else round(float(rb), 2)))
    t = pd.DataFrame(rows).sort_values("rating", ascending=False)
    # the games minimum counts regular-season games only (Dec 31, user): a lottery team's players can't add playoff
    # games, and Jalen Duren (44 + 14 weak playoff games) qualified on them
    q = (t["g_prev"] + t["g_cur"] >= MIN_GAMES) & (t["mpg"] >= MIN_MPG)
    t["rank"] = None
    t.loc[q, "rank"] = range(1, int(q.sum()) + 1)
    cols = ["rank", "name", "team", "games", "mpg", "rating", "partial", "g_prev", "g_cur", "r_prev", "r_cur", "g_po", "r_po"]
    out = {"year": year, "seasons": [prev, cur], "min_games": MIN_GAMES, "min_mpg": MIN_MPG, "ranked": int(q.sum()), "through": through,
           "cols": cols, "players": [[None if pd.isna(r[c]) else r[c] for c in cols] for _, r in t.iterrows()]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"year{year}.json").write_text(json.dumps(out, separators=(",", ":"), default=int))
    return t, out


if __name__ == "__main__":
    os.environ.setdefault("NBN_OFFLINE", "1")
    t, out = year_ranking(int(sys.argv[1]) if len(sys.argv) > 1 else 2026)
    print(f"year{out['year']}.json: {out['ranked']} ranked ({out['min_games']}+ games), {len(t)} rated; through {out['through']}")
    print(t[t["rank"].notna()].head(10)[["rank", "name", "team", "games", "rating", "partial"]].to_string(index=False))
