"""Build one page from a saved data snapshot, to look at a change in seconds instead of a full build.

    python3 site/preview.py --snapshot              # gather today's data once (~5 min) and save it
    python3 site/preview.py standings               # then build pages from it: index, standings, trade, players,
    python3 site/preview.py skills/rim-protection   #   contracts, method, skills, skills/<slug>, a team (warriors)
    python3 site/preview.py index --out /tmp/look   # somewhere else (default: data/preview/site)

The snapshot is data/preview/snapshot.pkl (about 20MB). It lives in a regular folder so a restart doesn't wipe it, and
is left out of git and of the nightly backup: it's remade any time with --snapshot. Pages are written without
publishing; serve the folder (python3 -m http.server) to look. Player pages and links to them are not built here.
"""
import argparse
import pickle
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_awards as B                       # noqa: E402

PREVIEW = HERE.parent / "data" / "preview"
SNAPSHOT = PREVIEW / "snapshot.pkl"


def _with_p3(d):
    """The 3-season table, computed now when the snapshot predates it."""
    if d.get("players2") is None:
        import pandas as pd
        from player_ranking import fit_rating_model, rank_multi_year
        from trade_value import NOT_RETURNING
        df = pd.read_parquet(HERE.parent / "data" / "df_master_current.parquet")
        m = fit_rating_model(df, verbose=False)
        gp = df[df["SEASON"] == B.SEASON].groupby("PLAYER_NAME")["GP"].sum()
        for k in (2, 3):
            t = rank_multi_year(m, df, last=k)
            t = t[~t["Player"].isin(NOT_RETURNING)].reset_index(drop=True)
            t["RANK"] = range(1, len(t) + 1)
            t["GP_NOW"] = t["Player"].map(gp).fillna(0).astype(int)
            tm = df[df["SEASON"] == B.SEASON].drop_duplicates("PLAYER_NAME", keep="last").set_index("PLAYER_NAME")["TEAM_ABBREVIATION"]
            t["TEAM"] = t["Player"].map(tm).fillna(t["TEAM"])
            d[f"players{k}"] = t
    return d


def builders(d):
    """{page name: (relative path, function returning its html)}."""
    out = {"index": ("index.html", lambda: B.accent_names(B.page(d))),
           "standings": ("standings.html", lambda: B.standings_page(d)),
           "ball-screens": ("ball-screens.html", lambda: B.ball_screens_page(d)),
           "play-types": ("play-types.html", lambda: B.play_types_page(d)),
           "shots": ("shots.html", lambda: B.shots_page(d)),
           "latest-games": ("latest-games.html", lambda: B.night_page(d, list(B._night()[0])[-1], latest=True)),
           "game-chi-sas": ("games/2026-12-18-chi-sas.html", lambda: B.game_page(d, [x for x in B._night()[0][B.pd.Timestamp("2026-12-18")] if x["home"] == "SAS"][0])),
           "games-dec17": ("games/2026-12-17.html", lambda: B.night_page(d, B.pd.Timestamp("2026-12-17"))),
           "trade": ("trade.html", lambda: B.trade_page({**d, "trade": {**d["trade"], "cba": B.cba_data()}})),   # cap rules fresh
           "players": ("players.html", lambda: B.accent_names(B.players_page(d))),
           "players-3yr": ("players-3yr.html", lambda: B.accent_names(B.players3_page(_with_p3(d), 3))),
           "players-2yr": ("players-2yr.html", lambda: B.accent_names(B.players3_page(_with_p3(d), 2))),
           "contracts": ("contracts.html", lambda: B.accent_names(B.contracts_page(d))),
           "method": ("method.html", lambda: B.accent_names(B.method_page(d)))}
    import pandas as pd
    import skills as K
    master = lambda: pd.read_parquet(HERE.parent / "data" / "df_master_current.parquet")
    out["skills"] = ("skills.html", lambda: dict(K.build(d, B, master()))["skills.html"])
    for t in d["standings"]["TEAM"]:                 # team pages by their file name: warriors, lakers, ...
        f = B.team_file(t)
        out[f.replace(".html", "")] = (f, lambda t=t: B.accent_names(B.team_page(d, t)))
    for spec in K.SKILLS:
        rel = K.path(spec[0])
        out[rel.replace(".html", "")] = (rel, lambda rel=rel: dict(K.build(d, B, master()))[rel])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pages", nargs="*", help="pages to build (see above)")
    ap.add_argument("--snapshot", action="store_true", help="gather today's data and save it first")
    ap.add_argument("--out", default=str(PREVIEW / "site"))
    args = ap.parse_args()
    if args.snapshot:
        PREVIEW.mkdir(parents=True, exist_ok=True)
        d = B.gather()
        part = SNAPSHOT.with_suffix(".part")
        pickle.dump(d, open(part, "wb"))
        part.rename(SNAPSHOT)
        print(f"saved {SNAPSHOT} (games through {B.day(d['today'])})")
    if not args.pages:
        return
    if not SNAPSHOT.exists():
        sys.exit("no snapshot yet: run with --snapshot first")
    d = pickle.load(open(SNAPSHOT, "rb"))
    B._ALL_TEAMS[:] = list(d["standings"]["TEAM"])
    B.NAV_ON[0] = True
    out = Path(args.out)
    known = builders(d)
    for name in args.pages:
        if name not in known:
            sys.exit(f"unknown page {name!r}; one of: {', '.join(sorted(known))}")
        rel, make = known[name]
        path = out / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        html = B.with_counter(B.with_icons(B.finish_page(path, make(), out)))
        path.write_text(html)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
