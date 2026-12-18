"""Backfill data/deserving_history/ for days before the daily save began (Dec 16, 2026), from the master's dated copies.

    python3 team/backfill_deserving.py            # every day with a copy and no file yet
    python3 team/backfill_deserving.py --dry-run  # which copy covers which day, and nothing else

Each copy's day: a copy saved before noon is the night before's games (the nightly ran in the morning until Dec 11,
2026), one saved after noon is that day's. Of several copies for a day, the last. Checked against the game log: the copy
must have that night's games (most teams that played at the log's count) and none from after, or the day is skipped.

Rebuilt as the build would have that day: the ratings refit on the copy, the injury list the award snapshot used that
day where one was saved (from Dec 9; before that none), Clutch from NBA.com through that day. Not Coach of the Year:
its margins and minutes come from today's game log and minutes, so --coy adds it to each day's file afterwards: the game
log cut at that day, and each team's minutes from the copy (a traded player's minutes with his old teams from today's
per-team minutes, capped at what he had played by that day, the rest with his team in the copy). Each file gets SOURCE
(the copy) and BACKFILLED; SAVED_AT is when the backfill ran.

    python3 team/backfill_deserving.py --coy      # add Coach of the Year to the backfilled days that lack it
"""
import argparse
import re
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "site"))
import build_awards as B                       # noqa: E402
import pandas as pd                            # noqa: E402
from daily_ratings import DESERVING_DIR, save_deserving   # noqa: E402

A = B.A
FIRST = pd.Timestamp("2026-11-02")             # the first night with a copy the season was far enough along for
SWITCH = pd.Timestamp("2026-12-11")            # snapshots dated the morning after until this day


def copies():
    """{day of games: path}, the last copy for each day."""
    out = {}
    for f in sorted((ROOT / "data").glob("df_master_current_backup_*.parquet")):
        m = re.search(r"_(\d{8})_(\d{4})", f.name)
        if not m:
            continue
        saved = pd.Timestamp(m.group(1))
        day = saved - pd.Timedelta(days=1) if int(m.group(2)[:2]) < 12 else saved
        if day >= FIRST:
            out[day] = f                                   # sorted by name, so the last copy of a day wins
    return dict(sorted(out.items()))


_GAMES = []


def games_through(day):
    if not _GAMES:                                 # once: the current season's log is fetched fresh on every load
        from team_projection import load_games
        _GAMES.append(load_games(B.SEASON))
    g = _GAMES[0]
    g = g[pd.to_datetime(g["DATE"]) <= day]
    return pd.concat([g["HOME"], g["AWAY"]]).value_counts()


def absences(day):
    """The injury list the award snapshot used for that day's games, if it was saved."""
    if not A.AWARD_ABSENCES.exists():
        return {}
    ab = pd.read_parquet(A.AWARD_ABSENCES)
    key = day + pd.Timedelta(days=1) if day < SWITCH else day
    on = ab[pd.to_datetime(ab["DATE"]) == key]
    return dict(zip(on["Player"], on["GAMES"]))


def tables(df, day):
    q = B._quiet
    model = q(B.fit_rating_model, df, verbose=False)
    bpm = q(B.fit_rating_model, df, target="bpm", verbose=False)
    star_v = q(A.fit_allstar_model, df, model, verbose=False)
    s = B.SEASON
    return dict(
        mip_des=q(A.deserving_mip, df, model, bpm, s, top=1000, market=False),
        dpoy_des=q(A.deserving_dpoy, df, model, bpm, s, top=1000),
        nba_des=q(A.deserving_allnba, df, model, bpm, s, next_up=1000),
        def_des=q(A.deserving_alldefense, df, model, bpm, s, next_up=1000),
        rook_des=q(A.deserving_allrookie, df, model, bpm, s),
        clutch_des=q(A.deserving_clutch, s, day=day + pd.Timedelta(days=1), top=None),
        star_des=q(A.deserving_allstars, df, model, bpm, s, voters=star_v),
        mvp_des=q(A.deserving_mvp, df, model, bpm, s, top=1000, market=False),
        smoy_des=q(A.deserving_smoy, df, model, bpm, s, top=1000, market=False))


def day_minutes(df, day):
    """Each player's minutes for each team through `day`, from the copy, as coaches._team_minutes gives them."""
    c = df[df["SEASON"] == B.SEASON]
    if "SEASON_TYPE" in c:
        c = c[c["SEASON_TYPE"] == "Regular Season"]
    tot = pd.DataFrame({"PLAYER_ID": c["PLAYER_ID"].astype(int), "TEAM": c["TEAM_ABBREVIATION"], "GP": c["GP"],
                        "MINUTES": (c["MIN"] * c["GP"]).astype(float)})
    now = pd.concat([pd.read_parquet(f).assign(TEAM=f.stem.rsplit("_", 1)[-1])
                     for f in (ROOT / "cache").glob(f"team_player_minutes_{B.SEASON}_*.parquet")], ignore_index=True)
    now = now.assign(PLAYER_ID=now["PLAYER_ID"].astype(int), MIN=now["MIN"].astype(float))
    rows = []
    for r in tot.itertuples():
        old = now[(now["PLAYER_ID"] == r.PLAYER_ID) & (now["TEAM"] != r.TEAM)]
        left = r.MINUTES
        for o in old.itertuples():                         # his old teams first: those minutes came before the trade
            m = min(o.MIN, left)
            if m > 0:
                rows.append((r.PLAYER_ID, o.TEAM, o.GP, m))
            left -= m
        rows.append((r.PLAYER_ID, r.TEAM, r.GP, max(left, 0.0)))
    return pd.DataFrame(rows, columns=["PLAYER_ID", "TEAM", "GP", "MINUTES"])


def coy_table(df, day, ctx):
    """Coach of the Year's most-deserving table through `day`."""
    import shutil
    import coaches as C
    import team_projection as TP
    model = B._quiet(B.fit_rating_model, df, verbose=False)
    games = _GAMES[0] if _GAMES else TP.load_games(B.SEASON)
    cut = games[pd.to_datetime(games["DATE"]) <= day]
    cache = C.DATA_DIR / "coaching_excess.parquet"
    keep = cache.with_suffix(".keep")
    shutil.copy2(cache, keep)                              # coaching_excess rewrites its cache: today's goes back after
    load, mins = TP.load_games, C._team_minutes
    try:
        TP.load_games = lambda s, *a, **k: cut if s == B.SEASON else load(s, *a, **k)
        C._team_minutes = lambda s: day_minutes(df, day) if s == B.SEASON else mins(s)
        e = B._quiet(C.coaching_excess, df, model)
    finally:
        TP.load_games, C._team_minutes = load, mins
        shutil.move(keep, cache)
    stats = C.stats_asof(ctx["tstats"], B.SEASON, day + pd.Timedelta(days=1), games=games)
    return B._quiet(C.deserving_coy, df, model, ctx["co"], stats, ctx["votes"], B.SEASON, top=100, excess=e)


def add_coy(todo):
    import coaches as C
    ctx = dict(co=B._quiet(C.fetch_coaches), votes=B._quiet(C.fetch_coy_votes),
               tstats=B._quiet(C.team_coaching_stats, current=True))
    games_through(pd.Timestamp.now())                      # the log, once
    for day, f in todo.items():
        path = DESERVING_DIR / f"{day:%Y-%m-%d}.csv"
        if not path.exists():
            continue
        t = pd.read_csv(path)
        if "BACKFILLED" not in t or (t["AWARD"] == "coy").any():
            continue
        started = time.time()
        try:
            c = coy_table(pd.read_parquet(f), day, ctx)
        except Exception as ex:
            print(f"{day:%b %d}: COY failed ({type(ex).__name__}: {ex})", flush=True)
            continue
        c = c.head(50).assign(AWARD="coy", SAVED_AT=t["SAVED_AT"].iloc[0], SOURCE=f.name, BACKFILLED=True)
        pd.concat([t, c], ignore_index=True).to_csv(path, index=False)
        print(f"{day:%b %d}: COY added ({c.iloc[0].get('Coach', c.iloc[0].get('COACH', '?'))} first) in {time.time() - started:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--coy", action="store_true", help="add Coach of the Year to backfilled days")
    ap.add_argument("--only", help="one day, YYYY-MM-DD")
    args = ap.parse_args()
    if args.coy:
        got = copies()
        add_coy({d: f for d, f in got.items() if not args.only or d == pd.Timestamp(args.only)})
        return
    todo = {d: f for d, f in copies().items() if not (DESERVING_DIR / f"{d:%Y-%m-%d}.csv").exists()}
    print(f"{len(todo)} days to fill")
    for day, f in todo.items():
        started = time.time()
        df = pd.read_parquet(f)
        gp = df.loc[df["SEASON"] == B.SEASON].groupby("TEAM_ABBREVIATION")["GP"].max()
        log, before = games_through(day), games_through(day - pd.Timedelta(days=1))
        played = [t for t in log.index if log[t] > before.get(t, 0)]            # teams that played that night
        later = [t for t in log.index if int(gp.get(t, 0)) > int(log[t])]       # games from after that night
        missing = [t for t in played if int(gp.get(t, 0)) < int(log[t]) and int(gp.get(t, 0)) == int(before.get(t, 0))]
        # a team none of whose players has played every game sits below the log every day: only a team at the night
        # before's count, with its whole-season leader, says that night's games are missing
        if later or len(missing) > len(played) // 2:
            print(f"{day:%b %d}: skipped, {f.name}: games after that night {later[:3]}, that night's missing {missing[:3]}")
            continue
        gp = int(log.max())
        if args.dry_run:
            print(f"{day:%b %d}: {f.name} ({gp} games), injury list {len(absences(day))} players")
            continue
        A.KNOWN_ABSENCES.clear()
        A.KNOWN_ABSENCES.update(absences(day))
        try:
            d = tables(df, day)
        except Exception as ex:
            print(f"{day:%b %d}: failed ({type(ex).__name__}: {ex})")
            continue
        path = save_deserving(d, day)
        if path:
            t = pd.read_csv(path).assign(SOURCE=f.name, BACKFILLED=True)
            t.to_csv(path, index=False)
            print(f"{day:%b %d}: saved {path.name}, {len(t)} rows, in {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
