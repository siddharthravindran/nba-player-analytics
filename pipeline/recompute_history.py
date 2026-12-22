"""Recompute award snapshots for past days with today's models, from the daily master backups.

    /usr/bin/python3 pipeline/recompute_history.py 2026-11-09 2026-11-15      # these days
    /usr/bin/python3 pipeline/recompute_history.py --from 2026-11-02            # every saved day from then on
    /usr/bin/python3 pipeline/recompute_history.py --from 2026-11-02 --workers 6

Each day is measured the way the morning job measured it then: the master as it stood after the last refresh before
6pm that day (games through the day before), from data/df_master_current_backup_*.parquet. Days from
awards.INJURIES_FROM on count that day's saved absences (data/award_absences.parquet) and this season's B-Ref stats
(today's: there's no old copy, so those days are off by whatever B-Ref changed since). Days before count this
season's B-Ref stats from the Wayback Machine's copy saved that morning (bbref_wayback.py), and the long injuries
public by then (past_absences); short injuries before INJURIES_FROM have no record. Coach of the Year rows are kept as they are (no games rule; it has its own backfill).

The history is copied to data/award_history_backup_<stamp>.parquet before anything is written, and each finished day
goes to data/recompute_parts/ first, so a run that dies partway loses nothing: run it again with --merge-only to fold
in what finished. Days run in parallel (one process each, ~2 GB and ~5 minutes a day).
"""
import argparse
import contextlib
import io
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import nba_paths  # noqa: E402,F401  (puts awards/, team/, ratings/ on the path)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SEASON = "2026-27"
PARTS = ROOT / "data" / "recompute_parts"
_CLUTCH = None


def _q(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def _backups():
    from nba_viz_utils import DATA_DIR
    out = {}
    for p in DATA_DIR.glob("df_master_current_backup_*.parquet"):
        m = re.search(r"_(\d{8}_\d{4})\.parquet$", p.name)
        if m:
            out[pd.to_datetime(m.group(1), format="%Y%m%d_%H%M")] = p
    return out


NIGHT_FROM = pd.Timestamp("2026-12-11")   # from here a day's snapshot is that night's (update_master.GAME_DAY)


def _master_for(D, backups):
    """The master after the last refresh before 6pm on D: each backup is the master as it stood before the next refresh,
    so the first backup after that refresh. The current master when there's no later backup (today)."""
    from nba_viz_utils import DATA_DIR, INDEX_COLS
    if D >= NIGHT_FROM:            # the nightly job (11:30pm, or the 4am backup): the master saved after that night's games
        night = [t for t in backups if D + pd.Timedelta(hours=20) <= t < D + pd.Timedelta(hours=36)]
        t = max(night) if night else None
    else:
        R = max(t for t in backups if t < D + pd.Timedelta(hours=18))
        later = [t for t in backups if t > R]
        t = min(later) if later else None
    cur = pd.read_parquet(DATA_DIR / "df_master_current.parquet").set_index(INDEX_COLS).sort_index()
    if t is None:
        return cur, "current"
    df = pd.read_parquet(backups[t]).set_index(INDEX_COLS).sort_index()
    missing = [c for c in cur.columns if c not in df.columns]          # columns added since: blank for this season
    if missing:
        fill = cur[missing].copy()
        fill.loc[fill.index.get_level_values("SEASON") == SEASON, :] = np.nan
        df = df.join(fill, how="left")
    return df, f"{t:%m-%d %H:%M}"


def _init():
    global _CLUTCH
    import awards as A
    _CLUTCH = _q(A.fit_clutch_model, verbose=False)


def past_absences(D, df):
    """For a day before injury reports were saved: the long absences that were public by then, from your overrides
    (absence_overrides.py). Each counts from the date you set it, less the team's games played before D, so a day sees
    only what was known on it, never the games he went on to miss. Short absences have no record and stay out."""
    import awards as A
    from team_projection import load_games
    from player_ranking import _regular_season
    games = load_games(SEASON)
    games = games[games["DATE"] < D]
    cur = _regular_season(df)
    cur = cur[cur["SEASON"] == SEASON].sort_values("GP").drop_duplicates("PLAYER_ID", keep="last")
    team = dict(zip(cur["PLAYER_NAME"].map(A.norm_name), cur["TEAM_ABBREVIATION"]))
    out = {}
    past = [(name, (n, since)) for name, v in A.load_past_overrides().items() for (n, since, until) in (v if isinstance(v, list) else [v])
            if D < pd.Timestamp(until)]                                   # a list when he was out more than once
    for name, (n, since, *known) in list(A.load_overrides().items()) + past:
        since = pd.Timestamp(since)
        if since > D or (known and pd.Timestamp(known[0]) > D):     # the length wasn't public yet (Cunningham)
            continue
        t = team.get(A.norm_name(name)) or A._contract_team(name)
        if t is None:
            continue
        left = n - int((((games["HOME"] == t) | (games["AWAY"] == t)) & (games["DATE"] >= since)).sum())
        if left > 0:
            out[name] = left
    return out


def with_wayback(D, df):
    """For a day before INJURIES_FROM: this season's B-Ref stats as the saved copy from that morning had them
    (bbref_wayback.py), in place of none. Returns (df, copy time) or (df, None) when there's no copy."""
    import bbref_wayback as W
    from bbref_stats import add_bbref_advanced
    got = W.asof(D)
    if got is None:
        return df, None
    snap, t = got
    new = _q(add_bbref_advanced, df, snap)
    now = df.index.get_level_values("SEASON") == SEASON
    out = df.copy()
    for c in [c for c in new.columns if c.startswith("BBR_")]:
        if c not in out.columns:
            out[c] = np.nan
        out[c] = out[c].astype(object) if new[c].dtype == object else out[c]
        out.loc[now, c] = new.loc[now, c].to_numpy()
    return out, t


def one_day(day, today, race=None):
    """Recompute one day and save it to PARTS. Returns a line for the log. race: only that race (awards.race_snapshot),
    for a change to its model alone; the merge then replaces only its rows."""
    import awards as A
    from player_ranking import fit_rating_model
    D, t0 = pd.Timestamp(day), time.time()
    df, src = _master_for(D, _backups())
    live = D >= pd.Timestamp(A.INJURIES_FROM)
    A.KNOWN_ABSENCES.clear()
    if live:
        ab = pd.read_parquet(A.AWARD_ABSENCES)
        A.KNOWN_ABSENCES.update(dict(zip(ab.loc[ab.DATE == D, "Player"], ab.loc[ab.DATE == D, "GAMES"])))
        for n, g in past_absences(D, df).items():    # long injuries public by then but entered later (Cunningham, Dec 9:
            same = [k for k in A.KNOWN_ABSENCES if A.norm_name(k) == A.norm_name(n)]   # the report said 4 games, you 13)
            if not same:
                A.KNOWN_ABSENCES[n] = g
            elif g > A.KNOWN_ABSENCES[same[0]]:
                A.KNOWN_ABSENCES[same[0]] = g
    else:
        A.KNOWN_ABSENCES.update(past_absences(D, df))
    wb = None
    if not live:                                     # B-Ref stats from the saved copy of that morning
        df, wb = with_wayback(D, df)
    bb = live or wb is not None
    # injuries=True with nothing known would read today's injury report: never for a past day
    model = _q(fit_rating_model, df, verbose=False)
    if race:
        snap = _q(A.race_snapshot, race, df, model, SEASON, injuries=bool(A.KNOWN_ABSENCES), bbref=bb).assign(DATE=D)
        PARTS.mkdir(parents=True, exist_ok=True)
        snap.to_parquet(PARTS / f"{D:%Y%m%d}.parquet", index=False)
        top = snap[snap.AWARD == race].head(3)
        return f"{D.date()} from {src}{f', B-Ref {wb:%m-%d}' if wb is not None else ''} ({time.time() - t0:.0f}s): {race} " + ", ".join(f"{p} {c:.0%}" for p, c in zip(top.Player, top.CHANCE))
    snap = _q(A.award_snapshot, df, model, SEASON, injuries=bool(A.KNOWN_ABSENCES), bbref=bb)
    drop = ["Clutch Player of the Year", "Coach of the Year"] + ([] if live else ["MVP (B-Ref tracker)"])
    snap = snap[~snap["AWARD"].isin(drop)]
    hist = pd.read_parquet(A.AWARD_HISTORY)
    coy = hist[(hist.DATE == D) & (hist.AWARD == "Coach of the Year")].drop(columns="DATE")
    cl, _ = _q(A.clutch_snapshot, day=(None if D == today else D), model=_CLUTCH)
    snap = pd.concat([snap, coy, cl], ignore_index=True).assign(DATE=D)
    PARTS.mkdir(parents=True, exist_ok=True)
    snap.to_parquet(PARTS / f"{D:%Y%m%d}.parquet", index=False)
    mvp = snap[snap.AWARD == "MVP"].sort_values("CHANCE", ascending=False).head(2)
    return f"{D.date()} from {src}{f', B-Ref {wb:%m-%d}' if wb is not None else ''} ({time.time() - t0:.0f}s): MVP " + ", ".join(f"{p} {c:.0%}" for p, c in zip(mvp.Player, mvp.CHANCE))


def merge(one_race=False):
    """Fold every finished day in PARTS into the history (backed up first), then clear PARTS. A full recompute
    replaces whole days; one_race (--race) replaces only the races it redid."""
    import awards as A
    parts = sorted(PARTS.glob("*.parquet")) if PARTS.exists() else []
    if not parts:
        print("nothing to merge")
        return
    h = pd.read_parquet(A.AWARD_HISTORY)
    stamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M")
    h.to_parquet(ROOT / "data" / f"award_history_backup_{stamp}.parquet", index=False)
    new = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    # replace what was recomputed: every race of a day, or only the races a --race run redid
    redone = set(zip(new.DATE, new.AWARD))
    keep = (~pd.Series([(d, a) in redone for d, a in zip(h.DATE, h.AWARD)], index=h.index) if one_race
            else ~h.DATE.isin(set(new.DATE)))
    out = pd.concat([h[keep], new], ignore_index=True).sort_values(["DATE", "AWARD", "RANK"])
    out.to_parquet(A.AWARD_HISTORY, index=False)
    for p in parts:
        p.unlink()
    print(f"merged {new.DATE.nunique()} days ({new.DATE.min().date()} to {new.DATE.max().date()}); "
          f"the history before is data/award_history_backup_{stamp}.parquet")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("days", nargs="*", help="days to recompute, YYYY-MM-DD")
    ap.add_argument("--from", dest="start", help="every day already in the history from this one on")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--merge-only", action="store_true", help="just fold finished days into the history")
    ap.add_argument("--no-merge", action="store_true", help="leave finished days in PARTS (merge later with --merge-only)")
    ap.add_argument("--race", help='recompute one race only, after a change to its model alone (e.g. "All-Defensive")')
    args = ap.parse_args()
    if args.merge_only:
        merge(one_race=bool(args.race))
        return
    import awards as A
    have = sorted(pd.to_datetime(pd.read_parquet(A.AWARD_HISTORY)["DATE"]).dt.normalize().unique())
    days = [pd.Timestamp(x) for x in args.days]
    if args.start:
        days += [d for d in have if d >= pd.Timestamp(args.start)]
    days = sorted(set(days))
    if not days:
        ap.error("give days or --from")
    today = pd.Timestamp.today().normalize()
    print(f"recomputing {len(days)} days with {min(args.workers, len(days))} workers", flush=True)
    with ProcessPoolExecutor(max_workers=min(args.workers, len(days)), initializer=_init) as ex:
        futs = {ex.submit(one_day, str(d.date()), today, args.race): d for d in days}
        for f in as_completed(futs):
            try:
                print(f.result(), flush=True)
            except Exception as e:
                print(f"{futs[f].date()} FAILED: {type(e).__name__}: {e}", flush=True)
    if not args.no_merge:
        merge(one_race=bool(args.race))


if __name__ == "__main__":
    main()
