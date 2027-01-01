"""Refresh the in-progress season in the master — the notebook's "Refresh the master" cells as a script.

    python3 pipeline/update_master.py              # refresh, check, save + timestamped backup
    python3 pipeline/update_master.py --dry-run    # refresh and check, write nothing
    python3 pipeline/update_master.py --extras     # also team tables, monthly splits, Inside the Game, the award
                                                   # snapshot and the awards site (built and pushed)
    python3 pipeline/update_master.py --keep-backups 30

Meant to run unattended every morning (see launchd/com.nbadatavis.update-master.plist),
so it is careful about what it writes:

  - nothing is written unless the refreshed master passes the checks below;
  - the canonical file is replaced in one step, so a crash can't leave half a file;
  - if no stat changed (no games last night), nothing is written at all.

The Basketball-Reference columns are refreshed in the same run. That site posts
last night's games a few hours after the NBA does, so a run before it has
updated leaves those columns one day behind until the next run.

The season it refreshes is ACTIVE_SEASON / ACTIVE_SEASON_TYPE in nba_viz_utils.py.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd

from bbref_stats import add_bbref_advanced, load_advanced
from nba_viz_utils import (ACTIVE_SEASON, ACTIVE_SEASON_TYPE, DATA_DIR, INDEX_COLS, ON_OFF_COLS, add_on_off,
                           backfill_master, get_active_slice, refresh_active_season_data)

MASTER = DATA_DIR / "df_master_current.parquet"


def refresh(df_master):
    """The same two paths as the notebook: patch the season in place, or build it if it's new."""
    if ACTIVE_SEASON in set(df_master.index.get_level_values("SEASON")):
        df_master, _ = refresh_active_season_data(
            df_master, active_season=ACTIVE_SEASON, active_season_type=ACTIVE_SEASON_TYPE,
            force_refresh=True, timeout=180)
    else:
        print(f"{ACTIVE_SEASON} not in master — building its rows from scratch.")
        df_master = backfill_master(df_master, [ACTIVE_SEASON], season_types=(ACTIVE_SEASON_TYPE,))
    # on/off is not part of the standard refresh; keep it current once it has been added
    if all(c in df_master.columns for c in ON_OFF_COLS):
        df_master = add_on_off(df_master, [ACTIVE_SEASON], season_types=(ACTIVE_SEASON_TYPE,), force_refresh=True)
    df_master = refresh_matchups(df_master)
    return refresh_bbref(df_master)


def refresh_matchups(df_master):
    """Re-fetch this season's matchups and rewrite its matchup columns, once they have been added. On failure the
    columns are left as they were (a day old)."""
    from matchups import MASTER_COLS, add_matchups
    if not all(c in df_master.columns for c in MASTER_COLS.values()) or ACTIVE_SEASON_TYPE != "Regular Season":
        return df_master
    try:
        return add_matchups(df_master, [ACTIVE_SEASON], fetch=True)[df_master.columns]
    except Exception as e:
        print(f"⚠️ matchup columns not refreshed ({type(e).__name__}: {e}) — keeping the old ones")
        return df_master


def refresh_bbref(df_master, advanced=None):
    """Re-join the Basketball-Reference columns (BPM, age, ...), which the NBA refresh above doesn't touch.

    Like on/off, only once they have been added. If Basketball-Reference can't
    be reached or returns nothing for this season, the columns are left as they
    were rather than blanked — a day-old BPM is better than none.
    """
    if not any(c.startswith("BBR_") for c in df_master.columns):
        return df_master
    try:
        advanced = load_advanced() if advanced is None else advanced
        if ACTIVE_SEASON not in set(advanced["SEASON"]):
            raise ValueError(f"no {ACTIVE_SEASON} rows came back")
        return add_bbref_advanced(df_master, advanced)[df_master.columns]          # keep the column order
    except Exception as e:
        print(f"⚠️ Basketball-Reference columns not refreshed ({type(e).__name__}: {e}) — keeping the old ones")
        return df_master


def drop_stale_team_rows(df_master):
    """Remove the row a player leaves behind when he changes teams mid-season.

    The master is indexed by team, and a season row carries the player's totals
    under his latest team. After a trade the refresh adds a row for the new team
    but the old team's row stays, frozen at the day he left. Of a player's rows
    for the active season, keep the one with the most games (then the fullest).
    Returns the cleaned master and the number of rows removed.
    """
    flat = df_master.reset_index()
    active = (flat["SEASON"] == ACTIVE_SEASON) & (flat["SEASON_TYPE"] == ACTIVE_SEASON_TYPE)
    rows = flat[active].assign(_gp=pd.to_numeric(flat.loc[active, "GP"], errors="coerce").fillna(-1),
                               _filled=flat[active].notna().sum(axis=1))
    keep = rows.sort_values(["_gp", "_filled"]).drop_duplicates("PLAYER_ID", keep="last").index
    stale = rows.index.difference(keep)
    if len(stale):
        gone = flat.loc[stale]
        print(f"🧹 removed {len(stale)} stale rows left by team changes: "
              + ", ".join(f"{n} ({t})" for n, t in zip(gone["PLAYER_NAME"], gone["TEAM_ABBREVIATION"])))
        flat = flat.drop(index=stale)
    return flat.set_index(list(df_master.index.names)).sort_index(), len(stale)


def problems(before, after, removed=0):
    """Reasons not to save. An empty list means the refreshed master is safe to write.

    removed: stale rows dropped on purpose by drop_stale_team_rows, which don't count as lost.
    """
    found = []
    if len(after) + removed < len(before):
        found.append(f"rows went down: {len(before):,} -> {len(after):,}")
    lost = sorted(set(before.columns) - set(after.columns))
    if lost:
        found.append(f"{len(lost)} columns disappeared, e.g. {lost[:5]}")
    more_dupes = int(after.index.duplicated().sum()) - int(before.index.duplicated().sum())
    if more_dupes > 0:
        found.append(f"{more_dupes} new duplicate index rows")

    seasons = after.index.get_level_values("SEASON")
    old_seasons = before.index.get_level_values("SEASON")
    if (seasons != ACTIVE_SEASON).sum() != (old_seasons != ACTIVE_SEASON).sum():
        found.append("the number of rows in finished seasons changed")

    now, was = after[seasons == ACTIVE_SEASON], before[old_seasons == ACTIVE_SEASON]
    if now.empty:
        found.append(f"no {ACTIVE_SEASON} rows after the refresh")
    elif "GP" in now.columns and not was.empty:
        gp_now, gp_was = pd.to_numeric(now["GP"], errors="coerce").max(), pd.to_numeric(was["GP"], errors="coerce").max()
        if gp_now < gp_was:
            found.append(f"most games played went down: {gp_was:g} -> {gp_now:g}")
        # a season slice that comes back mostly empty means an endpoint returned nothing
        if now.notna().mean().mean() < 0.8 * was.notna().mean().mean():
            found.append("the season's rows are much emptier than before")
    return found


def save(df_master, keep_backups=None):
    flat = df_master.reset_index()
    tmp = MASTER.with_suffix(".parquet.tmp")
    flat.to_parquet(tmp, index=False)
    os.replace(tmp, MASTER)                                    # one step: never a half-written master
    stamp = pd.Timestamp.now(tz="America/Los_Angeles").strftime("%Y%m%d_%H%M")
    backup = DATA_DIR / f"df_master_current_backup_{stamp}.parquet"
    flat.to_parquet(backup, index=False)
    print(f"💾 saved {MASTER.name} and {backup.name}")
    if keep_backups:
        old = sorted(DATA_DIR.glob("df_master_current_backup_*.parquet"))[:-keep_backups]
        for path in old:
            path.unlink()
        if old:
            print(f"🧹 removed {len(old)} backups older than the newest {keep_backups}")


def roll_todo():
    """TODO.md (local, never committed): the "## Today (...)" heading becomes the morning after this run, so the list
    reads right when the day starts (Dec 29, the user's ask). Only the date changes; the items are Claude's to move."""
    import re
    from datetime import datetime, timedelta
    f = Path(__file__).resolve().parents[1] / "TODO.md"
    if not f.exists():
        return "no TODO.md"
    now = datetime.now()
    day = (now + timedelta(hours=6)).date()          # a 10:45pm run is for tomorrow morning; a 1am run, for today
    text = f.read_text()
    label = f"{day:%a %b} {day.day}"
    new = re.sub(r"^## Today \(.*?\)", f"## Today ({label})", text, count=1, flags=re.M)
    new = re.sub(r"Last updated: [^\n]*", f"Last updated: {now:%b %d, %Y}, {now:%I:%M%p}".replace(", 0", ", "), new, count=1)
    if new != text:
        f.write_text(new)
    return f"Today = {label}"


def extras():
    """Tables that live beside the master. A failure here never affects the master."""
    import lineups
    from inside_the_game import fetch_inside_the_game
    from monthly_splits import build_monthly
    from team_stats import build_team_data
    jobs = {
        "inside the game": lambda: fetch_inside_the_game(ACTIVE_SEASON, ACTIVE_SEASON_TYPE),
        "team tables": lambda: build_team_data(ACTIVE_SEASON, ACTIVE_SEASON_TYPE, force_refresh=True),
        "monthly players": lambda: build_monthly([ACTIVE_SEASON], season_type=ACTIVE_SEASON_TYPE, force_refresh=True),
        "monthly teams": lambda: build_monthly([ACTIVE_SEASON], who="team", season_type=ACTIVE_SEASON_TYPE,
                                               force_refresh=True),
    }
    jobs["lineups"] = lambda: lineups.refresh(GAME_DAY)
    jobs["play-by-play"] = play_by_play             # before the site: the Last night page and team pages draw from it
    jobs["rim points saved"] = rim_points_saved     # after the play-by-play it reads, before the site; if it fails, pages use the last file or leave the column out
    jobs["best of 2026"] = year_ranking_2026          # before the site, which carries ask/f into the push; skips after 2026
    jobs["award snapshot"] = award_snapshot          # last: the slowest, and it reads the master just saved
    jobs["awards site"] = publish_site               # after the snapshot it draws from
    jobs["game of the night card"] = swing_card       # after the site, which saves each game's story
    jobs["play-type snapshot"] = playtype_snapshot     # before the backup, so it's carried too
    jobs["to-do date"] = roll_todo                   # TODO.md's "Today" heading, for the morning
    jobs["back up data/ to GitHub"] = backup_data    # last, so it carries today's snapshot
    failed = set()
    for name, job in jobs.items():
        if name == "awards site" and "award snapshot" in failed:
            print("⚠️ awards site not published: today's snapshot failed")
            continue
        try:
            job()
        except Exception as e:
            failed.add(name)
            print(f"⚠️ {name} failed: {type(e).__name__}: {e}")
    if failed:
        from health import notify
        notify("Nightly job: some steps failed", ", ".join(sorted(failed)) + " (see logs/update_master.log)")


def playtype_snapshot():
    """Tonight's season play-type tables (the 10 player offense ones the master refresh just downloaded), saved as one
    dated file in data/playtype_snapshots/, so two nights can be subtracted for a "last 7 days" play-type list. No new
    NBA.com requests. NBA.com gives these per game, rounded (POSS and PTS to 0.1), so totals = per game x GP are off by
    up to 0.05 x GP each: use a week's difference only with a possessions minimum. Skipped if a table wasn't refreshed today."""
    from nba_viz_utils import CACHE_DIR
    out = MASTER.parent / "playtype_snapshots"
    out.mkdir(exist_ok=True)
    keep = ["PLAYER_ID", "PLAYER_NAME", "TEAM_ABBREVIATION", "PLAY_TYPE", "GP", "POSS", "PTS", "FGM", "FGA", "PPP", "POSS_PCT"]
    parts, stale = [], []
    for f in sorted(Path(CACHE_DIR).glob(f"nba_stats_synergy_*_{ACTIVE_SEASON}_regular_season_player_pergame_offensive.parquet")):
        if time.time() - f.stat().st_mtime > 18 * 3600:
            stale.append(f.name.split("_")[3])
            continue
        x = pd.read_parquet(f)
        parts.append(x[[c for c in keep if c in x.columns]])
    if not parts:
        print("⚠️ play-type snapshot skipped: no table refreshed today")
        return
    snap = pd.concat(parts, ignore_index=True)
    snap.to_parquet(out / f"{GAME_DAY.date()}.parquet", index=False)
    print(f"📸 play-type snapshot: {snap['PLAY_TYPE'].nunique()} play types, {len(snap):,} rows"
          + (f" (stale, left out: {', '.join(stale)})" if stale else ""))


def swing_card():
    """The night's best game as a promo card: data/preview/cards/swing-<date>.png (not posted anywhere)."""
    sys.path.insert(0, str(MASTER.parent.parent / "site"))
    import swing_card as S
    S.make()


def play_by_play():
    """Last night's play-by-play from NBA.com (only games not saved yet), for the win-probability charts."""
    import pbp_backfill
    failed = pbp_backfill.backfill(ACTIVE_SEASON)
    if failed:
        raise RuntimeError(f"{len(failed)} game(s) not fetched: {', '.join(failed[:5])}")


def rim_points_saved():
    """Rim points saved per 100 opponent shots (pipeline/rim_saved.py), from the play-by-play just saved. No requests."""
    import rim_saved
    rim_saved.build()


def year_ranking_2026():
    """The best players of 2026 for Ask (pipeline/year_ranking.py -> ask/f/year2026.json), from the master just saved.
    No requests. Only while the game night is in 2026: after Dec 31 the year is final (Dec 31, 2026)."""
    if str(GAME_DAY)[:4] != "2026":
        return
    import year_ranking
    year_ranking.year_ranking(2026)


def backup_data():
    from health import backup_to_github
    backup_to_github()


def award_snapshot(refresh=True, day=None):
    """Today's chances in every award race, added to data/award_history.parquet (awards.save_award_snapshot), counting
    the injury report read fresh plus your overrides (awards/absence_overrides.py), as the notebook's absences cell
    does. Dated the game night it covers (GAME_DAY): the 11:30pm run tonight's, the 4am backup last night's. Until
    Dec 11, 2026 the job ran at 4am and dated each snapshot the morning after.

    refresh=False reads the injury report saved last time instead of fetching it, and `day` dates the snapshot (a
    daytime rebuild passes the latest saved snapshot's date, so it replaces that one rather than adding a night with no
    games yet): build_awards.py --refit
    uses both, so an override change shows in the award odds with no network requests."""
    sys.path.insert(0, str(MASTER.parent.parent))
    import nba_paths  # noqa: F401  (the awards and ratings folders)
    from awards import KNOWN_ABSENCES, add_absences, load_overrides, save_award_snapshot, use_injury_report
    from player_ranking import fit_rating_model
    started = time.time()
    df = pd.read_parquet(MASTER).set_index(INDEX_COLS).sort_index()
    KNOWN_ABSENCES.clear()
    try:
        use_injury_report(df, refresh=refresh)
    except Exception as e:
        print(f"⚠️ injury report not read ({type(e).__name__}: {e}); overrides only")
    stale = add_absences(df, load_overrides()).attrs.get("stale", [])
    if stale:                                    # the site is about to show them healthy
        from health import notify
        notify("Injury count ran out", ", ".join(stale) + ": still out, set a new number of games")
    print(f"🩹 {len(KNOWN_ABSENCES)} absences counted")
    snap = save_award_snapshot(df, fit_rating_model(df, verbose=False), date=day or GAME_DAY)
    print(f"🏆 award snapshot saved: {len(snap):,} rows, {snap['AWARD'].nunique()} races ({time.time() - started:.0f}s)")


def publish_site():
    """Rebuild the awards site from today's snapshot and push it (site/build_awards.py --publish)."""
    import subprocess
    root = MASTER.parent.parent
    subprocess.run([sys.executable, "-W", "ignore", str(root / "site" / "build_awards.py"), "--publish"], cwd=root, check=True)


# Runs at 11:30pm (the night's games) and 4:05am (a backup: only if the night run didn't finish). Either way the day's
# snapshot is saved under the game night's date: tonight's at 11:30pm, last night's at 4am.
LAST_RUN = MASTER.parent / "last_game_night.txt"    # the game night the last finished run covered
LOCK = MASTER.parent / "update_master.lock"         # the running job's process id
FINAL_WAIT_MIN, FINAL_TRIES = 15, 6                 # games still going at 11:30: check every 15 minutes, for 90 at most
FINAL_SEEN = MASTER.parent / "games_final_seen.txt"  # "<game night> <when every game was first seen final>" (--after-final)
GAME_DAY = None


def game_night(now=None):
    """The game night a run covers: tonight from noon on, last night before noon."""
    now = now or pd.Timestamp.now(tz="America/Los_Angeles").tz_localize(None)
    return (now - pd.Timedelta(days=1 if now.hour < 12 else 0)).normalize()


def games_left(day):
    """That night's regular-season games not yet final (schedule gameStatus 3 = final)."""
    sys.path.insert(0, str(MASTER.parent.parent))
    import nba_paths  # noqa: F401
    from team_projection import _schedule, CURRENT
    sch = _schedule(CURRENT)
    sch = sch[sch["gameId"].astype(str).str.startswith("002")]
    on = sch[pd.to_datetime(sch["gameDate"]).dt.normalize() == day]
    return int((on["gameStatus"] != 3).sum())


def ready_after_final(minutes):
    """True once every game of GAME_DAY has been final for `minutes` (by when this job first saw them all final);
    quiet otherwise, since it is asked every 15 minutes."""
    import contextlib, io
    try:
        with contextlib.redirect_stdout(io.StringIO()):        # the cache's fetch notes, every 15 minutes, are noise
            left = games_left(GAME_DAY)
    except Exception as e:
        print(f"⚠️ {pd.Timestamp.now():%H:%M} schedule not read ({type(e).__name__}: {e}); trying again next check")
        return False
    if left:
        return False
    now = pd.Timestamp.now(tz="America/Los_Angeles").tz_localize(None)
    if 3 <= now.hour < 12:                              # the morning backstop: last night's games are long over
        return True
    seen = FINAL_SEEN.read_text().split() if FINAL_SEEN.exists() else []
    if len(seen) != 2 or seen[0] != f"{GAME_DAY.date()}":
        FINAL_SEEN.write_text(f"{GAME_DAY.date()} {now:%Y-%m-%dT%H:%M}\n")
        print(f"🏁 {now:%H:%M} every game on {GAME_DAY.date()} is final; the update runs from {now + pd.Timedelta(minutes=minutes):%H:%M}")
        return minutes <= 0
    if now - pd.Timestamp(seen[1]) < pd.Timedelta(minutes=minutes):
        return False
    return stats_final(GAME_DAY, now)


def stats_final(day, now):
    """True once NBA.com's stats have every game of `day` finished: a result and at least 240 team minutes. The
    schedule says final well before the stats do; on Dec 17, 2026 the stats still had Hawks-Nuggets at halftime
    20 minutes after it ended. Until then this waits (the next 15-minute check asks again); the morning backstop
    doesn't ask."""
    import contextlib, io
    sys.path.insert(0, str(MASTER.parent.parent))
    import nba_paths  # noqa: F401
    from team_projection import _schedule, CURRENT
    from nba_viz_utils import cached_fetch
    from nba_api.stats.endpoints import LeagueGameLog
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            sch = _schedule(CURRENT)
            sch = sch[sch["gameId"].astype(str).str.startswith("002")]
            want = set(sch.loc[pd.to_datetime(sch["gameDate"]).dt.normalize() == day, "gameId"].astype(str))
            g = cached_fetch(f"stats_final_check_{day:%Y%m%d}", lambda: LeagueGameLog(
                season=CURRENT, season_type_all_star="Regular Season", date_from_nullable=day.strftime("%m/%d/%Y"),
                date_to_nullable=day.strftime("%m/%d/%Y"), timeout=60).get_data_frames()[0], force_refresh=True)
    except Exception as e:
        print(f"⚠️ {now:%H:%M} stats not read ({type(e).__name__}: {e}); trying again next check")
        return False
    g = g.assign(GAME_ID=g["GAME_ID"].astype(str))
    done = set(g.loc[g["WL"].notna() & (pd.to_numeric(g["MIN"], errors="coerce") >= 240), "GAME_ID"])
    behind = sorted(want - done)
    if behind:
        print(f"⏳ {now:%H:%M} NBA.com's stats don't have {len(behind)} game(s) finished yet; waiting")
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="refresh and check, write nothing")
    parser.add_argument("--extras", action="store_true", help="also refresh team tables and monthly splits")
    parser.add_argument("--keep-backups", type=int, default=None, metavar="N",
                        help="delete all but the newest N backups (default: keep every one)")
    parser.add_argument("--day", help="the game night to cover, YYYY-MM-DD (default: tonight after noon, else last night)")
    parser.add_argument("--after-final", type=int, default=None, metavar="MIN",
                        help="run only once every game of the night has been final for MIN minutes; otherwise exit "
                             "quietly (launchd calls this every 15 minutes through the evening)")
    args = parser.parse_args()

    global GAME_DAY
    GAME_DAY = pd.Timestamp(args.day) if args.day else game_night()
    done = LAST_RUN.read_text().strip() if LAST_RUN.exists() else ""
    if not args.day and done == f"{GAME_DAY.date()}":
        if args.after_final is None:
            print(f"\n===== {pd.Timestamp.now():%Y-%m-%d %H:%M} — {GAME_DAY.date()} already covered; nothing to do =====")
        return 0
    if args.after_final is not None and not ready_after_final(args.after_final):
        return 0
    if LOCK.exists():                                   # another run still going (a long one, or one started by hand)
        try:
            os.kill(int(LOCK.read_text().strip()), 0)
            print(f"\n===== {pd.Timestamp.now():%Y-%m-%d %H:%M} — another run is still going; nothing to do =====")
            return 0
        except (ValueError, ProcessLookupError, PermissionError):
            pass                                        # a stale lock from a run that died
    LOCK.write_text(str(os.getpid()))
    for _ in range(FINAL_TRIES):
        try:
            left = games_left(GAME_DAY)
        except Exception as e:
            print(f"⚠️ schedule not read ({type(e).__name__}: {e}); going ahead")
            break
        if not left:
            break
        print(f"⏳ {left} game(s) on {GAME_DAY.date()} not final; checking again in {FINAL_WAIT_MIN} minutes", flush=True)
        time.sleep(FINAL_WAIT_MIN * 60)
    else:
        from health import notify
        notify("Nightly job: games still not final", f"{GAME_DAY.date()}: left for the 4am run")
        return 0

    started = time.time()
    print(f"\n===== {pd.Timestamp.now(tz='America/Los_Angeles'):%Y-%m-%d %H:%M %Z} — "
          f"refreshing {ACTIVE_SEASON} {ACTIVE_SEASON_TYPE} =====")
    before = pd.read_parquet(MASTER).set_index(INDEX_COLS).sort_index()
    after, removed = drop_stale_team_rows(refresh(before.copy()))

    found = problems(before, after, removed)
    if found:
        print("❌ NOT SAVED — the refreshed master failed its checks:")
        for line in found:
            print(f"   - {line}")
        from health import notify
        notify("Nightly job: master NOT saved", "; ".join(found))
        return 1

    was = get_active_slice(before, ACTIVE_SEASON, ACTIVE_SEASON_TYPE)
    now = get_active_slice(after, ACTIVE_SEASON, ACTIVE_SEASON_TYPE)
    changed = not was.sort_index().equals(now.sort_index().reindex(columns=was.columns))
    gp = pd.to_numeric(now["GP"], errors="coerce").max() if "GP" in now.columns and len(now) else float("nan")
    print(f"✅ checks passed: {len(after):,} rows, {after.shape[1]} columns, "
          f"{len(now)} {ACTIVE_SEASON} players, most games played {gp:g}")

    if not changed:
        print("no stat changed since the last run — nothing written")
    elif args.dry_run:
        print("dry run — nothing written")
    else:
        save(after, args.keep_backups)

    if args.extras and not args.dry_run:
        extras()
        LAST_RUN.write_text(f"{GAME_DAY.date()}\n")
        if GAME_DAY.dayofweek == 6:                     # Sunday's games: Monday's email, saved as a draft to read and send
            import subprocess
            r = subprocess.run([sys.executable, str(MASTER.parent.parent / "site" / "digest.py"), "--date",
                                f"{GAME_DAY.date()}", "--draft"], capture_output=True, text=True)
            print((r.stdout.strip().splitlines() or [""])[-1] if r.returncode == 0
                  else f"⚠️ weekly email draft not saved: {(r.stderr.strip().splitlines() or ['?'])[-1]}")
    print(f"done in {time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    try:
        code = main()
        if LOCK.exists() and LOCK.read_text().strip() == str(os.getpid()):
            LOCK.unlink()
        sys.exit(code)
    except Exception as e:                                       # anything unexpected: say so, don't fail silently
        from health import notify
        notify("Nightly job crashed", f"{type(e).__name__}: {e}")
        raise
