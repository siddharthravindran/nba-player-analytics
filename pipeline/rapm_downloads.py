"""Background downloads for our RAPM, one after the other:

  1. Quarter-start lineups NBA.com's play-by-play leaves out (data/rapm/skipped_<season>.parquet,
     from pipeline/rapm_stints.py): a box score for just the opening stretch of that quarter,
     before anyone subs, lists the five who started it. Saved to data/rapm/period_starters_<season>.parquet.
  2. Older seasons of play-by-play, 2021-22 back to 2015-16, newest first.

    python3 pipeline/rapm_downloads.py

Same source and code as pipeline/pbp_backfill.py, with three guards so it never gets in
the way of the site:
  - waits while stats.nba.com isn't answering (one light check every 30 minutes; was 10 until Dec 23). The first start
    skips that check when last night's nightly finished cleanly within 30 hours (nightly_ok; Dec 29)
  - pauses 5pm-2am Pacific, the nightly update's window, and whenever the nightly is running
  - after 3 failed games in a row, goes back to waiting instead of retrying
Safe to stop and rerun: games already saved are skipped.
"""
import datetime as dt
import re
import subprocess
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / x) for x in ("", "awards", "pipeline", "ratings", "salary", "site", "team")]
import pandas as pd  # noqa: E402
import requests  # noqa: E402

import pbp_backfill as P  # noqa: E402

SEASONS = ["2021-22", "2020-21", "2019-20", "2018-19", "2017-18", "2016-17", "2015-16"]
# health check with a normal stats page, never play-by-play (user's rule)
PROBE = "https://stats.nba.com/stats/leaguestandingsv3?LeagueID=00&Season=2025-26&SeasonType=Regular%20Season"
HEAD = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.nba.com/", "Origin": "https://www.nba.com"}


def log(msg):
    print(f"{dt.datetime.now():%b %d %H:%M} {msg}", flush=True)


def nightly_running():
    out = subprocess.run(["ps", "-axo", "command"], capture_output=True, text=True).stdout
    return "pipeline/update_master" in out or "build_awards.py --publish" in out


def quiet_hours():
    h = dt.datetime.now().hour
    return h >= 17 or h < 2


def up():
    """One normal stats request (a day's league game log, never play-by-play), through nba_api like the nightly and the downloads
    themselves. Dec 28: the bare requests.get with three headers timed out (and on Dec 23 all day) while nba_api calls
    worked; stats.nba.com lets thin-header requests hang."""
    try:
        # Dec 29: standings with a 30 s wait timed out twice; this is the request the nightly's final check makes every
        # night (one day's league game log, team rows), with the nightly's longest wait
        from nba_api.stats.endpoints import LeagueGameLog
        day = (dt.date.today() - dt.timedelta(days=1)).strftime("%m/%d/%Y")
        LeagueGameLog(season="2026-27", season_type_all_star="Regular Season", date_from_nullable=day, date_to_nullable=day,
                      timeout=180).get_data_frames()
        return True
    except Exception:
        return False


NIGHTLY_LOG = ROOT / "logs" / "update_master.log"
_FIRST = [True]


def nightly_ok(hours=30):
    """True when the last nightly (logs/update_master.log) started within `hours` and finished with its checks passed:
    its NBA.com requests just went through. Dec 29: the separate one-request check hung three times (Dec 28, Dec 29
    morning and 1:18pm) while the nightly's and a rebuild's requests worked, so a fresh nightly stands in for it."""
    try:
        lines = NIGHTLY_LOG.read_text(errors="ignore").splitlines()
    except OSError:
        return False
    start = max((i for i, l in enumerate(lines) if l.startswith("===== ")), default=None)
    if start is None:
        return False
    m = re.match(r"===== (\d{4}-\d{2}-\d{2} \d{2}:\d{2})", lines[start])
    if not m or (dt.datetime.now() - dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M")).total_seconds() > hours * 3600:
        return False
    rest = lines[start:]
    return any(l.startswith("✅ checks passed") for l in rest) and any(l.startswith("done in") for l in rest)


def gate():
    said = None
    while True:
        if quiet_hours() or nightly_running():
            if said != "night":
                log("pausing for the nightly update window")
                said = "night"
            time.sleep(1800)
            continue
        ok, why = P.nba_throttle.bulk_ok()
        if not ok:
            if said != "backoff":
                log(f"waiting: {why}")
                said = "backoff"
            time.sleep(1800)
            continue
        if _FIRST[0] and nightly_ok():
            # first start after a good nightly: skip the separate check (after any failure, the check is used again)
            _FIRST[0] = False
            log("last night's nightly finished cleanly; starting without the separate check")
            return
        _FIRST[0] = False
        if not up():
            if said != "down":
                log("stats.nba.com not answering; checking again every 30 minutes")
                said = "down"
            time.sleep(1800)
            continue
        if said:
            log("resuming")
        return


RAPM = ROOT / "data" / "rapm"


def _clock(c):
    m = re.match(r"PT(\d+)M([\d.]+)S", c or "")
    return int(m.group(1)) * 60 + float(m.group(2)) if m else None


def window(pbp, per):
    """(start, end) in tenths of a second from tip-off: the quarter's start up to its first substitution."""
    length = 720 if per <= 4 else 300
    start = (per - 1) * 7200 if per <= 4 else 28800 + (per - 5) * 3000
    g = pbp[(pbp.period == per) & (pbp.actionType == "Substitution")]
    elapsed = [length - _clock(c) for c in g.clock if _clock(c) is not None]
    elapsed = [e for e in elapsed if e > 1]
    end = start + int(round((min(elapsed) if elapsed else length) * 10))
    return start + 1, max(end, start + 20)


def starters(gid, per, pbp):
    from nba_api.stats.endpoints import boxscoretraditionalv3 as B
    a, b = window(pbp, per)
    for k in range(2):
        try:
            x = B.BoxScoreTraditionalV3(game_id=gid, start_period=0, end_period=0, range_type=2,
                                        start_range=a, end_range=b, timeout=30).get_data_frames()[0]
            break
        except Exception as e:
            log(f"   {gid} Q{per}: {type(e).__name__}")
            time.sleep(5 * (k + 1))
    else:
        return None
    x = x[x["minutes"].astype(str).str.strip().replace({"": "0:00", "None": "0:00"}).ne("0:00")]
    x = x[x["minutes"].astype(str).str.match(r"^0*[0-9]+:[0-9]{2}$") & ~x["minutes"].astype(str).isin(["0:00", "00:00"])]
    out = {t: sorted(int(p) for p in g.personId) for t, g in x.groupby("teamTricode")}
    return out if len(out) == 2 and all(len(v) == 5 for v in out.values()) else None


def self_check(season):
    """Three quarters where the play-by-play already gives the five: the box score must agree."""
    import rapm_stints as S
    poss = pd.read_parquet(RAPM / f"possessions_{season}.parquet")
    first = poss.groupby(["game", "period"]).head(1).sample(3, random_state=1)
    for r in first.itertuples(index=False):
        pbp = pd.read_parquet(P.OUT / season / f"{r.game}.parquet")
        got = starters(r.game, int(r.period), pbp)
        mine = sorted(int(getattr(r, f"off{i}")) for i in range(5))
        if not got or mine not in got.values():
            log(f"self-check failed on {r.game} Q{r.period}: box score {got}, play-by-play {mine}")
            return False
        time.sleep(1.5)
    log(f"self-check passed ({season})")
    return True


def fill_starters():
    seasons = sorted(p.stem.replace("skipped_", "") for p in RAPM.glob("skipped_*.parquet"))
    if not seasons:
        return
    gate()
    if not self_check(seasons[-2] if len(seasons) > 1 else seasons[0]):
        log("skipping quarter lineups; play-by-play download continues")
        return
    for season in seasons:
        sk = pd.read_parquet(RAPM / f"skipped_{season}.parquet")
        sk = sk[sk.why == "start"].drop_duplicates(["game", "period"])
        f = RAPM / f"period_starters_{season}.parquet"
        have = pd.read_parquet(f) if f.exists() else pd.DataFrame(columns=["game", "period", "team", "p0", "p1", "p2", "p3", "p4"])
        done = set(zip(have.game, have.period))
        todo = [(g, p) for g, p in zip(sk.game, sk.period) if (g, p) not in done]
        log(f"{season}: {len(todo)} quarters to fill")
        rows, fails = [], 0
        for i, (gid, per) in enumerate(todo, 1):
            if quiet_hours() or nightly_running() or fails >= 3:
                gate()
                fails = 0
            got = starters(gid, int(per), pd.read_parquet(P.OUT / season / f"{gid}.parquet"))
            if got is None:
                fails += 1
            else:
                fails = 0
                rows += [(gid, int(per), t, *v) for t, v in got.items()]
            if i % 100 == 0 or i == len(todo):
                have = pd.concat([have, pd.DataFrame(rows, columns=have.columns)], ignore_index=True)
                have.to_parquet(f, index=False)
                rows = []
                log(f"   {season}: {i}/{len(todo)}")
            time.sleep(1.0)
    log("quarter lineups done; rebuild with pipeline/rapm_stints.py")


_fetch = P.fetch_game
_fails = [0]


def fetch_game(gid, tries=2):
    gate() if _fails[0] >= 3 or quiet_hours() or nightly_running() else None
    try:
        d = _fetch(gid, tries=tries)
    except P.nba_throttle.NBABlocked as e:     # back-off: wait it out (gate checks every 30 min), then one more try
        log(f"back-off: {e}")
        gate()
        d = _fetch(gid, tries=tries)
    _fails[0] = 0 if d is not None else _fails[0] + 1
    return d


P.fetch_game = fetch_game

if __name__ == "__main__":
    fill_starters()
    gate()
    for s in (sys.argv[1:] or SEASONS):
        failed = P.backfill(s)
        if failed:                       # one more pass for games that failed during a hiccup
            _fails[0] = 3
            P.backfill(s)
    log("all seasons done")
