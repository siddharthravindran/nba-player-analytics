"""Safeguards for the unattended morning job: an alert when something fails, checks on what's about to be published,
and a copy of data/ off this folder.

    notify(title, message)          a macOS notification, also written to logs/alerts.log
    check_snapshot(hist)            (errors, warnings) for today's award snapshot against the day before
    check_standings(standings)      (errors, warnings) for the projected standings
    backup_to_github()              copy data/ to a private GitHub repo and push it (nightly)
    backup_data()                   copy all of data/ to iCloud Drive (by hand only: macOS blocks background jobs there)

An error holds the publish (the site keeps yesterday's page and you get a notification); a warning is published but
still notifies, since a real game can move a race a lot. Why each check exists is beside it.
"""
import os
import shutil
import subprocess
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ALERTS = ROOT / "logs" / "alerts.log"
BACKUP_TO = Path.home() / "Library" / "Mobile Documents" / "com~apple~CloudDocs" / "nba_data_vis_backup"
BACKUP_REPO = Path.home() / "nba-data-backup"       # a clone of the private repo of the same name
# never backed up there: superseded tables, scratch. The master's dated copies are (from Dec 16, 2026): they're the only
# record of the stats as they stood each day, which past days of the award charts are rebuilt from. About 8MB a night.
BACKUP_SKIP = ["transposed_df_master*", "recompute_parts/", "preview/", ".DS_Store", "*.tmp"]
# big tables that can be downloaded again: a new copy only every BACKUP_SLOW_DAYS, since git keeps every version
BACKUP_SLOW = ["df_master_current.parquet", "bbref_advanced.parquet", "matchups/*.parquet", "inside_the_game/*.parquet"]
BACKUP_SLOW_DAYS = 30

# what each race's chances add up to: winner races to 1, team races to their spots (5 a team)
RACE_SUMS = {"MVP": 1, "Defensive Player of the Year": 1, "Rookie of the Year": 1, "Most Improved (win)": 1,
             "Sixth Man of the Year": 1, "Clutch Player of the Year": 1, "Coach of the Year": 1,
             "All-NBA": 15, "All-Defensive": 10, "All-Rookie": 10}
SUM_TOL = 0.03               # per spot: simulated races land within a hair of the exact total
ALLSTAR_RANGE = (16, 28)     # All-Star isn't simulated to exactly 24: Dec 2026 ran about 21
SWING_WARN = 0.30            # one day's move this big is rare; a 51-point game moved MVP 13 points (Nov 21, 2026)
WINS_TOTAL = (1215, 1245)    # 30 teams x 41: every game has a winner


def notify(title, message):
    """A macOS notification (works from launchd: the agent runs in your session), and a line in logs/alerts.log."""
    ALERTS.parent.mkdir(exist_ok=True)
    stamp = pd.Timestamp.now(tz="America/Los_Angeles").strftime("%Y-%m-%d %H:%M")
    with open(ALERTS, "a") as f:
        f.write(f"{stamp}  {title}: {message}\n")
    esc = lambda s: s.replace("\\", "\\\\").replace('"', '\\"')[:240]
    try:
        subprocess.run(["osascript", "-e", f'display notification "{esc(message)}" with title "{esc(title)}" sound name "Basso"'],
                       timeout=10, capture_output=True)
    except Exception:
        pass
    print(f"🔔 {title}: {message}")


def check_snapshot(hist):
    """Today's snapshot (the newest date in the history) against the day before."""
    errors, warnings = [], []
    days = sorted(hist["DATE"].unique())
    today = hist[hist["DATE"] == days[-1]]
    if days[-1] < pd.Timestamp.today().normalize() - pd.Timedelta(days=1):
        errors.append(f"newest snapshot is {pd.Timestamp(days[-1]):%b %-d}, not today")
    if today["CHANCE"].isna().any():
        errors.append(f"{int(today['CHANCE'].isna().sum())} blank chances")
    if ((today["CHANCE"] < 0) | (today["CHANCE"] > 1.0001)).any():
        errors.append("chances outside 0-100%")
    for race, total in RACE_SUMS.items():
        r = today[today["AWARD"] == race]
        if r.empty:
            errors.append(f"{race} missing")
        elif abs(r["CHANCE"].sum() - total) > SUM_TOL * total:
            errors.append(f"{race} chances add to {r['CHANCE'].sum():.2f}, not {total}")
    star = today.loc[today["AWARD"] == "All-Star", "CHANCE"].sum()
    if not ALLSTAR_RANGE[0] <= star <= ALLSTAR_RANGE[1]:
        errors.append(f"All-Star chances add to {star:.1f} (expected {ALLSTAR_RANGE[0]}-{ALLSTAR_RANGE[1]})")
    if len(days) > 1:
        prev = hist[hist["DATE"] == days[-2]]
        races = list(RACE_SUMS) + ["All-Star"]
        w = (today[today["AWARD"].isin(races)].set_index(["AWARD", "Player"])["CHANCE"]
             .sub(prev[prev["AWARD"].isin(races)].set_index(["AWARD", "Player"])["CHANCE"], fill_value=0.0))
        for (race, player), d in w[w.abs() >= SWING_WARN].items():
            warnings.append(f"{player} {race} {'+' if d > 0 else '−'}{abs(d):.0%} in a day")
    return errors, warnings


def check_standings(st):
    errors, warnings = [], []
    if st is None or len(st) != 30:
        errors.append(f"standings have {0 if st is None else len(st)} teams, not 30")
        return errors, warnings
    w = st["PROJ_W"].sum()
    if not WINS_TOTAL[0] <= w <= WINS_TOTAL[1]:
        errors.append(f"projected wins add to {w:.0f}, not about 1230")
    if st["PROJ_W"].isna().any() or ((st["PLAYOFFS"] < 0) | (st["PLAYOFFS"] > 1)).any():
        errors.append("blank or impossible projections")
    if (st["PROJ_W"] < st["W"] - 0.01).any() or (st["PROJ_W"] > 82 - st["L"] + 0.01).any():
        errors.append("a projection outside what the team can still finish")
    return errors, warnings


def backup_data():
    """Copy data/ to iCloud Drive. rsync only copies what changed, and deletes nothing at the other end, so a file lost
    here is still there."""
    dest = BACKUP_TO / "data"
    dest.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["rsync", "-a", "--exclude", "recompute_parts/", f"{ROOT / 'data'}/", f"{dest}/"],
                       capture_output=True, text=True, timeout=1800)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip()[:300] or f"rsync exit {r.returncode}")
    print(f"☁️ data/ copied to {dest}")


def backup_to_github():
    """Copy data/ to the private backup repo and push. Deletes nothing there, so a file lost here is still there; every
    night's version of a changed file stays in the history."""
    if not (BACKUP_REPO / ".git").exists():
        raise RuntimeError(f"no clone of the backup repo at {BACKUP_REPO}")
    src, dest = ROOT / "data", BACKUP_REPO / "data"
    dest.mkdir(exist_ok=True)
    excludes = [x for p in BACKUP_SKIP + [f"/{p}" for p in BACKUP_SLOW] for x in ("--exclude", p)]
    run = lambda cmd, timeout=300: subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                                                  env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})

    def must(cmd, timeout=300):
        r = run(cmd, timeout)
        if r.returncode != 0:
            raise RuntimeError(r.stderr.strip()[:300] or f"{cmd[0]} exit {r.returncode}")
        return r.stdout

    must(["rsync", "-a"] + excludes + [f"{src}/", f"{dest}/"])
    for pattern in BACKUP_SLOW:
        for f in src.glob(pattern):
            to = dest / f.relative_to(src)
            # copy2 keeps the file's own date, so this compares when each version was made
            if not to.exists() or f.stat().st_mtime - to.stat().st_mtime > BACKUP_SLOW_DAYS * 86400:
                to.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, to)
    git = ["git", "-C", str(BACKUP_REPO)]
    must(git + ["add", "-A", "data"])
    changed = must(git + ["diff", "--cached", "--name-only"]).splitlines()
    if changed:
        must(git + ["commit", "-q", "-m", f"data: {time.strftime('%Y-%m-%d %H:%M')}"])
    must(git + ["-c", "credential.helper=", "-c", "credential.helper=!gh auth git-credential",
                "push", "-q", "origin", "main"], timeout=1200)        # also sends a commit an earlier push missed
    print(f"🔒 data/ backed up to GitHub ({len(changed)} files changed)")
