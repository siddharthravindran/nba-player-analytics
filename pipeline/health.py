"""Safeguards for the unattended morning job: an alert when something fails, checks on what's about to be published,
and a copy of data/ off this folder.

    notify(title, message)          a macOS notification, also written to logs/alerts.log
    check_snapshot(hist)            (errors, warnings) for today's award snapshot against the day before
    check_standings(standings)      (errors, warnings) for the projected standings
    check_site(site_dir, hist)      warnings: pages disagreeing with each other or the data, stale pages and data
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
BACKUP_SKIP = ["transposed_df_master*", "recompute_parts/", "preview/", ".DS_Store", "*.tmp",
               "pbp/", "win_prob_model.pkl", "wp_stories.pkl", "player_games.parquet", "wiki_transactions/"]   # all downloaded or rebuilt again on demand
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


# ---------------------------------------------------------------- the built site, page against page (Dec 19, 2026)
# What a fan screenshots: the same number reading differently on two pages, a player on two rosters, one page a day
# behind, a stat that quietly stopped updating. Warnings only: holding the publish would leave yesterday's pages up,
# which is wrong in more places. Each check reads the built HTML as text, so it sees what a visitor sees.
NIGHTLY_DATA = ["df_master_current.parquet", "award_history.parquet", "award_absences.parquet", "bbref_injuries.parquet",
                "lineups_current.parquet", "standings_history.parquet", "clutch_daily.parquet", "bbref_mvp_tracker.parquet",
                "ball_screens_def_*.parquet", "ball_screens_off_*.parquet", "inside_the_game/*_regular_season.parquet",
                "matchups/*_regular_season.parquet", "team_*_regular_season.parquet"]
STALE_HOURS = 30             # the nightly run rewrites these; a daytime publish is under a day after it
GP_LAG = 2                   # a stats table whose most games played trails the master's by this many stopped updating
# tables where the most games played should match the master's (pair and clutch tables run lower by nature)
GP_TABLES = {"award_history.parquet": "GP", "lineups_current.parquet": "GP", "coaches.parquet": "G",
             "coaching_excess.parquet": "GAMES", "team_teams_{s_}_regular_season.parquet": "GP",
             "inside_the_game/zone_defense_{s}_regular_season.parquet": "GP"}
# pages show the win chance for Most Improved; the history's plain "Most Improved" is a top-five finish
PAGE_RACE = {"Most Improved": "Most Improved (win)"}


def _text(path):
    import html as H, re
    s = Path(path).read_text(errors="ignore")
    s = re.sub(r"<script.*?</script>|<style.*?</style>|<nav.*?</nav>", "", s, flags=re.S)
    return re.sub(r"\|[\s|]*", "|", H.unescape(re.sub(r"<[^>]+>", "|", s)))


def _pct(x):
    x = x.strip()
    return 0.5 if x == "<1%" else 99.5 if x == ">99%" else float(x.rstrip("%"))


def check_site(site, hist, data=ROOT / "data"):
    import re, sys
    from nba_viz_utils import norm_name
    site, warn = Path(site), []
    pages = [f for f in site.rglob("*.html") if f.name != "about.html"]
    texts = {f: _text(f) for f in pages}

    # 1. every page through the same day
    dates = {f: m.group(1) for f, t in texts.items() if (m := re.search(r"games through (\w{3} \d{1,2})", t, re.I))}
    if dates:
        main = pd.Series(list(dates.values())).mode()[0]
        off = sorted(str(f.relative_to(site)) for f, v in dates.items() if v != main)
        if off:
            warn.append(f"{len(off)} page(s) not through {main}: {', '.join(off[:5])}")

    # 2. award chances on player and team pages against today's saved chances
    today = hist[hist["DATE"] == hist["DATE"].max()]
    truth = {(a, norm_name(p)): c * 100 for a, p, c in zip(today["AWARD"], today["Player"], today["CHANCE"])}
    races = set(today["AWARD"])
    bad = []
    race_re = r"([A-Z][A-Za-z\- ]+?)(?: \(any team\))? ?\|(<1%|>99%|\d+%)"

    def check(who, race, shown, where):
        race = PAGE_RACE.get(race.strip(), race.strip())
        if race not in races:
            return
        want = truth.get((race, norm_name(who)), 0.0)
        if abs(_pct(shown) - want) > 1.01:
            bad.append(f"{who} {race} {shown} on {where}, data {want:.0f}%")

    for f, t in texts.items():
        rel = str(f.relative_to(site))
        if rel.startswith("players/") and "|Award races|" in t:
            who = re.split(r" Stats(?:, Contract)? & Ratings", t)[0].strip("|")
            sec = t.split("|Award races|", 1)[1].split("|MVP|Clutch|")[0][:600]
            for race, shown in re.findall(race_re + r"\|· \d+", sec):
                check(who, race, shown, rel)
        elif "|Award candidates|" in t:
            sec = t.split("|Award candidates|", 1)[1].split("|Roster|")[0]
            for chunk in re.split(r"\|(?=[A-Z][^|]*\|[A-Z][^|]*? ?\|(?:<1%|>99%|\d+%))", "|" + sec.split("|", 1)[1]):
                parts = chunk.strip("|").split("|", 1)
                if len(parts) == 2:
                    for race, shown in re.findall(race_re, parts[1].replace("· ", "")):
                        check(parts[0], race, shown, rel)
    if bad:
        warn.append(f"{len(bad)} award chance(s) off the data: " + "; ".join(bad[:4]))

    # 3. contract value: Contracts page vs player pages
    import html as H
    vals, diff = {}, []
    c = site / "contracts.html"
    if c.exists():
        raw = c.read_text(errors="ignore")
        for row in re.findall(r'role="row" class="trow body[^"]*".*?</div>', raw, flags=re.S):
            name = re.search(r'class="who"[^>]*>(?:<[^>]+>)*([^<]+)', row)
            # the main value only: not the gray "if healthy" line under it (a <br> before it) or the per-year line (Dec 26)
            money = re.findall(r"(?<!<br)>([+−]\$[\d.,]+M)(?:</span>|<span)", H.unescape(row))
            if name and money:
                vals.setdefault(name.group(1).strip(), money[-1])
    for f, t in texts.items():
        if str(f.relative_to(site)).startswith("players/") and (m := re.search(r"\|Contract value\|([+−]\$[\d.,]+M)\|", t)):
            who = re.split(r" Stats(?:, Contract)? & Ratings", t)[0].strip("|")
            if who in vals and vals[who] != m.group(1):
                diff.append(f"{who} {m.group(1)} on his page, {vals[who]} on Contracts")
    if diff:
        warn.append(f"{len(diff)} contract value(s) differ: " + "; ".join(diff[:4]))

    # 4. rosters: nobody on two teams, and each player page's team matches the roster he's on
    on = {}
    for f in pages:
        raw = f.read_text(errors="ignore")
        if f.parent == site and 'aria-label="' in raw and " roster\"" in raw:
            sec = raw.split(" roster\"", 1)[1].split("</section>", 1)[0]
            for slug in set(re.findall(r'href="players/([^"]+)\.html"', sec)):
                on.setdefault(slug, []).append(f.stem)
    two = [f"{k} ({', '.join(v)})" for k, v in on.items() if len(v) > 1]
    if two:
        warn.append(f"{len(two)} player(s) on two rosters: " + "; ".join(two[:4]))
    tag = {}
    for f, t in texts.items():
        if str(f.relative_to(site)).startswith("players/") and (m := re.search(r"\|Players\|· \|([A-Z]{3})\|", t)):
            tag[f.stem] = m.group(1)
    abbr = {}                              # each team page's abbreviation: what most of its roster's pages say
    for slug, tms in on.items():
        if len(tms) == 1 and slug in tag:
            abbr.setdefault(tms[0], []).append(tag[slug])
    team_abbr = {tm: pd.Series(v).mode()[0] for tm, v in abbr.items() if v}
    wrong = [f"{slug} ({tag[slug]} on his page, {tms[0]} roster)" for slug, tms in on.items()
             if len(tms) == 1 and slug in tag and team_abbr.get(tms[0]) not in (None, tag[slug])]
    if wrong:
        warn.append(f"{len(wrong)} player page team(s) differ from the roster: " + "; ".join(wrong[:4]))

    # 4b. Coach of the Year records (homepage) equal each team's record on the Standings page (Muse, Dec 19: the
    # COY table once ran a game behind under the same "games through" date, and Ask would repeat it)
    try:
        from nba_api.stats.static import teams as _teams
        nick = {t["abbreviation"]: t["nickname"] for t in _teams.get_teams()}
        st, home = texts.get(site / "standings.html", ""), texts.get(site / "index.html", "")
        rec = {}
        for name, r in re.findall(r"\|\d+\|([A-Z0-9][A-Za-z0-9 ]+?)\|(?:play-in\|)?(\d+–\d+)\|", st):
            rec.setdefault(name, r)
        coy = home.split("Coach of the Year · voters", 1)[1][:3000] if "Coach of the Year · voters" in home else ""
        stale = [f"{coach} {tm} {r} (Standings {rec[nick[tm]]})"
                 for coach, tm, r in re.findall(r"\|([A-Z][A-Za-z.' -]+)\|([A-Z]{3})\|(\d+–\d+)\|", coy)
                 if tm in nick and nick[tm] in rec and rec[nick[tm]] != r]
        if coy and not rec:
            warn.append("COY check: Standings records not found")
        if stale:
            warn.append(f"{len(stale)} Coach of the Year record(s) differ from Standings: " + "; ".join(stale[:4]))
    except Exception as e:
        warn.append(f"COY check failed ({type(e).__name__})")

    # 5. data the nightly run should have rewritten, by file age and by games played inside it
    try:
        m = pd.read_parquet(data / "df_master_current.parquet", columns=["SEASON", "GP"])
        season = m["SEASON"].max()
        gp = m.loc[m["SEASON"] == season, "GP"].max()
    except Exception as e:
        warn.append(f"master not read for the data checks ({type(e).__name__})")
        return [], warn
    now, old = time.time(), []
    other = lambda name: any(x not in (season, season.replace("-", "_")) for x in re.findall(r"20\d\d[-_]\d\d", name))
    for pat in NIGHTLY_DATA:
        for f in data.glob(pat):
            h = (now - f.stat().st_mtime) / 3600
            if h > STALE_HOURS and not other(f.name):
                old.append(f"{f.relative_to(data)} ({h / 24:.1f} days)")
    if old:
        warn.append(f"{len(old)} data file(s) not updated: " + "; ".join(old[:5]))
    lag = []
    for pat, col in GP_TABLES.items():
        for f in data.glob(pat.format(s=season, s_=season.replace("-", "_"))):
            try:
                x = pd.read_parquet(f)
                x = x[x["DATE"] == x["DATE"].max()] if "DATE" in x else x
                x = x[x["SEASON"] == x["SEASON"].max()] if "SEASON" in x else x
                g = x[col].max()
            except Exception:
                continue
            if pd.notna(g) and g < gp - GP_LAG:
                lag.append(f"{f.relative_to(data)} (most games {g:.0f}, master {gp:.0f})")
    if lag:
        warn.append(f"{len(lag)} stats table(s) behind the master: " + "; ".join(lag[:4]))
    return [], warn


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
