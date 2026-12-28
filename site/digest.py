"""The weekly email: how the award races, the standings projection and rosters moved over the last seven days, as
Markdown for Buttondown.

    python3 site/digest.py                 # writes data/digest_<date>.md and prints it
    python3 site/digest.py --date 2026-12-11

Nothing is sent from here; the file is pasted into (or later uploaded to) Buttondown as a draft.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import player_pages as PP  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SITE = "https://nothingbutnumbers.net"
# the races the email covers, in this order: (history AWARD, name in the email)
RACES = [("MVP", "MVP"), ("Defensive Player of the Year", "Defensive Player of the Year"),
         ("Rookie of the Year", "Rookie of the Year"), ("Most Improved (win)", "Most Improved"),
         ("Sixth Man of the Year", "Sixth Man"), ("Clutch Player of the Year", "Clutch Player"),
         ("Coach of the Year", "Coach of the Year")]
TEAM_RACES = [("All-NBA", "All-NBA"), ("All-Defensive", "All-Defensive"), ("All-Star", "All-Star")]
ACCENTS = {"Luka Doncic": "Luka Dončić", "Nikola Jokic": "Nikola Jokić", "Alperen Sengun": "Alperen Şengün"}
MOVE_MIN = 0.05                    # a weekly move smaller than 5 points isn't news
WINS_MIN = 1.5                     # nor a projection that moved less than a win and a half
_TEAMS = {}


def team(abbr, link_it=True):
    """'the Lakers', linked to the team page."""
    if not _TEAMS:
        from nba_api.stats.static import teams as T
        _TEAMS.update({t["abbreviation"]: t["nickname"] for t in T.get_teams()})
    n = _TEAMS.get(abbr, abbr)
    return f"the [{n}]({SITE}/{n.lower().replace(' ', '-')}.html)" if link_it else n


def standings_section(sh, day):
    """The week in the standings projection and on the trade wire: [markdown lines], or [] with no history."""
    if sh is None or sh.empty:
        return []
    days = sorted(sh["DATE"].unique())
    upto = [x for x in days if pd.Timestamp(x) <= day]
    if not upto:
        return []
    now_d = pd.Timestamp(upto[-1])
    older = [x for x in upto if pd.Timestamp(x) <= now_d - pd.Timedelta(days=7)]
    then_d = pd.Timestamp(older[-1]) if older else None          # no week of snapshots yet: no weekly moves
    now = sh[sh["DATE"] == now_d].set_index("TEAM")
    then = sh[sh["DATE"] == then_d].set_index("TEAM") if then_d is not None else None
    out = ["## The standings", ""]
    top = now.sort_values("PROJ_W", ascending=False)
    lead = top.iloc[0]
    out.append(f"- **Best projected record:** {team(top.index[0])}, {int(lead['W'])}–{int(lead['L'])} now, projected "
               f"to win {int(lead['PROJ_W'] + 0.5)}.")
    if then_d is not None:
        both = now[["PROJ_W", "PLAYOFFS", "W", "L"]].join(then[["PROJ_W", "PLAYOFFS", "W", "L"]], rsuffix="_0", how="inner")
        both["d"] = both["PROJ_W"] - both["PROJ_W_0"]
        movers = both[both["d"].abs() >= WINS_MIN].sort_values("d", key=abs, ascending=False).head(4)
        for t, r in movers.iterrows():
            gw, gl = int(r["W"] - r["W_0"]), int(r["L"] - r["L_0"])
            po = (f"; playoff chances {pct(r['PLAYOFFS_0'])} → {pct(r['PLAYOFFS'])}"
                  if abs(r["PLAYOFFS"] - r["PLAYOFFS_0"]) >= 0.10 else "")
            out.append(f"- {'▲' if r['d'] > 0 else '▼'} {team(t)[0].upper() + team(t)[1:]} went {gw}–{gl} and now project to "
                       f"{int(r['PROJ_W'] + 0.5)} wins, {'up' if r['d'] > 0 else 'down'} {abs(r['d']):.1f}{po}.")
        if movers.empty:
            out.append("- No team's projection moved by more than a win and a half.")
        # trades and signings since last week: players whose team changed in the projection's moves list
        new = json.loads(now["MOVES"].iloc[0] or "{}")
        old = json.loads(then["MOVES"].iloc[0] or "{}")
        moved = {p: t for p, t in new.items() if old.get(p) != t}
        if moved:
            out += ["", "## Roster moves", ""]
            out += [f"- {link(p)} to {team(t)}" for p, t in sorted(moved.items(), key=lambda x: (x[1], x[0]))]
    out += ["", f"[Every team's projection]({SITE}/standings.html)", ""]
    return out


def show(n):
    return ACCENTS.get(n, n)


def pct(c):
    return "under 1%" if 0 < c < 0.005 else f"{round(c * 100)}%"


def link(name, coach=False):
    """A player's name linked to his page; coaches have no page."""
    return show(name) if coach else f"[{show(name)}]({SITE}/{PP.page_path(show(name))})"


DEF_RACES = {"Defensive Player of the Year", "All-Defensive"}


def week_lines(lo, hi):
    """{player: {"g": games, "line": "28.3 pts, 9.0 reb, 7.7 ast", "dline": "...", "wl": "3–1"}} for games played
    from lo through hi (game nights; a snapshot dated D holds night D's games). {} if the fetch fails."""
    sys.path.insert(0, str(ROOT / "pipeline"))
    try:
        import nba_viz_utils  # noqa: F401  (stats.nba.com headers)
        from nba_api.stats.endpoints import leaguegamelog
        g = leaguegamelog.LeagueGameLog(season="2026-27", player_or_team_abbreviation="P",
                                        date_from_nullable=f"{lo:%m/%d/%Y}", date_to_nullable=f"{hi:%m/%d/%Y}",
                                        timeout=60).get_data_frames()[0]
    except Exception:
        return {}
    out = {"_teams": {}}
    for abbr, x in g.drop_duplicates(["TEAM_ABBREVIATION", "GAME_ID"]).groupby("TEAM_ABBREVIATION"):   # for coaches
        w = int((x["WL"] == "W").sum())
        out["_teams"][abbr] = f"{w}–{len(x) - w}"
    for n, x in g.groupby("PLAYER_NAME"):
        k = len(x)
        m = x[["PTS", "REB", "AST", "STL", "BLK", "DREB"]].mean()
        w = int((x["WL"] == "W").sum())
        out[n] = dict(g=k, wl=f"{w}–{k - w}",
                      line=f"{m.PTS:.1f} pts, {m.REB:.1f} reb, {m.AST:.1f} ast",
                      dline=f"{m.STL:.1f} stl, {m.BLK:.1f} blk, {m.DREB:.1f} def reb")
    return out


def injured(day):
    """{player: games he's expected to miss} from the injury report saved for that day."""
    p = ROOT / "data" / "award_absences.parquet"
    if not p.exists():
        return {}
    a = pd.read_parquet(p)
    a = a[pd.to_datetime(a["DATE"]) == pd.Timestamp(day)]
    return {n: int(g) for n, g in zip(a["Player"], a["GAMES"])}


def reason(name, race, lines, out, team_abbr=None):
    """Why a player's chances moved this week, in a few words. A coach: his team's record that week (Dec 28: "Tuomas
    Iisalo ... Didn't play this week")."""
    if race == "Coach of the Year":
        wl = lines.get("_teams", {}).get(team_abbr) if team_abbr else None
        return f"the {team(team_abbr, False)} went {wl} this week" if wl else "his team didn't play this week"
    x = lines.get(name)
    if name in out:
        tail = f"; played {x['g']} this week" if x else ""
        return f"out {out[name]} more game{'s' if out[name] != 1 else ''}, per the injury report{tail}"
    if not x:
        return "didn't play this week"
    games = f"{x['g']} game{'s' if x['g'] != 1 else ''}"
    return f"{games}: {x['dline'] if race in DEF_RACES else x['line']} a game; his team went {x['wl']}"


def cap(t):
    return t[:1].upper() + t[1:]


BIG_RACES = {"MVP", "Defensive Player of the Year", "Rookie of the Year"}


def digest(h, day=None, sh=None):
    """(subject, markdown) for the week ending on game night `day` (default: the latest in the history)."""
    days = sorted(h["DATE"].unique())
    day = pd.Timestamp(day) if day else pd.Timestamp(days[-1])
    before = [x for x in days if pd.Timestamp(x) <= day - pd.Timedelta(days=7)]
    week_ago = pd.Timestamp(before[-1] if before else days[0])
    now, then = h[h["DATE"] == day], h[h["DATE"] == week_ago]
    chance = lambda df, a: df[df["AWARD"] == a].set_index("Player")["CHANCE"]
    lines = week_lines(week_ago + pd.Timedelta(days=1), day)
    out = injured(day)

    teams = {(a, p): t for a, p, t in zip(now["AWARD"], now["Player"], now["TEAM"])} if "TEAM" in now else {}
    stand, moves, leads = [], [], []
    mvp = None
    for a, label in RACES:
        n, t = chance(now, a), chance(then, a)
        if n.empty:
            continue
        top = n.sort_values(ascending=False)
        who, c = top.index[0], top.iloc[0]
        was = t.get(who, 0.0)
        prev_leader = t.sort_values(ascending=False).index[0] if not t.empty else who
        coach = a == "Coach of the Year"
        delta = c - was
        trend = f" ({'+' if delta >= 0 else '−'}{abs(round(delta * 100))} this week)" if abs(delta) >= 0.01 else " (no change this week)"
        second = f"; {link(top.index[1], coach)} next at {pct(top.iloc[1])}" if len(top) > 1 else ""
        stand.append(f"- **{label}:** {link(who, coach)} at {pct(c)}{trend}{second}")
        if a == "MVP":
            mvp = (who, c, delta)
        if prev_leader != who:
            leads.append(dict(race=a, label=label, who=who, was=prev_leader, c=c, coach=coach))
        both = pd.concat([n.rename("now"), t.rename("then")], axis=1).fillna(0.0)
        both["d"] = both["now"] - both["then"]
        for p, r in both[both["d"].abs() >= MOVE_MIN].iterrows():
            moves.append(dict(size=abs(r["d"]), who=p, race=a, label=label, a0=r["then"], a1=r["now"], coach=coach,
                              team=teams.get((a, p))))
    for a, label in TEAM_RACES:
        n, t = chance(now, a), chance(then, a)
        both = pd.concat([n.rename("now"), t.rename("then")], axis=1).fillna(0.0)
        both["d"] = both["now"] - both["then"]
        for p, r in both[both["d"].abs() >= 0.15].iterrows():          # make-a-team races swing more; a bigger bar
            moves.append(dict(size=abs(r["d"]), who=p, race=a, label=label, a0=r["then"], a1=r["now"], coach=False))
    moves.sort(key=lambda m: -m["size"])
    picked, seen, per_race = [], set(), {}
    for m in moves:                                  # one line per player, at most two per race
        if m["who"] in seen or per_race.get(m["race"], 0) >= 2:
            continue
        picked.append(m); seen.add(m["who"]); per_race[m["race"]] = per_race.get(m["race"], 0) + 1
    picked = picked[:6]

    # the subject: a new leader in a big race, else the week's biggest swing, else another new leader, else MVP
    def swing(m):
        hurt = m["who"] in out and m["a1"] < m["a0"]
        if hurt:
            return f"{show(m['who'])}'s injury drops his {m['label']} chances to {pct(m['a1'])}"
        return f"{show(m['who'])} {'jumps' if m['a1'] > m['a0'] else 'slides'} to {pct(m['a1'])} in the {m['label']} race"
    big_lead = next((x for x in leads if x["race"] in BIG_RACES), None)
    if big_lead:
        subject = f"{show(big_lead['who'])} takes the {big_lead['label']} lead"
    elif picked and picked[0]["size"] >= 0.20:
        subject = swing(picked[0])
    elif leads:
        subject = f"{show(leads[0]['who'])} takes the {leads[0]['label']} lead"
    elif picked:
        subject = swing(picked[0])
    else:
        subject = "A quiet week in the award races"

    # two lines of intro: the MVP race, then the week's biggest story
    intro = []
    if mvp:
        w, c, dl = mvp
        verb = "rose" if dl >= 0.01 else "slipped" if dl <= -0.01 else "held"
        intro.append(f"{show(w)}'s MVP chances {verb} {'to' if verb != 'held' else 'at'} {pct(c)} this week.")
    if picked:
        m = picked[0]
        r = reason(m["who"], m["race"], lines, out, m.get("team"))
        intro.append(f"The biggest swing: {show(m['who'])} in the {m['label']} race, {pct(m['a0'])} to {pct(m['a1'])}. "
                     + (f"{cap(r)}." if m["race"] == "Coach of the Year" else f"He's {r}." if r.startswith("out")
                        else f"He {r}." if r.startswith("didn't") else f"He played {r}."))

    md = [f"# {subject}", "", " ".join(intro), "",
          f"*Games {week_ago + pd.Timedelta(days=1):%b} {(week_ago + pd.Timedelta(days=1)).day} to {day:%b} {day.day}. "
          f"Award numbers are our voter model's chances of winning, updated nightly at "
          f"[nothingbutnumbers.net]({SITE}).*", ""]
    if leads:
        md += ["## New leaders", ""] + [f"- {link(x['who'], x['coach'])} took the {x['label']} lead from "
                                        f"{link(x['was'], x['coach'])}" for x in leads] + [""]
    if picked:
        md += ["## Biggest moves this week", ""]
        md += [f"- {'▲' if m['a1'] > m['a0'] else '▼'} {link(m['who'], m['coach'])}, {m['label']}: "
               f"{pct(m['a0'])} → {pct(m['a1'])}. {cap(reason(m['who'], m['race'], lines, out, m.get('team')))}." for m in picked]
        md.append("")
    md += ["## Where every race stands", ""] + stand + ["", f"[Every race, with the chart of how it moved]({SITE}/)", ""]
    md += standings_section(sh, day)
    md += ["---", "",
           "That's the week. Reply if you think the numbers have someone wrong; every reply gets read.", "",
           "*Nothing But Numbers. You're getting this because you signed up at nothingbutnumbers.net.*"]
    return subject, "\n".join(md) + "\n"


KEYCHAIN_ITEM = "nothingbutnumbers-buttondown"     # the API key lives in the macOS keychain, never in the repo
API = "https://api.buttondown.com/v1/emails"


BG, INK, DIM, LINK = "#0C0D10", "#EEF0F3", "#A3A8B2", "#6EA8FF"
# Buttondown's Markdown editor leaves the HTML alone; its visual ("fancy") editor strips the text colors when the draft
# is opened (Dec 28: black text on the dark box)
EDITOR = "<!-- buttondown-editor-mode: plaintext -->"


def dark_html(text):
    """The issue as HTML on the site's dark background (user, Dec 28). Buttondown's custom CSS needs a paid plan, and its
    visual editor strips colors from paragraphs, links and list items when a draft is opened, but keeps them on table
    cells (Dec 28: the box stayed dark, the text went black). So each paragraph, heading and list line is its own cell,
    colors written on the cell; links take the accent color set in Buttondown (#6EA8FF)."""
    import re
    import markdown
    h = markdown.markdown(text, extensions=["sane_lists"])
    font = "font-family: -apple-system, Segoe UI, Helvetica, Arial, sans-serif; line-height: 1.55"
    cell = {"p": f"color: {INK}; font-size: 16px; padding: 0 0 14px",
            "h2": f"color: {INK}; font-size: 20px; font-weight: 700; padding: 18px 0 10px",
            "li": f"color: {INK}; font-size: 16px; padding: 0 0 10px"}
    rows = []
    for tag, inner in re.findall(r"<(p|h2|li)>(.*?)</\1>", h, flags=re.S):
        inner = inner.strip()
        if tag == "p" and inner.startswith("<em>") and inner.endswith("</em>"):    # the small print under the lead
            inner, style = inner[4:-5], f"color: {DIM}; font-size: 14px; font-style: italic; padding: 0 0 14px"
        else:
            style = cell[tag]
        inner = re.sub(r"<strong>", f'<strong style="color: {INK}">', inner)
        rows.append(f'<tr><td style="{style}; {font}">{inner}</td></tr>')
    return (f'<table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0" bgcolor="{BG}" '
            f'style="background: {BG}; border-radius: 10px"><tr><td style="padding: 24px 22px">'
            f'<table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0">{"".join(rows)}</table>'
            f'</td></tr></table>')


def save_draft(subject, body):
    """Save the issue in Buttondown as an unsent draft; returns its id. Buttondown's default for a new email is
    "about_to_send" (it sends), so the status is always given and the reply is checked."""
    import subprocess
    import requests
    key = subprocess.run(["security", "find-generic-password", "-s", KEYCHAIN_ITEM, "-w"],
                         capture_output=True, text=True).stdout.strip()
    if not key:
        raise RuntimeError(f"no Buttondown API key in the keychain (item '{KEYCHAIN_ITEM}')")
    text = body.split("\n", 2)[2] if body.startswith("# ") else body      # Buttondown shows the subject itself
    r = requests.post(API, json={"subject": subject, "body": text, "status": "draft"},   # plain (user, Dec 28: back to the original look)
                      headers={"Authorization": f"Token {key}", "X-API-Version": "2026-11-10"}, timeout=60)
    if r.status_code not in (200, 201):
        raise RuntimeError(f"Buttondown said {r.status_code}: {r.text[:300]}")
    e = r.json()
    if e.get("status") != "draft":
        raise RuntimeError(f"Buttondown saved it with status {e.get('status')!r}, not a draft. Check Buttondown now.")
    return e.get("id")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", help="the last day the email covers (default: the latest in the history)")
    ap.add_argument("--draft", action="store_true", help="also save it in Buttondown as an unsent draft")
    args = ap.parse_args()
    h = pd.read_parquet(ROOT / "data" / "award_history.parquet")
    h["DATE"] = pd.to_datetime(h["DATE"])
    sp = ROOT / "data" / "standings_history.parquet"
    sh = pd.read_parquet(sp) if sp.exists() else None
    if sh is not None:
        sh["DATE"] = pd.to_datetime(sh["DATE"])
    subject, body = digest(h, args.date, sh)
    day = args.date or f"{h['DATE'].max():%Y-%m-%d}"
    path = ROOT / "data" / f"digest_{day}.md"
    path.write_text(body)
    print(f"subject: {subject}\nwrote {path}\n\n{body}")
    if args.draft:
        print(f"📨 saved in Buttondown as a draft ({save_draft(subject, body)}); read it there and press send")


if __name__ == "__main__":
    main()
