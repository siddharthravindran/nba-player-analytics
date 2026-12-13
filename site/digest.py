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
    then_d = pd.Timestamp(older[-1] if older else upto[0])
    now = sh[sh["DATE"] == now_d].set_index("TEAM")
    then = sh[sh["DATE"] == then_d].set_index("TEAM")
    out = ["## The standings", ""]
    top = now.sort_values("PROJ_W", ascending=False)
    lead = top.iloc[0]
    out.append(f"- **Best projected record:** {team(top.index[0])}, {int(lead['W'])}–{int(lead['L'])} now, projected "
               f"to win {int(lead['PROJ_W'] + 0.5)}.")
    if then_d < now_d:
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


def digest(h, day=None, sh=None):
    days = sorted(h["DATE"].unique())
    day = pd.Timestamp(day) if day else pd.Timestamp(days[-1])
    before = [x for x in days if pd.Timestamp(x) <= day - pd.Timedelta(days=7)]
    week_ago = pd.Timestamp(before[-1] if before else days[0])
    now, then = h[h["DATE"] == day], h[h["DATE"] == week_ago]
    chance = lambda df, a: df[df["AWARD"] == a].set_index("Player")["CHANCE"]

    lines, moves, lead_changes = [], [], []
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
        lines.append(f"- **{label}:** {link(who, coach)} at {pct(c)}{trend}{second}")
        if prev_leader != who:
            lead_changes.append((f"{link(who, coach)} took the {label} lead from {link(prev_leader, coach)}",
                                 f"{show(who)} takes the {label} lead"))
        both = pd.concat([n.rename("now"), t.rename("then")], axis=1).fillna(0.0)
        both["d"] = both["now"] - both["then"]
        for p, r in both[both["d"].abs() >= MOVE_MIN].iterrows():
            moves.append((abs(r["d"]), p, label, r["then"], r["now"], coach))
    for a, label in TEAM_RACES:
        n, t = chance(now, a), chance(then, a)
        both = pd.concat([n.rename("now"), t.rename("then")], axis=1).fillna(0.0)
        both["d"] = both["now"] - both["then"]
        for p, r in both[both["d"].abs() >= 0.15].iterrows():          # make-a-team races swing more; a bigger bar
            moves.append((abs(r["d"]), p, label, r["then"], r["now"], False))
    moves.sort(reverse=True)

    # the subject: a lead change if there was one, else the week's biggest move, else the MVP leader
    if lead_changes:
        subject = lead_changes[0][1]
    elif moves:
        _, p, label, a0, a1, _ = moves[0]
        subject = f"{show(p)} {'jumps' if a1 > a0 else 'slides'} in the {label} race, {pct(a0)} to {pct(a1)}"
    else:
        subject = "A quiet week in the awards race"

    out = [f"# {subject}", "",
           f"*The NBA week, {week_ago:%b} {week_ago.day} to {day:%b} {day.day}: the award races, the standings and the "
           f"trades. Award numbers are our voter model's chances, updated nightly at [nothingbutnumbers.net]({SITE}).*", ""]
    if lead_changes:
        out += ["## New leaders", ""] + [f"- {x}" for x, _ in lead_changes] + [""]
    out += ["## Where every race stands", ""] + lines + [""]
    if moves:
        out += ["## Biggest moves this week", ""]
        picked, seen, per_race = [], set(), {}
        for m in moves:                              # one line per player, at most two per race
            if m[1] in seen or per_race.get(m[2], 0) >= 2:
                continue
            picked.append(m); seen.add(m[1]); per_race[m[2]] = per_race.get(m[2], 0) + 1
        for _, p, label, a0, a1, coach in picked[:6]:
            out.append(f"- {'▲' if a1 > a0 else '▼'} {link(p, coach)}, {label}: {pct(a0)} → {pct(a1)}")
        out.append("")
    out += [f"[See every race, with the chart of how it moved]({SITE}/)", ""]
    out += standings_section(sh, day)
    out += [
            "*You're getting this because you signed up at nothingbutnumbers.net.*"]
    return subject, "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", help="the last day the email covers (default: the latest in the history)")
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


if __name__ == "__main__":
    main()
