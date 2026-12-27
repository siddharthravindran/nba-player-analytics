"""The standings page's "How our projections are doing": the weekly copies frozen in data/frozen/<date>/ (team/frozen.py),
graded against the games played since. Nothing in a copy is edited after it's saved, so this is the honest check.

For each team in a copy: what we expected over the rest of its season (projected wins minus wins so far, over games
left) against how it has actually done since. Two plain guesses are graded the same way: its record at the time,
and .500 for everyone. Errors are in wins over the games each team has played since, so a team with more games
counts for more."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "data" / "frozen"
MIN_GAMES = 8          # a copy is graded once the average team has played this many games since it was saved


def copies():
    """[(meta, win_totals)] oldest first."""
    out = []
    for d in sorted(p for p in FROZEN.glob("*") if (p / "win_totals.csv").exists() and (p / "meta.json").exists()):
        out.append((json.loads((d / "meta.json").read_text()), pd.read_csv(d / "win_totals.csv")))
    return out


def grade(meta, wt, games):
    """One copy against the games since it: per-team rows and the three average misses (in wins)."""
    since = games[games["DATE"] > pd.Timestamp(meta["games_through"])]
    rows = []
    for r in wt.itertuples():
        g = since[(since["HOME"] == r.TEAM) | (since["AWAY"] == r.TEAM)]
        n = len(g)
        if not n:
            continue
        won = int((((g["HOME"] == r.TEAM) & (g["HOME_PTS"] > g["AWAY_PTS"])) | ((g["AWAY"] == r.TEAM) & (g["AWAY_PTS"] > g["HOME_PTS"]))).sum())
        left = 82 - r.W - r.L
        model = (r.PROJ_W - r.W) / left if left > 0 else 0.5
        record = r.W / (r.W + r.L) if r.W + r.L else 0.5
        rows.append(dict(TEAM=r.TEAM, W0=int(r.W), L0=int(r.L), MODEL=model, RECORD=record, N=n, WON=won, ACTUAL=won / n))
    t = pd.DataFrame(rows)
    if t.empty:
        return t, {}
    miss = lambda col: float(((t[col] - t["ACTUAL"]).abs() * t["N"]).mean())
    return t, dict(MODEL=miss("MODEL"), RECORD=miss("RECORD"), EVEN=float(((0.5 - t["ACTUAL"]).abs() * t["N"]).mean()),
                   GAMES=float(t["N"].mean()))


def _day(s):
    d = pd.Timestamp(s)
    return f"{d:%b} {d.day}"


def card(games, team_name, team_file, section_head, ink, muted, dim, line, accent):
    """The section's HTML, or "" when no copy has enough games since it to grade."""
    card.summary = None
    games = games.copy()
    games["DATE"] = pd.to_datetime(games["DATE"]).dt.normalize()
    graded = []
    for meta, wt in copies():
        t, m = grade(meta, wt, games)
        graded.append((meta, t, m))
    ready = [x for x in graded if x[2] and x[2]["GAMES"] >= MIN_GAMES]
    if not ready:
        return ""
    meta, t, m = ready[0]                                       # the oldest copy: the most games to judge it on
    saved = _day(meta["frozen_at"][:10])
    better = m["MODEL"] < min(m["RECORD"], m["EVEN"])
    card.summary = {"saved": saved, "games": m["GAMES"], "model": m["MODEL"], "record": m["RECORD"]}     # the standings page's one line
    lead = (f"On {saved} we saved a copy of every team's projection. In the {m['GAMES']:.0f} or so games each team has played "
            f"since, it missed a team's record by <b style=\"color: {ink}\">{m['MODEL']:.1f} wins</b> on average. Going by each "
            f"team's record at the time would have missed by {m['RECORD']:.1f}, and calling every team .500 by {m['EVEN']:.1f}."
            + ("" if better else " So far the projection is no better than those plain guesses."))
    # where we and the standings disagreed most on that day, and who turned out closer
    t["GAP"] = (t["MODEL"] - t["RECORD"]).abs()
    top = t.sort_values("GAP", ascending=False).head(8)
    cols = "minmax(0, 1fr) 50px 52px 50px 64px"
    head = (f'<div role="row" class="trow thead" style="grid-template-columns: {cols}"><span role="columnheader">Team</span>'
            + "".join(f'<span role="columnheader" class="r">{h}</span>' for h in
                      ("Then", '<span title="The rest-of-season pace we projected, over the games played since">We said</span>',
                       "Since", '<span title="Closer to what happened: our projection, or the team\'s record at the time">Closer</span>')) + "</div>")
    body = ""
    for r in top.itertuples():
        exp = round(r.MODEL * r.N)
        us = abs(r.MODEL - r.ACTUAL) < abs(r.RECORD - r.ACTUAL)
        body += (f'<div role="row" class="trow body" style="grid-template-columns: {cols}">'
                 f'<span role="cell" class="who"><a href="{team_file(r.TEAM)}" class="tlink">{team_name(r.TEAM)}</a></span>'
                 f'<span role="cell" class="num r" style="color: {muted}">{r.W0}–{r.L0}</span>'
                 f'<span role="cell" class="num r">{exp}–{r.N - exp}</span>'
                 f'<span role="cell" class="num r" style="font-weight: 600">{r.WON}–{r.N - r.WON}</span>'
                 f'<span role="cell" class="r" style="color: {accent if us else muted}; font-size: 13px">{"Us" if us else "Record"}</span></div>')
    hits = int(sum(abs(r.MODEL - r.ACTUAL) < abs(r.RECORD - r.ACTUAL) for r in top.itertuples()))
    later = [f"{_day(x[0]['frozen_at'][:10])} ({x[2]['GAMES']:.0f} games since)" for x in graded[1:] if x[2]] if len(graded) > 1 else []
    note = (f"The teams where our projection and the standings disagreed most on {saved}: we were closer on {hits} of {len(top)}. "
            f"Then: the record on {saved}. We said: the pace we projected for the rest of the season, over the games each team has played since. "
            "About a dozen games is a small sample, so read this as an early check, not a verdict."
            + (f" Closer: Us, our projection; Record, going by the team's record then. Newer copies, graded once they have {MIN_GAMES}+ games behind them: {', '.join(later)}." if later else ""))
    return (f'<div class="card" id="scorecard" style="scroll-margin-top: 80px">'
            f'{section_head("How our projections are doing", "We save a copy every week and never edit it. Here’s how the oldest one has held up.")}'
            f'<p style="font-size: 15px; line-height: 1.6; color: {muted}; margin: 0">{lead}</p>'
            f'<div role="table" class="tbl" aria-label="Biggest disagreements with the standings">{head}{body}</div>'
            f'<p class="sub" style="margin: 0; color: {dim}; font-size: 13px; line-height: 1.55">{note}</p></div>')
