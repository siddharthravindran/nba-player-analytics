"""One page per player: everyone under contract, every rated rotation player, and anyone else who has played this season
(rookies and two-way players below the rating's minutes cutoff).

players/<name>.html (victor-wembanyama.html): a headline from his most notable number, the award races he's in and
how his chances moved, the rating model's numbers, his contract year by year and what it's worth, and a short
season-by-season stat line. Built by build_awards.main(), which passes itself in as B for the shared pieces (CSS,
nav, formatting), so this file has no copy of them.
"""
import json
import re
import unicodedata

import numpy as np
import pandas as pd

FOLDER = "players"
WINNER_RACES = ["MVP", "Defensive Player of the Year", "Rookie of the Year", "Most Improved (win)",
                "Sixth Man of the Year", "Clutch Player of the Year"]
TEAM_RACES_ = ["All-NBA", "All-Defensive", "All-Star", "All-Rookie"]
FULL = {"Most Improved (win)": "Most Improved Player", "Clutch Player of the Year": "Clutch Player of the Year",
        "Sixth Man of the Year": "Sixth Man of the Year", "Defensive Player of the Year": "Defensive Player of the Year"}
SHOW_RACE_MIN = 0.01        # a race is listed when today's chance is at least this
CHART_RACE_MIN = 0.03       # and charted when his chance ever reached this (up to CHART_MAX races)
CHART_MAX = 4
STAT_SEASONS = 5            # seasons in the stat table, newest first


def slug(name):
    """victor-wembanyama, nikola-jokic, karl-anthony-towns: lowercase ASCII, words joined by hyphens."""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")


def page_path(name):
    return f"{FOLDER}/{slug(name)}.html"


def roster(d, B):
    """Everyone who gets a page: {norm_name: dict(name, team)}. Contracts first (their team is where he's paid now),
    then rated players with no contract row, then anyone else who has played this season (extra=True: stats only)."""
    out = {}
    c = d.get("contracts")
    if c is not None:
        for r in c.itertuples():
            out.setdefault(B.A.norm_name(r.Player), dict(name=r.Player, team=r.TEAM))
    p = d.get("players")
    if p is not None:
        for r in p.itertuples():
            out.setdefault(B.A.norm_name(r.Player), dict(name=r.Player, team=r.TEAM))
    m = pd.read_parquet(B.ROOT / "data" / "df_master_current.parquet", columns=["PLAYER_NAME", "TEAM_ABBREVIATION", "SEASON", "SEASON_TYPE", "GP"])
    for r in m[(m["SEASON"] == B.SEASON) & (m["SEASON_TYPE"] == "Regular Season") & (m["GP"] > 0)].itertuples():
        out.setdefault(B.A.norm_name(r.PLAYER_NAME), dict(name=r.PLAYER_NAME, team=r.TEAM_ABBREVIATION, gp=int(r.GP), extra=True))
    # two names that fold to one file (never seen, but a duplicate file would hide a player): keep the first
    seen, keep = set(), {}
    for k, v in out.items():
        s = slug(B.show(v["name"]))
        if s and s not in seen:
            seen.add(s)
            keep[k] = v
    return keep


def _season_stats(master, name, B):
    if master is None:
        return None
    m = master[master["SEASON_TYPE"] == "Regular Season"]
    me = m[m["PLAYER_NAME"].map(B.A.norm_name) == B.A.norm_name(name)]
    if me.empty:
        return None
    pid = me.sort_values("SEASON")["PLAYER_ID"].iloc[-1]
    me = m[m["PLAYER_ID"] == pid].sort_values("SEASON", ascending=False).head(STAT_SEASONS)
    return me[["SEASON", "TEAM_ABBREVIATION", "GP", "MIN", "PTS", "REB", "AST", "STL", "BLK", "TOV", "FGM", "FGA", "FG_PCT",
               "FG3M", "FG3A", "FG3_PCT", "FTM", "FTA", "FT_PCT", "EFG_PCT", "TS_PCT"]]


SPARE = ["#E4E7EC", "#B794F6", "#F6AD55", "#FCA5A5"]   # stand-ins when two races' colors look alike


def _dist(a, b):
    ra, rb = [[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in (a, b)]
    return sum((x - y) ** 2 for x, y in zip(ra, rb)) ** 0.5


def _close(a, b):
    """Two hex colors near enough to be mistaken for each other on the chart."""
    return _dist(a, b) < 90


def _chart(series, B):
    """Award chances over the season, one line per race in that race's color, labeled at the right end; a hover
    line shows every race's chance on that day. series: [(label, color, [(date, chance)])]."""
    days = sorted({dt for _, _, pts in series for dt, _ in pts})
    if len(days) < 2:
        return ""
    W, H, X0, X1, Y0, Y1 = 700, 260, 44, 560, 16, 232
    top = max(c for _, _, pts in series for _, c in pts)
    ymax = min(1.0, max(0.1, np.ceil(top * 10 + 0.001) / 10))
    t0, t1 = days[0], days[-1]
    span = max((t1 - t0).days, 1)
    x = lambda dt: X0 + (X1 - X0) * (dt - t0).days / span
    y = lambda v: Y1 - (Y1 - Y0) * v / ymax
    g = ""
    for k in range(5):
        v = ymax * k / 4
        g += (f'<line x1="{X0}" x2="{X1}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{B.LINE}"/>'
              f'<text x="{X0 - 8}" y="{y(v) + 4:.1f}" fill="{B.DIM}" font-size="11" text-anchor="end" font-family="JetBrains Mono, monospace">{round(v * 100)}%</text>')
    for dt in (t0, t0 + (t1 - t0) / 2, t1):
        g += (f'<text x="{x(dt):.1f}" y="{H - 8}" fill="{B.DIM}" font-size="11" text-anchor="middle" '
              f'font-family="JetBrains Mono, monospace">{dt:%b} {dt.day}</text>')
    ends = []
    for lab, col, pts in series:
        path = " ".join(f"{'M' if i == 0 else 'L'}{x(dt):.1f} {y(c):.1f}" for i, (dt, c) in enumerate(pts))
        g += f'<path d="{path}" fill="none" stroke="{col}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>'
        dt, c = pts[-1]
        g += f'<circle cx="{x(dt):.1f}" cy="{y(c):.1f}" r="4" fill="{col}" stroke="#0C0D10" stroke-width="2"/>'
        ends.append([y(c), lab, c, x(dt)])
    ends.sort()
    for e in ends:
        e.append(e[0])                               # where the dot is
    # end labels at least 15px apart: crowded labels spread around their dots' middle, not all pushed down
    groups = [[e] for e in ends]
    moved = True
    while moved:
        moved = False
        for gi in range(len(groups)):
            gr = groups[gi]
            mid = sum(e[4] for e in gr) / len(gr)
            start = min(max(mid - 15 * (len(gr) - 1) / 2, Y0), Y1 + 12 - 15 * (len(gr) - 1))
            for k, e in enumerate(gr):
                e[0] = start + 15 * k
        for gi in range(1, len(groups)):
            if groups[gi][0][0] < groups[gi - 1][-1][0] + 15:
                groups[gi - 1] += groups.pop(gi)
                moved = True
                break
    for yy, lab, c, xx, dot in ends:
        if abs(yy - dot) > 3:                        # a short leader from the dot to a label that moved
            g += (f'<path d="M{xx + 5:.1f} {dot:.1f} L{xx + 12:.1f} {yy:.1f}" stroke="{B.DIM}" stroke-width="1" fill="none"/>')
        g += (f'<text x="{xx + (16 if abs(yy - dot) > 3 else 10):.1f}" y="{yy + 4:.1f}" fill="{B.INK}" font-size="12" font-family="Inter, sans-serif">'
              f'{B.e(lab)} <tspan fill="{B.MUTED}" font-family="JetBrains Mono, monospace">{B.pct(c)[0]}</tspan></text>')
    data = {"x0": X0, "x1": X1, "days": [f"{dt:%b} {dt.day}" for dt in days],
            "xs": [round(x(dt), 1) for dt in days],
            "s": [[lab, col, {f"{dt:%b} {dt.day}": round(c, 4) for dt, c in pts}] for lab, col, pts in series]}
    legend = "".join(f'<span style="display: inline-flex; align-items: center; gap: 6px"><span style="width: 14px; height: 2px; '
                     f'background: {col}"></span>{B.e(lab)}</span>' for lab, col, _ in series)
    return (f'<div class="legend" style="display: flex; gap: 16px; flex-wrap: wrap; font-size: 12px; color: {B.MUTED}">{legend}</div>'
            f'<div class="pscroll"><div class="pwrap" style="position: relative"><svg id="pchart" viewBox="0 0 {W} {H}" style="width: 100%; height: auto" role="img" '
            f'aria-label="Award chances over the season">{g}<line id="pcross" y1="{Y0}" y2="{Y1}" stroke="{B.DIM}" stroke-dasharray="3 3" visibility="hidden"/></svg>'
            f'<div id="ptip" class="tip" hidden></div></div></div>'
            f"""<script>(function () {{
const D = {json.dumps(data)}, svg = document.getElementById("pchart"), tip = document.getElementById("ptip"), cr = document.getElementById("pcross");
const pct = v => v < 0.01 ? "<1%" : v >= 0.995 ? ">99%" : Math.round(v * 100) + "%";
function at(ev) {{
  const r = svg.getBoundingClientRect(), px = (ev.clientX - r.left) * {W} / r.width;
  let i = 0; D.xs.forEach((v, j) => {{ if (Math.abs(v - px) < Math.abs(D.xs[i] - px)) i = j; }});
  const dd = D.days[i];
  cr.setAttribute("x1", D.xs[i]); cr.setAttribute("x2", D.xs[i]); cr.setAttribute("visibility", "visible");
  tip.innerHTML = `<b>${{dd}}</b>` + D.s.filter(s => s[2][dd] != null).map(s => `<div><span style="display:inline-block;width:8px;height:8px;border-radius:2px;background:${{s[1]}};margin-right:6px"></span>${{s[0]}} <span class="num">${{pct(s[2][dd])}}</span></div>`).join("");
  tip.hidden = false;
  const left = D.xs[i] * r.width / {W};
  tip.style.left = Math.min(left + 12, r.width - 170) + "px"; tip.style.top = "8px";
}}
svg.addEventListener("mousemove", at);
svg.addEventListener("mouseleave", () => {{ tip.hidden = true; cr.setAttribute("visibility", "hidden"); }});
}})();</script>""")


def _level(v):
    return ("well above average" if v >= 1.5 else "above average" if v >= 0.4 else "about average" if v > -0.4
            else "below average" if v > -1.5 else "well below average")


def od_words(o, d):
    """"+2.3 / -0.2" in words: "Well above average on offense, about average on defense"."""
    a, b = _level(o), _level(d)
    return (f"{a.capitalize()} on both ends" if a == b else f"{a.capitalize()} on offense, {b} on defense")


def _tile(label, value, note="", color=None, B=None):
    return (f'<div class="card" style="gap: 6px; padding: 16px"><div class="sub" style="font-size: 12px">{label}</div>'
            f'<div class="num" style="font-size: 24px; font-weight: 600; color: {color or B.INK}">{value}</div>'
            + (f'<div class="sub" style="font-size: 12px">{note}</div>' if note else "") + "</div>")


# related races that are different votes; when a player is in both, say why his places can differ
WHY_DIFFER = [
    ("All-Star", "All-NBA", 3, "All-Star and All-NBA are different votes: All-Star picks 12 per conference in January, with "
     "fans choosing half the starters, while All-NBA is 15 players from the whole league, picked by media at the season's "
     "end. Each race has its own model, trained on that award's past picks, so a player can rank higher in one."),
    ("Rookie of the Year", "All-Rookie", 1, "Rookie of the Year is one winner from a points ballot; All-Rookie is who makes "
     "either of two five-man teams. Each has its own model, trained on that award's past votes, so the order of the top "
     "rookies can differ between them, especially when the Rookie of the Year race is close."),
]


def why_differ(races_now, B):
    have = {a: (ch, rk) for a, ch, rk in races_now}
    notes = [txt for a, b, gap, txt in WHY_DIFFER        # gap: how many places apart before it's worth a note
             if a in have and b in have and min(have[a][0], have[b][0]) >= 0.05 and have[a][1] and have[b][1]
             and abs(have[a][1] - have[b][1]) >= gap]
    return "".join(f'<p class="sub" style="line-height: 1.5; max-width: 640px; margin: 10px 0 0">{B.e(n)}</p>' for n in notes)


def search_desc(disp, B, rank=None, n_rated=0, value=None, award=None, pts=0, reb=0, ast=0, team=None):
    """The text under the link in Google results. Leads with what only this site has (ratings rank, contract value,
    award odds), then the box-score line every stats site shows (Dec 27: Search Console showed player-name searches
    at positions 10-16 with almost no clicks next to ESPN and Basketball-Reference)."""
    bits = []
    if rank:
        bits.append(f"{B.ordinal(rank)[0]} of {n_rated} on our ratings")
    if award:
        bits.append(f"{B.short(award[1])} chance at {award[0]}")
    if value is not None:
        bits.append("contract worth about what he's owed" if abs(value) < 1 else
                    f"contract worth {B.money(abs(value))} {'more' if value > 0 else 'less'} than he's owed")
    lead = f"{disp}: " + "; ".join(bits) + ". " if bits else f"{disp} {B.SEASON}: "
    line = f"{pts:.1f} pts, {reb:.1f} reb, {ast:.1f} ast a game{' for the ' + team if team else ''}"
    return f"{lead}{line}. Updated nightly."


def player_page(d, B, key, who, ctx):
    name = who["name"]
    disp = B.show(name)
    t = who["team"]
    nk = B.A.norm_name
    c = ctx["contracts"].get(key)
    r = ctx["ratings"].get(key)
    ro = ctx["roster"].get(key)
    team_ok = t in B._ALL_TEAMS
    tname = B.team_name(t) if team_ok else t
    c1, c2 = B.TEAM_COLORS.get(t, (B.LINE, B.LINE))
    c1, c2 = B._lift(c1), B._lift(c2)

    # award races today, and the history behind them
    h = ctx["hist"].get(key)
    races_now = []
    series = []
    if h is not None:
        today = h[h["DATE"] == ctx["today"]]
        for a in WINNER_RACES + TEAM_RACES_:
            row = today[today["AWARD"] == a]
            if len(row) and row["CHANCE"].iloc[0] >= SHOW_RACE_MIN:
                races_now.append((a, float(row["CHANCE"].iloc[0]), int(row["RANK"].iloc[0]) if pd.notna(row["RANK"].iloc[0]) else None))
        peak = h.groupby("AWARD")["CHANCE"].max()
        order = WINNER_RACES + TEAM_RACES_
        chart_races = sorted([a for a in peak[peak >= CHART_RACE_MIN].index if a in ctx["accent"] and a in order],
                             key=lambda a: (a not in WINNER_RACES, order.index(a)))[:CHART_MAX]
        used, own = [], [ctx["accent"][a] for a in chart_races]
        for a in chart_races:
            g = h[h["AWARD"] == a].sort_values("DATE")
            col = ctx["accent"][a]
            if any(_close(col, u) for u in used):    # two blues (MVP, Clutch) or two pinks: take a free color
                col = max(SPARE, key=lambda f: min(_dist(f, u) for u in used + own))   # the spare least like the rest
            used.append(col)
            series.append((B.CHANGE_RACES.get(a, a), col, list(zip(g["DATE"], g["CHANCE"].astype(float)))))

    # contract numbers, as the contracts page shows them
    rnd = lambda v: round(v) if abs(v) >= 9.95 else round(v, 1)
    shown = None
    if c is not None:
        shown = rnd(c["WORTH_FULL_M"] + c["RESIGN_M"]) - rnd(c["OWED_FULL_M"])
        crank = ctx["value_rank"].get(key)

    # the headline: his most notable number
    last = B.last_name(disp)
    win = [x for x in races_now if x[0] in WINNER_RACES]
    team = [x for x in races_now if x[0] in TEAM_RACES_]
    lab = lambda a: FULL.get(a, B.CHANGE_RACES.get(a, a))
    labt = lambda a: lab(a) + (" (any team)" if a in ("All-NBA", "All-Defensive", "All-Rookie") else "")
    an = lambda ch: "an" if B.short(ch)[:2] in ("8%", "11", "18") or B.short(ch)[:1] == "8" else "a"
    if win and max(w[1] for w in win) >= 0.10:
        # ties at the shown percent go to the bigger award (MVP over Clutch)
        a, ch, rk = max(win, key=lambda w: (round(w[1] * 100), -WINNER_RACES.index(w[0])))
        head = (f"{disp} is the {lab(a)} favorite at {B.short(ch)}" if rk == 1
                else f"{disp} has {an(ch)} {B.short(ch)} chance at {lab(a)}, {B.ordinal(rk)[0]} in the race")
    elif team and max(w[1] for w in team) >= 0.30:
        sure = [w for w in team if w[1] >= 0.5]           # the biggest honor he's likely to get, else his best chance
        a, ch, rk = min(sure, key=lambda w: TEAM_RACES_.index(w[0])) if sure else max(team, key=lambda w: w[1])
        head = f"{disp} is {'on track for' if ch >= 0.5 else 'in the mix for'} {lab(a)} ({B.short(ch)})"
    elif c is not None and crank is not None and crank <= 25:
        head = f"{disp} has the {B.ordinal(crank)[0] + ' ' if crank > 1 else ''}most valuable contract in the league"
    elif c is not None and crank is not None and crank > ctx["n_contracts"] - 25:
        k = ctx["n_contracts"] - crank + 1
        head = f"{disp} has the {B.ordinal(k)[0] + ' ' if k > 1 else ''}costliest contract in the league for what he gives"
    elif r is not None:
        head = f"{disp} rates {B.signed(r['RATING'])}, {B.ordinal(ctx['rating_rank'][key])[0]} of {ctx['n_rated']} rotation players"
    elif c is not None:
        head = f"{disp} is under contract with the {tname} through {c['THROUGH']}"
    elif who.get("gp"):                              # played for, not plays for: he may have been waived since
        head = f"{disp} has played {who['gp']} game{'s' if who['gp'] != 1 else ''} for the {tname} this season"
    else:
        head = f"{disp} · {tname}"

    bits = []
    if r is not None:
        bits.append(f"{int(r['GP'])} games, {r['MIN']:.0f} minutes a game this season")
    elif ro is not None and pd.notna(ro.get("MIN_PLAYED", np.nan)):
        bits.append(f"{ro['MIN_PLAYED']:.0f} minutes a game this season")
    else:
        bits.append("hasn’t played enough this season to be rated")
    if c is not None:
        bits.append(f"paid {B.money(c['SALARY_NOW_M'])} this season, through {c['THROUGH']}")
    bio = ctx["bio"].get(key, {})
    body = ", ".join(x for x in (bio.get("height"), f"{int(bio['weight'])} lbs" if pd.notna(bio.get("weight")) else None,
                                 bio.get("position")) if x)
    sub = f"{'The ' + tname if team_ok else tname}{', age ' + str(int(c['AGE'])) if c is not None and pd.notna(c['AGE']) else ''}{', ' + body if body else ''}. " \
          + "; ".join(bits)[0].upper() + "; ".join(bits)[1:] + "."
    # what the page itself says is shorter (sub in full is the search-result text): his salary is in Contract, his injury
    # in the tag, his age and size in a line at the bottom
    short = bits[0][0].upper() + bits[0][1:] + "."
    about = " · ".join(x for x in (f"Age {int(c['AGE'])}" if c is not None and pd.notna(c["AGE"]) else "", body.replace(", ", " · ")) if x)
    # missed time: say so when it, not his play, is why he ranks lower than his rating would put him
    tgp = ctx.get("team_gp", {}).get(t)
    if r is not None and tgp and r["GP"] <= 0.75 * tgp and key in ctx.get("wins_rank", {}):
        wr, pr = ctx["wins_rank"][key], ctx["wpg_rank"][key]
        if pr <= wr - 10:
            poss = tname + ("'" if tname.endswith("s") else "'s")
            sub += (f" He has played {int(r['GP'])} of the {poss} {tgp} games, which is why he's {B.ordinal(wr)[0]} in wins added:"
                    f" per game played he's {B.ordinal(pr)[0]}.")
            short += f" {B.ordinal(pr)[0]} in wins added per game played, {B.ordinal(wr)[0]} in total because of the games he's missed."
    out = int(ro.get("OUT") or 0) if ro is not None else 0
    if ro is None and team_ok and c is not None:          # hurt before he played this season: no minutes, so not in the roster table
        from trade_value import NOT_RETURNING
        if key not in {nk(n) for n in NOT_RETURNING}:
            out = next((int(g or 0) for n, g in B.A.KNOWN_ABSENCES.items() if nk(n) == key), 0)
    if out:
        sub += f" Injured: expected to miss the next {out} game{'s' if out != 1 else ''}."

    # his per-game line, first thing under the headline: what most people who searched his name came for
    st = _season_stats(ctx["master"], name, B)
    now = st[st["SEASON"] == B.SEASON] if st is not None else None
    now = now.iloc[0] if now is not None and len(now) and pd.notna(now.iloc[0]["PTS"]) else None
    line = ""
    if now is not None:
        shots = [("FG", now["FG_PCT"], now["FGA"]), ("3P", now["FG3_PCT"], now["FG3A"])]
        cells = [("Points", f"{now['PTS']:.1f}"), ("Rebounds", f"{now['REB']:.1f}"), ("Assists", f"{now['AST']:.1f}")] \
            + [(k, f"{v * 100:.1f}%" if pd.notna(v) and pd.notna(a) and a > 0 else "—") for k, v, a in shots]
        line = ('<div class="pline" role="group" aria-label="Per game this season">'
                + "".join(f'<div><b class="num">{v}</b><span>{k}</span></div>' for k, v in cells) + "</div>")

    blocks = []
    # tiles
    tiles = []
    if r is not None:
        # plain words under the numbers (Dec 27, designer pass: "Rating +2.1" and "+2.3 / -0.2" read as jargon)
        tiles.append(_tile("Overall impact", B.signed(r["RATING"]), f"{B.ordinal(ctx['rating_rank'][key])[0]} of {ctx['n_rated']} · "
                           f"points per 100 possessions {'better' if r['RATING'] >= 0 else 'worse'} than an average player", B=B))
        tiles.append(_tile("Offense / defense", f"{B.signed(r['O_RATING'])} / {B.signed(r['D_RATING'])}", od_words(r["O_RATING"], r["D_RATING"]), B=B))
        tiles.append(_tile("Wins added", B.one(r['WINS']), f"{B.one(r['WINS'] / max(r['GP'], 1) * 82)} per 82 played, {B.ordinal(ctx['wpg_rank'][key])[0]}", B=B))
    if c is not None:
        tiles.append(_tile("Contract value", B.money(shown, sign=True), f"{B.ordinal(crank)[0]} of {ctx['n_contracts']}" if crank else "",
                           "#6EA8FF" if shown >= 0 else "#F6AD55", B=B))
    if tiles:
        blocks.append(f'<div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px">{"".join(tiles)}</div>')

    blocks.append("<!--signup-->")          # finish_page puts the email bar here: under his numbers, never above them

    # awards
    if races_now or series:
        rows = "".join(f'<div class="barline"><span>{B.e(labt(a))}</span><span class="num" style="color: {B.INK}">{B.pct(ch)[0]}'
                       f'<span style="color: {B.DIM}; font-weight: 400">{" · " + B.ordinal(rk)[0] if rk else ""}</span></span></div>'
                       for a, ch, rk in sorted(races_now, key=lambda x: (x[0] not in WINNER_RACES, -x[1])))
        blocks.append(f'<section class="card">{B.section_head("Award races", "His chance in each race today, and where he ranks in it; the chart shows how it moved")}'
                      + (f'<div style="display: flex; flex-direction: column; gap: 8px; max-width: 520px">{rows}</div>' if rows else "")
                      + _chart(series, B) + why_differ(races_now, B)
                      + f'<p class="foot"><a href="./" style="text-decoration: underline">Every award race</a>.</p></section>')

    if d.get("lineups") is not None:
        import lineup_cards as LC
        card = LC.player_card(B, d["lineups"], name, t)
        if card:
            blocks.append(card)

    # contract
    if c is not None:
        yrs = ctx["years"].get(key)
        trs = ""
        if yrs is not None and len(yrs):
            for y in yrs.itertuples():
                opt = {"player": "player option", "team": "team option", "non-guaranteed": "not guaranteed"}.get(str(getattr(y, "OPTION", "") or ""), "")
                if opt == "team option" and str(y.SEASON) == str(yrs["SEASON"].min()):
                    opt = ""                                  # this season's team option was already picked up
                # a season past THROUGH is an option we expect to go unused: said on its row, since Owed leaves it out
                if opt and str(c.get("THROUGH") or "") and str(y.SEASON) > str(c["THROUGH"]):
                    opt += (": not counted, we expect him to decline it" if opt == "player option"
                            else ": not counted, we don't expect it to be picked up")
                trs += (f'<div class="trow body" style="grid-template-columns: 90px 100px minmax(0, 1fr)"><span class="num">{y.SEASON}</span>'
                        f'<span class="num r">{B.money(y.Salary / 1e6)}</span><span class="sub" style="padding-left: 16px">{opt}</span></div>')
            trs = (f'<div class="tbl" style="max-width: 520px"><div class="trow thead" style="grid-template-columns: 90px 100px minmax(0, 1fr)">'
                   f'<span>Season</span><span class="r">Salary</span><span></span></div>{trs}</div>')
        # each total's makeup said next to it, not only in a hover (phones have none; Muse, Dec 22)
        _sub = lambda x: f'<div style="font-size: 12px; color: {B.DIM}; margin: -4px 0 2px; max-width: 300px">{x}</div>'
        _rights = float(c["RESIGN_M"] or 0)
        kv = (f'<div class="kv"><span>Worth</span><b class="num">{B.money(rnd(c["WORTH_FULL_M"] + c["RESIGN_M"]))}</b></div>'
              + (_sub(f'{B.money(rnd(c["WORTH_FULL_M"]))} over the deal + {B.money(rnd(_rights))} for holding his rights after it') if abs(_rights) >= 0.5 else "")
              + f'<div class="kv"><span>Owed</span><b class="num">{B.money(rnd(c["OWED_FULL_M"]))}</b></div>'
              + (_sub(f'Salary from this season through {B.e(str(c["THROUGH"]))}') if c.get("THROUGH") else "")
              + f'<div class="kv"><span>Value</span><b class="num" style="color: {"#6EA8FF" if shown >= 0 else "#F6AD55"}">{B.money(shown, sign=True)}</b></div>'
              f'<div class="kv"><span>Trade value today</span><b class="num">{B.money(c["TRADE_VALUE_M"], sign=True)}</b></div>')
        trade = (f'<a href="trade.html?a={t}&amp;ga={B.e("P:" + ctx["trade_name"].get(key, name))}" style="text-decoration: underline">'
                 f'Build a trade with {B.e(last)}</a>. ' if team_ok and key in ctx["trade_name"] else "")
        blocks.append(f'<section class="card">{B.section_head("Contract", "Salary by season. Worth: what the model expects him to produce over the deal, plus the edge of holding his rights when it ends. Value: worth minus owed, as on the contracts page. Trade value: the same from today, what a trade moves")}'
                      f'<div style="display: flex; gap: 32px; flex-wrap: wrap; align-items: flex-start">{trs}'
                      f'<div style="display: flex; flex-direction: column; gap: 8px; min-width: 240px">{kv}</div></div>'
                      f'<p class="foot">{trade}<a href="contracts.html" style="text-decoration: underline">Every contract</a>.</p></section>')

    # stats
    if st is not None and len(st):
        f1 = lambda v: "—" if pd.isna(v) else f"{v:.1f}"
        pc = lambda v: "—" if pd.isna(v) else f"{v * 100:.1f}"
        ma = lambda m_, a_: "—" if pd.isna(m_) else f"{m_:.1f}–{a_:.1f}"
        def table(title, note, heads, cells, cols):
            hd = "".join(f'<span class="r">{x}</span>' for x in heads)
            rows = "".join(f'<div class="trow body" style="grid-template-columns: {cols}"><span class="num">{s_.SEASON}</span>'
                           f'<span class="num" style="color: {B.DIM}">{B.e(s_.TEAM_ABBREVIATION)}</span>'
                           + "".join(f'<span class="num r">{v}</span>' for v in cells(s_)) + "</div>" for s_ in st.itertuples())
            return (f'<section class="card">{B.section_head(title, note)}'
                    f'<div class="tbl pstats"><div class="trow thead" style="grid-template-columns: {cols}"><span>Season</span><span>Team</span>{hd}</div>{rows}</div></section>')
        blocks.append(table("By season", "Per game, regular season. TS%: true shooting, points per shot with free throws and threes counted",
                            ("GP", "Min", "Pts", "Reb", "Ast", "Stl", "Blk", "Tov", "TS%"),
                            lambda x: (int(x.GP), f1(x.MIN), f1(x.PTS), f1(x.REB), f1(x.AST), f1(x.STL), f1(x.BLK), f1(x.TOV), pc(x.TS_PCT)),
                            "80px 50px 40px 48px 52px 52px 52px 48px 48px 48px 56px"))
        blocks.append(table("Shooting by season", "Made–attempted a game, and the percentage. eFG%: field goal percentage with a three counted as one and a half",
                            ("FG", "FG%", "3P", "3P%", "FT", "FT%", "eFG%", "TS%"),
                            lambda x: (ma(x.FGM, x.FGA), pc(x.FG_PCT), ma(x.FG3M, x.FG3A), pc(x.FG3_PCT), ma(x.FTM, x.FTA), pc(x.FT_PCT),
                                       pc(x.EFG_PCT), pc(x.TS_PCT)),
                            "80px 50px 84px 52px 76px 52px 76px 52px 56px 56px"))

    if ctx.get("all_stats"):
        import all_stats
        pid = ctx["pid"].get(B.A.norm_name(name))
        block = all_stats.section(ctx["all_stats"], pid, B, last) if pid is not None else ""
        if block:
            blocks.append(block)
            # straight to them from the top (the whole path: the page's <base> would send a bare #all-stats elsewhere)
            line += (f'<a class="tostats" href="{page_path(disp)}#all-stats">Stats <span>shooting, defense, league ranks</span> ↓</a>')

    # hurt: a tag above the headline, like the box scores' Upset one. A white cross on red: the red cross on white is
    # the Red Cross's own protected emblem
    ail = f" · {ctx['ails'][key]}" if ctx.get("ails", {}).get(key) else ""          # the report's body part: "Ankle"
    gone = "out for the season" if tgp and out >= 82 - tgp else f"out {out} more game{'s' if out != 1 else ''}"
    hurt = (f'<span class="hurt"><svg width="13" height="13" viewBox="0 0 13 13" aria-hidden="true"><rect width="13" height="13" rx="3" fill="#DC2626"/>'
            f'<path d="M5.2 2.5h2.6v2.7h2.7v2.6H7.8v2.7H5.2V7.8H2.5V5.2h2.7z" fill="#fff"/></svg>Injured{B.e(ail)} · {B.e(gone)}</span>') if out else ""
    links = []
    if team_ok:
        links.append(f'<a href="{B.team_file(t)}" style="text-decoration: underline">{B.e(tname)} page</a>')
    links.append('<a href="players.html" style="text-decoration: underline">Every player</a>')
    if not who.get("extra"):
        links.append(f'<a href="compare.html?a={slug(disp)}" style="text-decoration: underline">Compare {B.e(last)} with anyone</a>')
    links.append(B.share_button())
    # the share card: rating, wins added, his best award chance, contract value
    card_tiles = []
    if r is not None:
        card_tiles += [["Rating", B.signed(r["RATING"]), None], ["Wins added", B.one(r["WINS"]), None]]
    if races_now:
        a, ch, _ = max(races_now, key=lambda x: (round(x[1] * 100), x[0] in WINNER_RACES))
        card_tiles.append([B.CHANGE_RACES.get(a, a), B.pct(ch)[0], None])
    if c is not None:
        card_tiles.append(["Contract value", B.money(shown, sign=True), "#6EA8FF" if shown >= 0 else "#F6AD55"])
    # search-result text: name the player and say "plays for" (sub alone starts "The Trail Blazers, age 36.")
    meta_desc = (f"{disp} plays for the {sub[4:]}" if sub.startswith("The ") else f"{disp}: {sub}")
    if now is not None:
      try:                        # new Dec 27, not yet run in a full build: a failure keeps the old text, not a broken nightly
        best = max(races_now, key=lambda x: x[1]) if races_now else None
        meta_desc = search_desc(disp, B, rank=ctx["rating_rank"].get(key) if r is not None else None, n_rated=ctx["n_rated"],
                                value=shown, award=(lab(best[0]), best[1]) if best and best[1] >= 0.10 else None,
                                pts=now["PTS"], reb=now["REB"], ast=now["AST"], team=tname if team_ok else None)
      except Exception as ex:
        print(f"search_desc failed for {disp}: {ex}")
        meta_desc = (f"{disp} {B.SEASON} stats: {now['PTS']:.1f} points, {now['REB']:.1f} rebounds, {now['AST']:.1f} assists a game. "
                     + (f"Plays for the {sub[4:]}" if sub.startswith("The ") else sub))
    file = page_path(disp)
    return file, f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<base href="../">
{B.share_meta(head, meta_desc, file, eyebrow=f"{t} · {B.SEASON}", weekly=True, card={"colors": [c1, c2], "tiles": card_tiles})}
<title>{B.e(disp)} Stats, Contract &amp; Ratings {B.SEASON} · Nothing But Numbers</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&amp;family=JetBrains+Mono:wght@500&amp;display=swap" rel="stylesheet">
<style>{B.CSS}
.hero::before{{background:radial-gradient(closest-side at 30% 48%,{B._rgba(c1, 0.20)},transparent),radial-gradient(closest-side at 64% 40%,{B._rgba(c2, 0.26)},transparent)}}
.tostats{{align-self:flex-start;padding:9px 16px;border:1px solid #6EA8FF;border-radius:999px;background:rgba(110,168,255,.10);font-size:14px;font-weight:600;color:{B.INK}}}.tostats span{{font-weight:400;color:{B.MUTED};margin:0 4px}}.tostats:hover{{background:rgba(110,168,255,.18)}}@media (max-width:600px){{.tostats{{font-size:13px;padding:8px 13px}}}}
h1{{font-size:50px}}@media (max-width:600px){{h1{{font-size:36px}}}}
@media (max-width:600px){{.hurt{{margin:5px 0 0 7px !important}}}}
.hurt{{display:inline-flex;align-items:center;gap:6px;margin-left:12px;vertical-align:middle;font-size:11px;letter-spacing:.08em;color:#F87171;border:1px solid rgba(248,113,113,.45);border-radius:999px;padding:2px 9px 2px 5px}}
.pline{{display:flex;gap:14px 34px;flex-wrap:wrap}}.pline div{{display:flex;flex-direction:column;gap:2px}}
.pline b{{font-size:26px;font-weight:600;line-height:1.15;color:{B.INK}}}.pline span{{font-size:13px;color:{B.DIM}}}
@media (max-width:600px){{.pline{{display:grid;grid-template-columns:repeat(5,auto);justify-content:space-between;gap:6px}}.pline b{{font-size:18px}}.pline span{{font-size:11.5px}}}}
{__import__("all_stats").CSS if any('id="all-stats"' in x for x in blocks) else ""}
.pstats{{overflow-x:auto}}.pstats .trow{{min-width:620px}}
@media (max-width:600px){{.pscroll{{overflow-x:auto;direction:rtl}}.pscroll .pwrap{{min-width:620px;direction:ltr}}}}
.kv{{display:flex;justify-content:space-between;gap:24px;font-size:14px;color:{B.MUTED}}}.kv b{{color:{B.INK};font-weight:600}}</style>
</head>
<body>
<div class="page"><div style="height: 6px; margin: -40px -24px 0; background: {c1}"></div><div style="height: 6px; margin: 0 -24px 30px; background: {c2}"></div><div class="wrap">
{B.nav("players")}
<header class="hero" style="display: flex; flex-direction: column; gap: 14px">
<div style="font-size: 12px; letter-spacing: 0.12em; text-transform: uppercase; color: {B.DIM}"><a href="players.html" style="color: {B.DIM}">Players</a> · {B.team_tag(t, f"color: {B.DIM}") if team_ok else B.e(t)} · {B.SEASON} · games through {B.day(d['today'])}{hurt}</div>
<h1>{B.e(head)}</h1>
{line}
<p style="margin: 0; font-size: 19px; line-height: 1.5; max-width: 720px; color: {B.MUTED}">{B.e(short)}</p>
<div style="display: flex; gap: 20px; flex-wrap: wrap; align-items: center; font-size: 14px">{" ".join(links)}</div>
</header>
{"".join(blocks)}
{f'<p class="sub" style="margin: 0; font-size: 13px"><span style="color: {B.MUTED}">{B.e(disp)}</span> · {B.e(about)}</p>' if about else ""}
<footer style="font-size: 12px; color: {B.DIM}; line-height: 1.6; border-top: 1px solid {B.LINE}; padding-top: 20px">
Games and stats from NBA.com; injuries from Basketball-Reference's injury report; contracts from public contract data.
Games through {B.day(d['today'])}.</footer>
</div></div>
</body>
</html>
"""


def context(d, B, master=None):
    """Lookups shared by every page, built once."""
    nk = B.A.norm_name
    c = d.get("contracts")
    ctx = dict(contracts={}, ratings={}, roster={}, hist={}, bio={}, years={}, trade_name={}, value_rank={}, rating_rank={},
               n_contracts=0, n_rated=0, master=master, today=d["hist"]["DATE"].max(),
               accent={r[2]: r[4] for r in B.RACES})
    if master is not None:
        try:
            import all_stats
            ctx["all_stats"] = all_stats.prepare(master, B)
            cur = ctx["all_stats"][0]
            ctx["pid"] = {nk(n): i for i, n in cur["PLAYER_NAME"].items()}
        except Exception as ex:
            print(f"⚠️ all stats left out ({type(ex).__name__}: {ex})")
    if c is not None:
        t = c.copy()
        rnd = lambda v: round(v) if abs(v) >= 9.95 else round(v, 1)
        t["SHOWN"] = (t["WORTH_FULL_M"] + t["RESIGN_M"]).map(rnd) - t["OWED_FULL_M"].map(rnd)
        t["SV"] = t["WORTH_FULL_M"] + t["RESIGN_M"] - t["OWED_FULL_M"]
        t = t.sort_values(["SHOWN", "SV"], ascending=False).reset_index(drop=True)
        for i, row in t.iterrows():
            k = nk(row["Player"])
            ctx["contracts"].setdefault(k, row)
            ctx["value_rank"].setdefault(k, i + 1)
        ctx["n_contracts"] = len(t)
    p = d.get("players")
    if p is not None:
        p = p.sort_values("RATING", ascending=False).reset_index(drop=True)
        for i, row in p.iterrows():
            ctx["ratings"][nk(row["Player"])] = row
            ctx["rating_rank"][nk(row["Player"])] = i + 1
        ctx["n_rated"] = len(p)
        # wins added counts games played; per game shows what a player who has missed time gives when he plays
        for rk_name, col in (("wins_rank", p["WINS"]), ("wpg_rank", p["WINS"] / p["GP"].clip(lower=1))):
            order = col.rank(ascending=False, method="min").astype(int)
            ctx[rk_name] = {nk(n): int(o) for n, o in zip(p["Player"], order)}
    try:                                     # what hurts, from the injury report we already read: "Out (Ankle) - ..."
        rep = pd.read_parquet(B.ROOT / "data" / "bbref_injuries.parquet")
        part = rep["Description"].str.extract(r"^[^()]*\(([^)]+)\)")[0]
        ctx["ails"] = {nk(n): x.strip().lower() for n, x in zip(rep["Player"], part) if isinstance(x, str)}
    except Exception as ex:
        print(f"⚠️ injured body parts left out ({type(ex).__name__}: {ex})")
    st = d.get("standings")
    try:                                     # height, weight, position (NBA.com player index), by name as the site keys players
        from player_bio import load_bio, POSITIONS, _path
        bio = load_bio()
        idx = _path(B.SEASON)
        names = pd.read_parquet(idx)[["PERSON_ID", "PLAYER_FIRST_NAME", "PLAYER_LAST_NAME"]] if idx.exists() else None
        if names is not None:
            for r in names.itertuples():
                k = nk(f"{r.PLAYER_FIRST_NAME} {r.PLAYER_LAST_NAME}")
                if int(r.PERSON_ID) in bio.index:
                    b = bio.loc[int(r.PERSON_ID)]
                    ctx["bio"][k] = {"height": b.HEIGHT, "weight": b.WEIGHT, "position": POSITIONS.get(b.POSITION, b.POSITION),
                                     "draft": b.DRAFT, "college": b.COLLEGE, "country": b.COUNTRY}
    except Exception as ex:
        print(f"⚠️ player heights and weights left out ({type(ex).__name__}: {ex})")
    ctx["team_gp"] = {r.TEAM: int(r.W + r.L) for r in st.itertuples()} if st is not None else {}
    ro = d.get("roster")
    if ro is not None:
        for row in ro.to_dict("records"):
            ctx["roster"].setdefault(nk(row["NAME"]), row)
    hist = d["hist"]
    cur = hist[hist["DATE"] >= hist["DATE"].min()]
    for k, g in cur.groupby(cur["Player"].map(nk)):
        ctx["hist"][k] = g
    cy = d.get("contract_years")
    if cy is not None:
        for k, g in cy.groupby(cy["Player"].map(nk)):
            ctx["years"][k] = g.sort_values("SEASON")
    tr = (d.get("trade") or {}).get("players") or []
    for x in tr:                                   # [name, team, ...], as the trade machine's P list
        ctx["trade_name"].setdefault(nk(x[0]), x[0])
    return ctx


def build(d, B, master=None):
    """[(relative path, html)] for every player."""
    ctx = context(d, B, master)
    pages = []
    for key, who in roster(d, B).items():
        try:
            pages.append(player_page(d, B, key, who, ctx))
        except Exception as ex:
            print(f"⚠️ {who['name']} page left out ({type(ex).__name__}: {ex})")
    return pages
