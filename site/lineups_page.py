"""lineups.html: the league's best and worst groups of two to five teammates, and how each has done against expectations.

The ranking is the ADJUSTED net rating, the best guess at how the group does from here:
    expected = a + b x (sum of the players' ratings) + c x (the team's net rating)
    adjusted = expected, moved toward the group's own net rating by possessions / (possessions + K)
K, a, b and c were fit on 2021-22 to 2025-26: each group's numbers through Dec 15, scored on how the same group did the
rest of that season, leaving out one season at a time. Correlation with the rest of the season, adjusted against raw net
rating: pairs 0.60 / 0.53, trios 0.53 / 0.42, fours 0.45 / 0.28, fives 0.37 / 0.25. The test used the players' ratings from
the season before (nothing from after Dec 15); the page uses this season's. Beating expectations barely repeats: the top
tenth of groups, 9 to 18 points above expected by Dec 15, were 1.5 to 5 above it afterward. So "vs. expected" is shown as
what happened, not a forecast. Data: pipeline/lineups.py. Built by build_awards.main(), which passes itself in as B.
"""
import json

import numpy as np
import pandas as pd

FILE = "lineups.html"
K = 3000                                                      # possessions
COEF = {2: (0.41, 0.76, 0.41), 3: (0.83, 0.73, 0.33), 4: (1.10, 0.66, 0.29), 5: (0.34, 0.66, 0.30)}
UNRATED = -1.0                                                # as in the test
PER_GAME = {2: 12, 3: 8, 4: 5, 5: 3}                          # minutes together per team game to be ranked
NAMES = {2: "Pairs", 3: "Trios", 4: "4-man", 5: "5-man"}
NOUN = {2: "pair", 3: "trio", 4: "4-man group", 5: "5-man lineup"}


def table(d, B, master):
    """Every group with enough minutes for its team's list, its adjusted and expected net ratings added."""
    x = pd.read_parquet(B.ROOT / "data" / "lineups_current.parquet")
    if x["SEASON"].iloc[0] != B.SEASON:
        raise ValueError("no lineups for this season yet")
    m = master.reset_index() if isinstance(master.index, pd.MultiIndex) else master
    m = m[(m["SEASON"] == B.SEASON) & (m["SEASON_TYPE"] == "Regular Season")]
    names = {int(i): n for i, n in zip(m["PLAYER_ID"], m["PLAYER_NAME"])}
    nk = B.A.norm_name
    rating = {nk(n): r for n, r in zip(d["all_ratings"]["Player"], d["all_ratings"]["RATING"])}
    x["IDS"] = x["GROUP_ID"].str.strip("-").str.split("-").map(lambda l: [int(i) for i in l])
    x = x[x["IDS"].map(lambda l: all(i in names for i in l))].copy()
    x["PLAYERS"] = x["IDS"].map(lambda l: sorted((names[i] for i in l), key=lambda n: -rating.get(nk(n), UNRATED)))
    five = x[x["N"] == 5]
    team = {t: np.average(g["NET_RATING"], weights=g["POSS"].clip(lower=1)) for t, g in five.groupby("TEAM")}
    games = float(d["standings"]["W"].add(d["standings"]["L"]).median())
    # "from here" means groups that can still play: drop any with a player since traded or waived (Gordon in a Denver
    # five after his Dec 17 trade: Muse Dec 19). Team net above still uses every five the team played.
    where = {nk(n): t for n, t in zip(d["roster"]["NAME"], d["roster"]["TEAM"])}
    x = x[[all(where.get(nk(n), t) == t for n in ps) for ps, t in zip(x["PLAYERS"], x["TEAM"])]].copy()
    x["FLOOR"] = x["N"].map(PER_GAME) * games
    x["FLOOR"] = (x["FLOOR"] / 5).round() * 5
    x = x[x["MIN"] >= x["FLOOR"] / 3].copy()                  # a team's own list goes lower, marked as a small sample
    s = x["PLAYERS"].map(lambda l: sum(rating.get(nk(n), UNRATED) for n in l))
    a, b, c = (x["N"].map({n: v[i] for n, v in COEF.items()}) for i in range(3))
    x["EXP"] = a + b * s + c * x["TEAM"].map(team)
    w = x["POSS"] / (x["POSS"] + K)
    x["ADJ"] = w * x["NET_RATING"] + (1 - w) * x["EXP"]
    return x.sort_values("ADJ", ascending=False).reset_index(drop=True)


def short_names(shown, B):
    """{shown name: what the 4- and 5-man rows call him}: his surname, "D. Mitchell" when another player in the lists
    shares it, and the full name when the initial doesn't settle it either (Amen and Ausar Thompson)."""
    from collections import Counter
    shown = set(shown)
    last = {n: B.last_name(n) for n in shown}
    init = {n: f"{n[0]}. {last[n]}" for n in shown}
    n_last, n_init = Counter(last.values()), Counter(init.values())
    return {n: last[n] if n_last[last[n]] == 1 else init[n] if n_init[init[n]] == 1 else n for n in shown}


CSS = """
.lctl{display:flex;flex-wrap:wrap;gap:8px 20px;align-items:center}.lctl>div{display:flex;flex-wrap:wrap;gap:8px}
.lctl .pill[aria-pressed=true]{color:#EEF0F3;border-color:#6EA8FF;background:rgba(110,168,255,.12)}
.lsel{background:#14161B;border:1px solid #23262D;border-radius:999px;color:#EEF0F3;font:inherit;font-size:13px;padding:7px 12px;min-height:34px}
.lsel:focus-visible{outline:2px solid #6EA8FF}
.lrow{display:grid;grid-template-columns:26px minmax(0,1fr) 74px 74px;gap:10px;align-items:center;padding:12px 0;border-bottom:1px solid #1A1C21}
.lrow.h{padding:6px 0;font-size:11px;color:#7C828D}.lrow .r{text-align:right}
.lrow .nm{font-size:15px;line-height:1.4;color:#EEF0F3;font-weight:500}.lrow .nm a:hover{text-decoration:underline}.lrow .nm i{font-style:normal;color:#4A4F59;padding:0 1px 0 5px}
.lrow .meta{font-size:12px;color:#7C828D;line-height:1.5;margin-top:2px}.lrow .v1{font-size:17px;font-weight:700;color:#EEF0F3}.lrow .v2{font-size:14px;color:#A3A8B2}
.lrow .rk{font-size:12px;color:#7C828D}
"""

JS = r"""
const G = __ROWS__, P = __PLAYERS__, FLOOR = __FLOOR__, NOUN = __NOUN__, TEAM = __TEAM__, SUB = __SUB__, $ = id => document.getElementById(id);
let SHOWN = [];              // the rows on screen, best first, for the saved picture
const st = {n: 2, by: "adj", dir: "best", team: "", all: false};
// a row: [size, team, player numbers, minutes, games, adjusted, net, offense, defense, expected]
const COL = {adj: ["Adjusted", r => r[5], 1], net: ["Net rating", r => r[6], 1], off: ["Offense", r => r[7], 1], def: ["Defense", r => r[8], -1],
  exp: ["Vs. expected", r => r[6] - r[9], 1], min: ["Minutes", r => r[3], 1]};
const sg = v => { v = Math.abs(v) < 0.05 ? 0 : v; return (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(1); };
const show = (by, v) => by === "min" ? Math.round(v).toLocaleString("en-US") : by === "off" || by === "def" ? v.toFixed(1) : sg(v);
const esc = s => s.replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"})[c]);
function names(r) {
  const ps = r[2].map(i => P[i]), full = r[0] < 4, last = ps.map(p => p[1]);
  return ps.map(p => { const t = esc(full || last.filter(x => x === p[1]).length > 1 ? p[0] : p[1]); return p[2] ? `<a href="${p[2]}">${t}</a>` : t; }).join("<i>·</i> ");
}
// the headline follows the list: names for pairs and trios, the team for bigger groups, the list's own title otherwise
function head(top) {
  let h = $("ltitle").textContent + (st.team ? "" : " in the NBA"), s = "";
  if (top && st.by === "adj" && st.dir === "best" && !st.team) {
    const l = top[2].map(i => P[i][3]), t = TEAM[top[1]];
    h = st.n < 4 ? `${l.slice(0, -1).join(", ")} and ${l[l.length - 1]} top the NBA’s ${NOUN[st.n]}s` : `The ${t} have the NBA’s top ${NOUN[st.n]}`;
    s = `The ${t} have ${top[6] >= 0 ? "outscored teams" : "been outscored"} by ${Math.abs(top[6]).toFixed(1)} points per 100 possessions with ${st.n === 2 ? "both" : `all ${["three", "four", "five"][st.n - 3]}`} on the floor. `;
  }
  $("lh1").textContent = h; $("lsub").textContent = s + SUB;
}
function draw() {
  const [label, f, good] = COL[st.by], other = st.by === "net" ? "adj" : "net", up = st.dir === "best" ? 1 : -1;
  const floor = FLOOR[st.n], one = st.team && st.team !== "each"; let rows = G.filter(r => r[0] === st.n && (one ? r[1] === st.team : r[3] >= floor)).sort((a, b) => (f(b) - f(a)) * good * up);
  if (st.team === "each") { const seen = new Set(); rows = rows.filter(r => !seen.has(r[1]) && seen.add(r[1])); }
  const cap = st.all || st.team === "each" ? rows.length : 25;
  $("ltitle").textContent = (st.by === "min" ? (up > 0 ? "Most-used " : "Least-used ") : up > 0 ? "Best " : "Worst ") + NOUN[st.n] + "s" + (st.team === "each" ? ", one per team" : st.team ? ", " + TEAM[st.team] : "");
  $("lnote").textContent = one ? `Groups under ${floor} minutes together are marked: their numbers are mostly luck.` : st.team ? `Each team’s ${st.dir === "best" ? "top" : "bottom"} group with at least ${floor} minutes together.` : `${rows.length} groups with at least ${floor} minutes together.`;
  if (!st.team) { const t = new Set(rows.map(r => r[1])).size; if (t < 30) $("lnote").textContent += ` They come from ${t} teams; the other ${30 - t} don’t have one yet.`; }
  $("lwhy").hidden = st.by !== "adj";
  head(rows[0]); SHOWN = rows; $("savetop").hidden = !rows.length;
  $("lrows").innerHTML = `<div class="lrow h"><span>#</span><span>Group</span><span class="r">${label}</span><span class="r">${COL[other][0]}</span></div>` +
    rows.slice(0, cap).map((r, i) => `<div class="lrow"><span class="num rk">${i + 1}</span><div><div class="nm">${names(r)}</div><div class="meta">${r[1]} · ${Math.round(r[3]).toLocaleString("en-US")} min in ${r[4]} games` +
      `${r[3] < floor ? " · small sample" : ""}<br>Offense ${r[7].toFixed(1)} · Defense ${r[8].toFixed(1)}<br>${sg(r[6] - r[9])} vs. expected</div></div>` +
      `<span class="num r v1">${show(st.by, f(r))}</span><span class="num r v2">${show(other, COL[other][1](r))}</span></div>`).join("") +
    (rows.length ? "" : `<p class="sub">No group has played enough together yet.</p>`);
  $("lmore").hidden = rows.length <= cap; $("lmore").textContent = `Show all ${rows.length}`;
  document.querySelectorAll("[data-n]").forEach(b => b.setAttribute("aria-pressed", +b.dataset.n === st.n));
  document.querySelectorAll("[data-dir]").forEach(b => { b.setAttribute("aria-pressed", b.dataset.dir === st.dir); if (st.by === "min") b.textContent = b.dataset.dir === "best" ? "Most" : "Least"; else b.textContent = b.dataset.dir === "best" ? "Best" : "Worst"; });
  $("lby").value = st.by; $("lteam").value = st.team;
  const u = new URLSearchParams();
  if (st.n !== 2) u.set("n", st.n); if (st.by !== "adj") u.set("by", st.by); if (st.dir !== "best") u.set("show", st.dir); if (st.team) u.set("team", st.team);
  history.replaceState(null, "", location.pathname + (u.size ? "?" + u : ""));
}
const WHAT = {adj: "Adjusted net rating: our best guess from here at how many points per 100 possessions they outscore teams by.",
  net: "Points scored minus points allowed per 100 possessions with the group on the floor.", off: "Points scored per 100 possessions with the group on the floor.",
  def: "Points allowed per 100 possessions with the group on the floor.", exp: "Net rating above or below what the players’ ratings predict, per 100 possessions.",
  min: "Minutes played together this season."};
// Save image: the first ten groups on screen, under the page's own headline
function topLineups() {
  const [label, f] = COL[st.by], small = st.n < 4, flat = st.by === "off" || st.by === "def", other = st.by === "net" ? "adj" : "net", sn = i => small && st.n === 2 ? P[i][0] : P[i][1];
  return topImage({race: "NBA lineups", head: $("lh1").textContent + ({net: " by net rating", off: " on offense", def: " on defense", exp: " vs. expected"}[st.by] || ""), sub: WHAT[st.by], accent: "#6EA8FF", through: "Games through __THROUGH__", unit: label, flat,
    cols: st.n === 2 ? ["Minutes"] : [], rows: SHOWN.slice(0, 10).map(r => ({name: r[2].map(sn).join(st.n === 2 ? " + " : " · "), team: r[1], v: show(st.by, f(r)), val: Math.abs(f(r)),
      more: st.n === 2 ? [Math.round(r[3]).toLocaleString("en-US")] : []}))});
}
$("savetop").onclick = function () { saveButton(this, "lineups", () => [topLineups(), "nba-" + NOUN[st.n].replace(/ /g, "-") + "s.png"]); };
document.querySelectorAll("[data-n]").forEach(b => b.onclick = () => { st.n = +b.dataset.n; st.all = false; draw(); });
document.querySelectorAll("[data-dir]").forEach(b => b.onclick = () => { st.dir = b.dataset.dir; st.all = false; draw(); });
$("lby").onchange = e => { st.by = e.target.value; st.all = false; draw(); };
$("lteam").onchange = e => { st.team = e.target.value; st.all = false; draw(); };
$("lmore").onclick = () => { st.all = true; draw(); };
const u0 = new URLSearchParams(location.search);
if (NOUN[u0.get("n")]) st.n = +u0.get("n");
if (COL[u0.get("by")]) st.by = u0.get("by");
if (u0.get("show") === "worst") st.dir = "worst";
if (u0.get("team") === "each" || G.some(r => r[1] === u0.get("team"))) st.team = u0.get("team");
draw();
"""


SUB = "Every pair, trio, 4-man group and 5-man lineup that plays real minutes, ranked every night."


def page(d, B, master):
    x = d["lineups"] if d.get("lineups") is not None else table(d, B, master)
    nk = B.A.norm_name
    idx, players = {}, []
    for l in x["PLAYERS"]:
        for n in l:
            if n not in idx:
                disp = B.ACCENTS.get(B.show(n), B.show(n))
                idx[n] = len(players)
                players.append([disp, "", B.PLAYER_FILES.get(nk(n), ""), B.last_name(disp)])
    short = short_names([q[0] for q in players], B)
    for q in players:
        q[1] = short[q[0]]
    rows = [[int(r.N), r.TEAM, [idx[n] for n in r.PLAYERS], round(float(r.MIN), 1), int(r.GP), round(float(r.ADJ), 2), round(float(r.NET_RATING), 1),
             round(float(r.OFF_RATING), 1), round(float(r.DEF_RATING), 1), round(float(r.EXP), 2)] for r in x.itertuples()]
    floor = {int(n): int(f) for n, f in x.groupby("N")["FLOOR"].first().items()}
    ranked = x[x["MIN"] >= x["FLOOR"]]
    top = {n: g.iloc[0] for n, g in ranked.groupby("N")}
    last = lambda n: players[idx[n]][3]
    join = lambda l: ", ".join(l[:-1]) + " and " + l[-1]
    pair = top[2]
    h = f"{last(pair.PLAYERS[0])} and {last(pair.PLAYERS[1])} top the NBA’s pairs"
    sub = (f"The {B.team_name(pair.TEAM)} have outscored teams by {pair.NET_RATING:.1f} points per 100 possessions with both on the floor. "
           if pair.NET_RATING > 0 else "") + SUB
    pairs = ranked[ranked["N"] == 2].head(3)                  # x is sorted best first
    card = {"tiles": [[" + ".join(last(q) for q in r.PLAYERS), f"{r.ADJ:+.1f}", "#6EA8FF" if i == 0 else None] for i, r in enumerate(pairs.itertuples())]}
    through = pd.Timestamp(x["THROUGH"].iloc[0])
    js = lambda v: json.dumps(v, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    script = JS
    for k, v in (("__ROWS__", js(rows)), ("__PLAYERS__", js(players)), ("__FLOOR__", js(floor)), ("__NOUN__", js(NOUN)), ("__SUB__", js(SUB)),
                 ("__THROUGH__", B.day(through)), ("__TEAM__", js({t: B.team_name(t) for t in x["TEAM"].unique()}))):
        script = script.replace(k, v)
    sizes = "".join(f'<button type="button" class="pill" data-n="{n}" aria-pressed="false">{NAMES[n]}</button>' for n in NAMES)
    teams = "".join(f'<option value="{t}">{B.e(B.team_name(t))}</option>' for t in sorted(x["TEAM"].unique(), key=B.team_name))
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
{B.share_meta(h, sub, FILE, eyebrow="Adjusted net rating", card=card)}
<title>Best NBA Lineups {B.SEASON}: Pairs, Trios and 5-Man Units · Nothing But Numbers</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&amp;family=JetBrains+Mono:wght@500&amp;display=swap" rel="stylesheet">
<style>{B.CSS}{CSS}
@media (max-width:600px){{h1{{font-size:34px !important;line-height:1.08}}.lrow{{grid-template-columns:24px minmax(0,1fr) 58px 54px;gap:8px}}.lrow .v1{{font-size:16px}}.lrow .v2{{font-size:13px}}}}</style>
</head>
<body>
<div class="page"><div class="wrap">
{B.nav("lineups")}
<header class="hero" style="display: flex; flex-direction: column; gap: 14px">
<div style="font-size: 12px; letter-spacing: 0.12em; text-transform: uppercase; color: {B.DIM}">Lineups · {B.SEASON} · games through {B.day(through)}</div>
<h1 id="lh1">{B.e(h)}</h1>
<p id="lsub" style="margin: 0; font-size: 19px; line-height: 1.5; max-width: 720px; color: {B.MUTED}">{B.e(sub)}</p>
<div style="display: flex; gap: 10px; flex-wrap: wrap">{B.share_button()}{B.save_button()}</div>
</header>
<section style="max-width: 820px; display: flex; flex-direction: column; gap: 14px">
<div class="lctl"><div role="group" aria-label="Group size">{sizes}</div>
<div><button type="button" class="pill" data-dir="best">Best</button><button type="button" class="pill" data-dir="worst">Worst</button></div>
<div><select id="lby" class="lsel" aria-label="Rank by"><option value="adj">By adjusted rating</option><option value="net">By net rating</option><option value="off">By offense</option><option value="def">By defense</option><option value="exp">By vs. expected</option><option value="min">By minutes</option></select>
<select id="lteam" class="lsel" aria-label="Team"><option value="">All teams</option><option value="each">One per team</option>{teams}</select></div></div>
<div><h2 id="ltitle" aria-live="polite"></h2><div class="sub" id="lnote"></div>
<div class="sub" id="lwhy" style="margin-top: 6px">Adjusted is our best guess from here, mostly from the players’ ratings, because results in this few minutes are mostly luck. So a group can rank high with a poor net rating.</div></div>
<div id="lrows"></div>
<div><button type="button" class="pill" id="lmore" hidden></button></div>
<p class="sub" style="margin: 0; line-height: 1.6"><b style="color: {B.INK}">Net rating</b> is points scored minus points allowed per 100 possessions with the group on the floor.
<b style="color: {B.INK}">Adjusted</b> is our best guess at how the group does from here: what its players' ratings and its team predict, moved toward its own results as it plays more.
<b style="color: {B.INK}">Vs. expected</b> is how far its net rating has been above or below that prediction. Treat it as what has happened, not what will: in past seasons most of it faded.
<a href="method.html#m-lineups" style="text-decoration: underline">How this works</a>.</p>
</section>
<footer style="font-size: 12px; color: {B.DIM}; line-height: 1.6; border-top: 1px solid {B.LINE}; padding-top: 20px">
Lineup stats from NBA.com. Games through {B.day(through)}.</footer>
</div></div>
<script>{B.top_js()}{script}</script>
</body>
</html>
"""
