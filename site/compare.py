"""compare.html: two players side by side, with a link that reopens the same pair (?a=luka-doncic&b=nikola-jokic).

Everyone with a player page can be picked. The page carries every player's numbers and draws the pair in the browser.
The headline goes by wins added per 82 games played, the same order as the Players page, and says so when the one who
rates higher per possession isn't the one who has been worth more. Every number is the one his player page, the skill
lists, the awards page or the contracts page shows. Built by build_awards.main(), which passes itself in as B.
"""
import json

import pandas as pd

FILE = "compare.html"
A_COL, B_COL = "#6EA8FF", "#FFB547"          # the site's two-player colors (the MVP chart's)
SKILL_TOP = 50                               # a skill is shown when either player is this high on its list
# key, label, format, which way is better (1 higher, -1 lower, 0 neither)
OVERALL = [("per82", "Wins added per 82 games", "one", 1), ("rating", "Rating", "signed", 1), ("off", "Offense", "signed", 1),
           ("def", "Defense", "signed", 1), ("wins", "Wins added so far", "one", 1), ("gp", "Games", "int", 0),
           ("min", "Minutes a game", "one", 0)]
BOX = [("PTS", "Points", "one", 1), ("REB", "Rebounds", "one", 1), ("AST", "Assists", "one", 1), ("STL", "Steals", "one", 1),
       ("BLK", "Blocks", "one", 1), ("TOV", "Turnovers (fewer is better)", "one", -1)]
SHOOT = [("TS_PCT", "True shooting %", "pct", 1), ("FG_PCT", "Field goal %", "pct", 1), ("FG3_PCT", "Three-point %", "pct", 1),
         ("FG3M", "Threes made", "one", 1), ("FT_PCT", "Free throw %", "pct", 1), ("FTA", "Free throw attempts", "one", 1)]
QUAL = {"TS_PCT": ("FGA", 5.0), "FG_PCT": ("FGA", 5.0), "FG3_PCT": ("FG3A", 2.0), "FT_PCT": ("FTA", 1.5)}   # as the Players page
MONEY = [("salary", "Salary this season", "money", 0), ("owed", "Owed over the deal", "money", 0), ("thru", "Signed through", "text", 0),
         ("value", "Contract value", "smoney", 1)]
TRY = ["MVP", "Rookie of the Year", "Defensive Player of the Year", "Most Improved (win)", "Sixth Man of the Year"]


def _ranks(s, better=1):
    """0-100: the share of the list he's ahead of (ties share), None where there's no number."""
    r = s.rank(ascending=better > 0, method="average")
    n = s.notna().sum()
    return ((r - 1) / max(n - 1, 1) * 100).round()


def data(d, B, master):
    """(rows, players): rows = [[group, note, [[key, label, format, better, link], ...]], ...]; a player = [slug, name,
    last name, team, page, values, bars], both lists in the rows' order. A bar of -1: too few attempts or games to rank."""
    import player_pages as PP
    import skills as SK
    nk = B.A.norm_name
    ctx = PP.context(d, B, master)
    m = master.reset_index() if isinstance(master.index, pd.MultiIndex) else master
    m = m[(m["SEASON"] == B.SEASON) & (m["SEASON_TYPE"] == "Regular Season")].sort_values("GP").drop_duplicates("PLAYER_ID", keep="last")
    box = {nk(r["PLAYER_NAME"]): r for r in m.to_dict("records")}
    p = d["players"].copy()
    p["KEY"] = p["Player"].map(nk)
    p = p.drop_duplicates("KEY").set_index("KEY")
    p["per82"] = p["WINS"] / p["GP"].clip(lower=1) * 82
    p = p.rename(columns={"RATING": "rating", "O_RATING": "off", "D_RATING": "def", "WINS": "wins", "GP": "gp", "MIN": "min"})
    bars = {}
    for key, _, _, better in OVERALL + BOX + SHOOT:
        s = p[key].astype(float)
        if key in QUAL:
            s = s.where(p[QUAL[key][0]] >= QUAL[key][1])
        bars[key] = _ranks(s, better or 1).to_dict()
    boards = {}
    for slug, t in SK.boards(d, B, master).items():
        t = t.assign(KEY=t["Player"].map(nk), N=range(1, len(t) + 1)).drop_duplicates("KEY").set_index("KEY")
        boards[slug] = (t["N"].to_dict(), _ranks(-t["N"]).to_dict())
    races = PP.WINNER_RACES + PP.TEAM_RACES_
    now = d["hist"][d["hist"]["DATE"] == ctx["today"]]
    chance = {(nk(r.Player), r.AWARD): float(r.CHANCE) for r in now.itertuples() if r.AWARD in races}
    nval = max(ctx["n_contracts"] - 1, 1)
    label = {**PP.FULL, "Rookie of the Year": "Rookie of the Year"}
    rows = [["Overall", f"Wins added: his rating times his minutes. Rating: points per 100 possessions over an average player", [list(x) + [""] for x in OVERALL]],
            ["Per game", "", [list(x) + [""] for x in BOX]],
            ["Shooting", "Gray: too few attempts to rank", [list(x) + [""] for x in SHOOT]],
            ["Skills", f"Where he ranks in the league. Shown when either is in the top {SKILL_TOP}",
             [["s:" + s[0], s[1], "ord", -1, SK.path(s[0])] for s in SK.SKILLS]],
            ["Award chances", "Here the bars are the chances themselves", [["r:" + a, label.get(a, a), "chance", 1, ""] for a in races]],
            ["Contract", "Value: what he's projected to be worth over the deal, minus what he's owed", [list(x) + [""] for x in MONEY]]]
    keys = [r[0] for g in rows for r in g[2]]
    rnd = lambda v: round(v) if abs(v) >= 9.95 else round(v, 1)
    num = lambda v, k=3: None if v is None or pd.isna(v) else round(float(v), k)
    players = []
    for key, who in PP.roster(d, B).items():
        if who.get("extra"):                         # stats only: no rating or contract to compare
            continue
        v, q = {}, {}
        rated = key in p.index
        src = p.loc[key].to_dict() if rated else {}
        raw = box.get(key)
        if not rated and raw is not None:            # played, but not enough to be rated: his numbers, unranked
            src = {**{k: raw.get(k) for k, *_ in BOX + SHOOT}, "gp": raw["GP"], "min": raw["MIN"]}
        for k, _, f, better in OVERALL + BOX + SHOOT:
            v[k] = num(src.get(k))
            if f in ("one", "signed") and v[k] is not None:    # rounded here from the full number, like every other page
                v[k] = round(float(src[k]), 1)
            b = bars[k].get(key)
            q[k] = None if v[k] is None or k in ("gp", "min") else -1 if b is None or pd.isna(b) else int(b)
        for s, (rk, br) in boards.items():
            v["s:" + s], q["s:" + s] = rk.get(key), int(br[key]) if key in br else None
        for a in races:
            c = chance.get((key, a), 0.0)
            v["r:" + a], q["r:" + a] = round(c, 3) or None, round(c * 100)
        c = ctx["contracts"].get(key)
        if c is not None:
            owed = rnd(c["OWED_FULL_M"])
            yrs = ctx["years"].get(key)
            first = yrs[yrs["SEASON"] == B.SEASON]["Salary"] if yrs is not None else []
            v["salary"] = num(first.iloc[0] / 1e6, 2) if len(first) else num(c["SALARY_NOW_M"], 2)
            v["owed"], v["thru"] = num(owed, 2), str(c["THROUGH"])
            v["value"] = num(rnd(c["WORTH_FULL_M"] + c["RESIGN_M"]) - owed, 2)
            q["value"] = round(100 * (ctx["n_contracts"] - ctx["value_rank"][key]) / nval)
        disp = B.show(who["name"])
        disp = B.ACCENTS.get(disp, disp)
        players.append([PP.slug(disp), disp, B.last_name(disp), who["team"], PP.page_path(disp),
                        [v.get(k) for k in keys], [q.get(k) for k in keys]])
    players.sort(key=lambda x: (x[5][0] is None, -(x[5][0] or 0), x[1]))      # best first: the order search suggests them in
    by = {nk(x[1]): x[0] for x in players}
    tries = []
    for a in TRY:
        top = [by.get(nk(n)) for n in now[now["AWARD"] == a].sort_values("CHANCE", ascending=False)["Player"].head(2)]
        if len(top) == 2 and all(top):
            tries.append([B.CHANGE_RACES.get(a, a), *top])      # no " race": shorter buttons wrap better on phones (Dec 27)
    return rows, players, tries


CSS = """
.page{overflow:clip}
.cpick{display:grid;grid-template-columns:minmax(0,1fr) auto minmax(0,1fr);gap:10px;align-items:center;max-width:720px}
.cbox{position:relative;min-width:0}
.cbox input{width:100%;box-sizing:border-box;background:#14161B;border:1px solid #23262D;border-bottom:3px solid var(--c);border-radius:8px;color:#EEF0F3;font:inherit;font-size:16px;padding:11px 12px;text-overflow:ellipsis}
.clist{position:absolute;top:calc(100% + 4px);z-index:40;width:max(100%,260px);background:#14161B;border:1px solid #2E323B;border-radius:8px;padding:6px;box-sizing:border-box;box-shadow:0 8px 28px rgba(0,0,0,.5)}
.clist[hidden]{display:none}.cbox.b .clist{right:0}
.clist button{all:unset;box-sizing:border-box;width:100%;cursor:pointer;display:flex;justify-content:space-between;gap:12px;padding:10px;border-radius:6px;font-size:15px;color:#EEF0F3}
.clist button.on,.clist button:hover{background:#23262D}.clist button span+span{color:#969CA7;font-size:12px}
.cswap{all:unset;cursor:pointer;color:#A3A8B2;font-size:18px;width:40px;height:40px;text-align:center;border-radius:8px}.cswap:hover{color:#EEF0F3}
.cswap:focus-visible,.clist button:focus-visible{outline:2px solid #6EA8FF}
.ctry{display:flex;flex-wrap:wrap;gap:8px;padding-bottom:4px}.ctry::-webkit-scrollbar{display:none}.ctry .pill{white-space:nowrap;flex:none}
.cmp{max-width:720px;display:flex;flex-direction:column}
.chead{position:sticky;top:0;z-index:10;background:#0C0D10;display:grid;grid-template-columns:1fr 1fr;gap:16px;padding:12px 0;border-bottom:1px solid #23262D}
@media (min-width:900px){.chead{top:52px}}
.chead>div{min-width:0}.chead>div:last-child{text-align:right}.chead a{font-size:17px;font-weight:700;color:#EEF0F3}.chead .key{width:22px;height:4px;border-radius:2px;margin:0 0 6px;display:block}
.chead>div:last-child .key{margin-left:auto}
.cgrp{padding:26px 0 6px;display:flex;flex-direction:column;gap:3px}
.crow{display:grid;grid-template-columns:78px minmax(0,1fr) 78px;gap:12px;align-items:center;padding:9px 0;border-bottom:1px solid #1A1C21}
.crow .num{font-size:16px;color:#969CA7;white-space:nowrap}.crow .num:last-child{text-align:right}.crow .num.win{color:#EEF0F3;font-weight:700}.crow .num.even{color:#C9CDD5}
.clab{text-align:center;font-size:13px;color:#A3A8B2;line-height:1.3}.clab a{text-decoration:underline;text-decoration-color:rgba(163,168,178,.35);text-underline-offset:3px}
.cbars{display:grid;grid-template-columns:1fr 1fr;gap:2px;margin-top:6px;height:5px}.cbars i{display:block;height:5px;background:#1A1C21;position:relative;overflow:hidden}
.cbars i b{position:absolute;top:0;bottom:0}.cbars i:first-child{border-radius:3px 0 0 3px}.cbars i:last-child{border-radius:0 3px 3px 0}
.cbars i:first-child b{right:0}.cbars i:last-child b{left:0}
"""

JS = r"""
const ROWS = __ROWS__, P = __PLAYERS__, RATED = __RATED__;
const $ = id => document.getElementById(id), COL = {a: "__A__", b: "__B__"};
const by = Object.fromEntries(P.map((p, i) => [p[0], i]));
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"})[c]);
const fold = s => s.normalize("NFD").replace(/[̀-ͯ]/g, "").toLowerCase();
const KEYS = ROWS.flatMap(g => g[2].map(r => r[0])), at = Object.fromEntries(KEYS.map((k, i) => [k, i]));
const neg = s => s.replace("-", "−"), zero = (v, n) => Math.abs(v) < 0.5 / 10 ** n ? 0 : v;
const cash = v => { const a = Math.abs(v); return "$" + a.toFixed(a >= 9.95 ? 0 : 1) + "M"; };
const FMT = {
  one: v => neg(zero(v, 1).toFixed(1)), int: v => String(Math.round(v)), pct: v => (v * 100).toFixed(1), text: v => esc(v),
  signed: v => { v = zero(v, 1); return (v > 0 ? "+" : "") + neg(v.toFixed(1)); },
  money: cash, smoney: v => (v >= 0 ? "+" : "−") + cash(v),
  ord: v => v + (v % 100 > 10 && v % 100 < 14 ? "th" : ({1: "st", 2: "nd", 3: "rd"})[v % 10] || "th"),
  chance: v => v < 0.01 ? "<1%" : v >= 0.995 ? ">99%" : Math.round(v * 100) + "%",
};
const pair = {a: 0, b: 1};
const val = (s, k) => P[pair[s]][5][at[k]], txt = (f, v) => v == null ? "—" : FMT[f](v);
const nm = s => { const x = P[pair[s]], y = P[pair[s === "a" ? "b" : "a"]]; return x[2] === y[2] ? x[1] : x[2]; };

// What the numbers say, in two lines. By wins added per 82 games played: how good he is and how much he plays.
function verdict() {
  const va = val("a", "per82"), vb = val("b", "per82"), g = {a: val("a", "gp"), b: val("b", "gp")};
  const out = ["a", "b"].filter(s => val(s, "per82") == null);
  if (out.length) {
    const who = out.map(nm).join(" and ");
    return [`${nm("a")} vs. ${nm("b")}`, `${who} ${out.length > 1 ? "haven’t" : "hasn’t"} played enough this season to be rated, so there’s no call on who has been better. ${RATED}`];
  }
  const w = va >= vb ? "a" : "b", l = w === "a" ? "b" : "a", gap = Math.abs(va - vb), f = FMT.one, sg = FMT.signed;
  const head = gap < 0.5 ? `${nm("a")} and ${nm("b")} have been about even this season`
    : `${nm(w)} has been ${gap < 2 ? "a little " : ""}better than ${nm(l)} this season`;
  const line = [`By wins added per 82 games: ${nm(w)} adds ${f(val(w, "per82"))} a season, ${nm(l)} ${f(val(l, "per82"))}.`];
  const rw = val(w, "rating"), rl = val(l, "rating");
  if (rl - rw >= 0.3) line.push(`${nm(l)} rates higher per possession (${sg(rl)} to ${sg(rw)}), but ${nm(w)} plays more: ${f(val(w, "min"))} minutes a game to ${f(val(l, "min"))}.`);
  else {
    const lead = k => { const x = val("a", k) - val("b", k); return Math.abs(x) < 0.3 ? null : x > 0 ? "a" : "b"; };
    const o = lead("off"), d = lead("def"), by2 = (s, k) => { const z = s === "a" ? "b" : "a"; return `${sg(val(s, k))} to ${sg(val(z, k))}`; };
    if (o && d && o === d) line.push(`${nm(o)} is ahead on both offense (${by2(o, "off")}) and defense (${by2(o, "def")}).`);
    else if (o && d) line.push(`${nm(o)} is ahead on offense (${by2(o, "off")}), ${nm(d)} on defense (${by2(d, "def")}).`);
    else if (o) line.push(`The gap is on offense: ${nm(o)} is ahead ${by2(o, "off")}, and their defense is about even.`);
    else if (d) line.push(`The gap is on defense: ${nm(d)} is ahead ${by2(d, "def")}, and their offense is about even.`);
  }
  const few = g.a < 0.7 * g.b ? "a" : g.b < 0.7 * g.a ? "b" : null;
  if (few) line.push(`${nm(few)} has played only ${g[few]} games, so his numbers are less certain.`);
  return [head, line.join(" ")];
}

function draw() {
  const A = P[pair.a], Z = P[pair.b], [h, sub] = verdict();
  $("ch").textContent = h; $("cs").textContent = sub;
  $("ia").value = A[1]; $("ib").value = Z[1];
  const who = (p, s) => `<div><span class="key" style="background:${COL[s]}"></span><a href="${p[4]}">${esc(p[1])}</a> <span class="sub">${p[3]}</span></div>`;
  let out = `<div class="chead">${who(A, "a")}${who(Z, "b")}</div><div class="sub" style="padding-top:12px">Bars show league rank, not size: two players near the top both look almost full, however far apart their numbers are.</div>`;
  for (const [title, note, rows] of ROWS) {
    const body = rows.map(([k, label, f, better, link]) => {
      const i = at[k], x = A[5][i], y = Z[5][i], qx = A[6][i], qy = Z[6][i];
      if (x == null && y == null) return "";
      if (f === "ord" && !((x && x <= __TOP__) || (y && y <= __TOP__))) return "";
      if (f === "chance" && Math.max(x || 0, y || 0) < 0.01) return "";
      const tx = txt(f, x), ty = txt(f, y);
      let w = "";                                     // judged on the numbers as shown, so a tie on the page is a tie
      if (better && qx !== -1 && qy !== -1) {
        if (f === "ord" || f === "chance") w = tx === ty ? "even" : x == null ? "b" : y == null ? "a" : (x - y) * better > 0 ? "a" : "b";
        else if (x != null && y != null) w = tx === ty ? "even" : (x - y) * better > 0 ? "a" : "b";
      }
      const c = s => w === s ? "win" : w === "even" || !better ? "even" : "";
      const bar = (q, s) => `<i>${q > 0 ? `<b style="width:${q}%;background:${COL[s]}"></b>` : ""}</i>`;
      const bars = (qx != null && qx >= 0) || (qy != null && qy >= 0) ? `<div class="cbars" aria-hidden="true">${bar(qx, "a")}${bar(qy, "b")}</div>` : "";
      return `<div class="crow"><span class="num ${c("a")}">${tx}</span><div class="clab">${link ? `<a href="${link}">${label}</a>` : label}${bars}</div><span class="num ${c("b")}">${ty}</span></div>`;
    }).join("");
    if (body) out += `<div class="cgrp"><h2>${title}</h2>${note ? `<div class="sub">${note}</div>` : ""}</div>${body}`;
  }
  $("cmp").innerHTML = out;
  document.title = `${A[1]} vs. ${Z[1]}: ${document.title.split(": ").pop()}`;
  history.replaceState(null, "", `?a=${A[0]}&b=${Z[0]}`);
}

function choose(s, i) {
  const o = s === "a" ? "b" : "a";
  if (pair[o] === i) pair[o] = pair[s];               // picked the other one: trade places
  pair[s] = i; draw();
  if (window.goatcounter && goatcounter.count) {       // which pair (names only, A-Z so either order counts as one)
    const pr = "compare/" + [P[pair.a][1], P[pair.b][1]].sort().join(" vs ");
    goatcounter.count({path: pr, title: pr, event: true});
  }
}

for (const s of ["a", "b"]) {
  const q = $("i" + s), box = $("l" + s);
  let hits = [], on = 0;
  const close = () => { box.hidden = true; q.setAttribute("aria-expanded", "false"); q.value = P[pair[s]][1]; };
  const show = () => {
    const v = fold(q.value.trim());
    hits = P.map((p, i) => i).filter(i => { const n = fold(P[i][1]); return !v || n.startsWith(v) || n.split(/[ .'-]+/).some(w => w.startsWith(v)); }).slice(0, 7);
    on = 0; paint();
    box.hidden = false; q.setAttribute("aria-expanded", "true");
  };
  const paint = () => {
    box.innerHTML = hits.length ? hits.map((i, j) => `<button type="button" tabindex="-1" role="option" aria-selected="${j === on}" class="${j === on ? "on" : ""}" data-i="${i}"><span>${esc(P[i][1])}</span><span>${P[i][3]}</span></button>`).join("")
      : `<div class="sub" style="padding:10px">No player by that name</div>`;
  };
  const take = i => { pair[s] === i ? 0 : choose(s, i); close(); q.blur(); };
  q.addEventListener("focus", () => { q.value = ""; show(); });
  q.addEventListener("input", show);
  q.addEventListener("blur", () => setTimeout(close, 0));
  q.addEventListener("keydown", ev => {
    if (ev.key === "Enter" && hits.length) { ev.preventDefault(); take(hits[on]); }
    else if (ev.key === "Escape") q.blur();
    else if ((ev.key === "ArrowDown" || ev.key === "ArrowUp") && hits.length) { ev.preventDefault(); on = (on + (ev.key === "ArrowDown" ? 1 : hits.length - 1)) % hits.length; paint(); }
  });
  box.addEventListener("pointerdown", ev => ev.preventDefault());      // keep the focus, so the tap lands before the list closes
  box.addEventListener("click", ev => { const b = ev.target.closest("button"); if (b) take(+b.dataset.i); });
}
$("swap").onclick = () => { [pair.a, pair.b] = [pair.b, pair.a]; draw(); };
document.querySelectorAll("[data-try]").forEach(b => b.onclick = () => { const [x, y] = b.dataset.try.split("|"); pair.a = by[x]; pair.b = by[y]; draw(); });
$("cshare").onclick = async () => {
  const b = $("cshare"), label = b.textContent;
  if (window.goatcounter && goatcounter.count) goatcounter.count({path: "share/compare", title: "share/compare", event: true});
  if (navigator.share && matchMedia("(pointer: coarse)").matches) {
    try { await navigator.share({title: document.title, text: $("ch").textContent, url: location.href}); } catch (e) {}
    return;
  }
  try { await navigator.clipboard.writeText(location.href); b.textContent = "Link copied"; } catch (e) { prompt("Copy this link", location.href); }
  setTimeout(() => b.textContent = label, 2000);
};
// the pair in the address; with one name, the player ranked next to him
const u = new URLSearchParams(location.search), a0 = by[u.get("a")], b0 = by[u.get("b")];
if (a0 != null && b0 != null && a0 !== b0) { pair.a = a0; pair.b = b0; }
else if (a0 != null) { pair.a = a0; pair.b = a0 ? a0 - 1 : 1; }
else if (b0 != null) { pair.b = b0; pair.a = b0 ? b0 - 1 : 1; }
else { pair.a = by["__DA__"]; pair.b = by["__DB__"]; }
draw();
"""


def page(d, B, master):
    rows, players, tries = data(d, B, master)
    names = {x[0]: x for x in players}
    da, db = (tries[0][1], tries[0][2]) if tries else (players[0][0], players[1][0])
    js = lambda x: json.dumps(x, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    n_rated = len(d["players"])
    script = JS
    for k, v in (("__ROWS__", js(rows)), ("__PLAYERS__", js(players)), ("__RATED__", js("It takes half a team’s games and 10 minutes a game.")),
                 ("__A__", A_COL), ("__B__", B_COL), ("__TOP__", str(SKILL_TOP)), ("__DA__", da), ("__DB__", db)):
        script = script.replace(k, v)
    pills = "".join(f'<button type="button" class="pill" data-try="{x}|{y}">{B.e(lab)}: {B.e(names[x][2])}–{B.e(names[y][2])}</button>' for lab, x, y in tries)
    h = "Compare any two NBA players"
    sub = (f"{names[da][1]} or {names[db][1]}? Ratings, stats, shooting, skills, award chances and contracts for any two players, "
           "side by side, updated every night.")
    box = lambda s, who, col: (f'<div class="cbox {s}" style="--c: {col}"><input id="i{s}" type="text" role="combobox" aria-expanded="false" aria-controls="l{s}" '
                               f'aria-label="{who} player" placeholder="Type a name" autocomplete="off" autocorrect="off" spellcheck="false" enterkeyhint="go">'
                               f'<div id="l{s}" class="clist" role="listbox" hidden></div></div>')
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
{B.share_meta(h, sub, FILE, eyebrow="Player comparison")}
<title>Compare NBA Players {B.SEASON} · Nothing But Numbers</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&amp;family=JetBrains+Mono:wght@500&amp;display=swap" rel="stylesheet">
<style>{B.CSS}{CSS}
@media (max-width:600px){{h1{{font-size:34px !important;line-height:1.08}}.crow{{grid-template-columns:68px minmax(0,1fr) 68px;gap:8px}}.crow .num{{font-size:15px}}.wrap{{gap:28px}}.cpick{{gap:2px}}.cswap{{width:32px}}.cbox input{{padding:11px 9px}}}}</style>
</head>
<body>
<div class="page"><div class="wrap">
{B.nav("compare")}
<header class="hero" style="display: flex; flex-direction: column; gap: 16px">
<div style="font-size: 12px; letter-spacing: 0.12em; text-transform: uppercase; color: {B.DIM}">Compare players · {B.SEASON} · games through {B.day(d['today'])}</div>
<div class="cpick">{box("a", "First", A_COL)}<button id="swap" class="cswap" aria-label="Swap sides" title="Swap sides">⇄</button>{box("b", "Second", B_COL)}</div>
<div class="ctry" aria-label="Pairs to try">{pills}</div>
<h1 id="ch" aria-live="polite">{B.e(h)}</h1>
<p id="cs" style="margin: 0; font-size: 17px; line-height: 1.5; max-width: 720px; color: {B.MUTED}">{B.e(sub)}</p>
<div><button type="button" id="cshare" style="cursor: pointer; font: inherit; font-size: 13px; color: {B.INK}; background: transparent; border: 1px solid {B.LINE}; border-radius: 999px; padding: 8px 14px">↗ Share this comparison</button></div>
</header>
<section class="cmp" id="cmp" style="border-top: 0; padding-top: 0"></section>
<p class="sub" style="max-width: 720px; line-height: 1.6; margin: 0">Bars show where each player ranks: full is the best in the league, empty the worst, among the {n_rated} players with half their
team's games and 10 minutes a game (contracts: everyone under contract). White is the better number of the two. “Better” goes by wins added per 82 games played, the same
order as the <a href="players.html" style="text-decoration: underline">Players page</a>, and is about this season only.</p>
<footer style="font-size: 12px; color: {B.DIM}; line-height: 1.6; border-top: 1px solid {B.LINE}; padding-top: 20px">
Stats from NBA.com; contracts from public contract data. Games through {B.day(d['today'])}.</footer>
</div></div>
<script>{script}</script>
</body>
</html>
"""
