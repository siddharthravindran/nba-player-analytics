"""stats.html: the league leaders in every All stats number, and the full ranked list behind each one.

The page itself holds the top five in all of them (so it reads without JavaScript, and search engines see it);
stats.json holds the full lists, fetched when a fan opens one. The numbers, minimums and ranks are the player pages'
own (all_stats.prepare), so the three places that rank a player (here, his page, Ask) can't disagree.
"""
from pathlib import Path
import json
import re

import pandas as pd

import all_stats as S

FILE, DATA = "stats.html", "stats.json"
SHOWN = 5
SHORT = {"Usage: share of team plays he finishes": "Usage", "Assist rate: teammates' baskets he assists": "Assist rate",
         "Open threes (defender 4+ feet away)": "Open threes", "Contested threes (defender within 4 feet)": "Contested threes"}
WHAT = {"Usage: share of team plays he finishes": "Share of his team's plays he finishes",
        "Assist rate: teammates' baskets he assists": "Share of teammates' baskets he assists",
        "Open threes (defender 4+ feet away)": "Defender 4+ feet away", "Contested threes (defender within 4 feet)": "Defender within 4 feet",
        "Hockey assists": "The pass before the assist", "Net rating, on minus off": "Team's points per 100 with him, minus without him. Noisy: the off-court sample is small for starters, and it reflects teammates too",
        "Points allowed per 100, on minus off": "Lowest first: his team allows fewer with him on. Noisy: big gaps like -30 usually mean few minutes without him, and it reflects teammates too",
        "Opponents' shooting at the rim": "Lowest first", "Opponents' shooting against their usual": "Lowest first, in percentage points",
        "Turnovers per 100 plays": "Fewest first", "Screen assists": "Screens that led to a basket",
        "Box-outs": "Per game", "Baskets nobody assisted": "Share of his baskets he made himself"}


def slug(label):
    return re.sub(r"[^a-z0-9]+", "-", SHORT.get(label, label).lower().replace("'", "").replace("%", "pct")).strip("-")


def _unit(vol):
    return S.UNIT.get(vol) or ("plays" if vol.endswith("_POSS") else "free throws" if vol == "FTA" else "shots")


def _what(label, col, fmt, vol, need):
    base = WHAT.get(label) or {"ppp": "Points per play", "n": "Per game", "n2": ""}.get(fmt, "")
    return "; ".join(x for x in (base, f"{need:g}+ {_unit(vol)} a game, {S.ENOUGH * S.times(col)}+ in all" if vol else "") if x)


def tables(master, B):
    """[(group, note, [dict(label, slug, what, unit, rows=[(rank, player id, value text, volume)])])], ranked players only."""
    m, _, ranks = S.prepare(master, B)
    out = []
    for group, note, stats in S.GROUPS:
        got = []
        for label, col, fmt, vol, need, _ in stats:
            if label not in ranks:
                continue
            order, n = ranks[label]
            order = order.sort_values(kind="stable")
            total = S.total(m, vol) if vol else None
            rows = [(int(k), pid, S.FMT[fmt](m.at[pid, col]), int(total[pid]) if vol else None) for pid, k in order.items()]
            got.append(dict(label=SHORT.get(label, label), slug=slug(label), what=_what(label, col, fmt, vol, need), unit=_unit(vol) if vol else "", approx=bool(vol) and vol not in S.EXACT, rows=rows))
        out.append((group, note, got))
    return m, out


# what else a fan might type for a stat in the search box
THREES = ("Three-point %", "Threes made", "Corner threes", "Above-the-break threes", "Catch-and-shoot threes", "Pull-up threes",
              "Open threes (defender 4+ feet away)", "Contested threes (defender within 4 feet)")
WORDS = {"Points": "ppg scoring", "Rebounds": "rpg boards", "Assists": "apg", "Field goal %": "fg fg%", "Three-point %": "3p% 3pt% 3pt", "Free throw %": "ft ft%",
         "Threes made": "3pm", "Minutes": "mpg", "True shooting": "ts ts%", "Effective field goal %": "efg efg%", "Steals": "spg", "Blocks": "bpg",
         "Pick-and-roll, handling": "pnr", "Pick-and-roll, rolling": "pnr", "Isolation": "iso", "Usage: share of team plays he finishes": "usg",
         "Net rating, on minus off": "plus minus on-off", "Points allowed per 100, on minus off": "on-off defensive rating"}


def search_rows():
    """The stats, for the menu's search box: [label, link, "stat", what else to match]."""
    out = []
    for _, _, stats in S.GROUPS:
        for label, *_ in stats:
            also = WORDS.get(label, "") + (" 3s 3-point 3-pointers three-pointers" if label in THREES else "")
            out.append([SHORT.get(label, label), f"{FILE}#{slug(label)}", "stat"] + ([also.strip()] if also.strip() else []))
    return out


HOT_DAYS = 14
HURT_BACK = {"Jaylen Brown": "2026-12-17"}      # back from an injury inside the window: a ramp-up, not a slump (left off the cold side until his return leaves the window)


def hot_cold(B):
    """(lo, hi, hot rows, cold rows) over the last HOT_DAYS days of games against each player's season before them, or None.
    Hot: the most added points a game without shooting worse (true shooting no more than 2 points lower). Cold: the most points lost,
    minutes about the same (a smaller role isn't a slump). 4+ games in the window, 10+ before, 20+ minutes a game, 8+ shots a game both times."""
    try:
        import ask_data
        x = ask_data._log()
        if x is None or not len(x):
            return None
    except Exception as ex:
        print(f"⚠️ hot and cold left out ({type(ex).__name__}: {ex})")
        return None
    x = x.assign(D=pd.to_datetime(x["GAME_DATE"]))
    hi = x["D"].max()
    lo = hi - pd.Timedelta(days=HOT_DAYS - 1)

    def agg(g):
        s = g[["MIN", "PTS", "FGA", "FTA"]].astype(float).sum()
        n = len(g)
        return pd.Series(dict(G=n, MPG=s.MIN / n, PTS=s.PTS / n, FGA=s.FGA / n, TS=s.PTS / (2 * (s.FGA + 0.44 * s.FTA)) if s.FGA + s.FTA else float("nan"),
                              TEAM=g.sort_values("D")["TEAM_ABBREVIATION"].iloc[-1], NAME=g["PLAYER_NAME"].iloc[-1]))
    a = x[x["D"] >= lo].groupby("PLAYER_ID").apply(agg)
    b = x[x["D"] < lo].groupby("PLAYER_ID").apply(agg)
    j = a.join(b, rsuffix="_B", how="inner")
    for c in ("G", "G_B", "MPG", "MPG_B", "PTS", "PTS_B", "FGA", "FGA_B", "TS", "TS_B"):
        j[c] = j[c].astype(float)
    j = j[(j.G >= 4) & (j.G_B >= 10) & (j.MPG_B >= 20) & (j.FGA >= 8) & (j.FGA_B >= 8)]
    j["DP"] = j.PTS - j.PTS_B
    hot = j[j.TS >= j.TS_B - 0.02].sort_values("DP", ascending=False).head(SHOWN)
    back = {n for n, d in HURT_BACK.items() if pd.Timestamp(d) >= lo}
    cold = j[(j.MPG - j.MPG_B > -5) & ~j.NAME.isin(back)].sort_values("DP").head(SHOWN)
    hot, cold = hot[hot.DP > 0], cold[cold.DP < 0]
    if not len(hot) and not len(cold):
        return None
    return lo, hi, hot, cold, sorted(back)


def hot_cold_share_page(site_dir, B):
    """share/hot-cold.html: the hot and cold table's own link, with its own preview card (redrawn nightly), forwarding to
    latest-games.html#hot-cold. Dec 29: a post linking the table showed the Games page's card, about the Celtics' streak."""
    r = hot_cold(B)
    if not r:
        return 0
    lo, hi, hot, cold, _ = r
    HOT, COLD = "#FB923C", "#6EA8FF"
    sign = lambda v: ("+" if v > 0 else "−") + f"{abs(v):.1f} pts"
    tiles = []
    if len(hot):
        tiles.append(["Hottest · " + B.last_name(hot.iloc[0].NAME), sign(hot.iloc[0].DP), HOT])
    if len(hot) > 1:
        tiles.append([B.last_name(hot.iloc[1].NAME), sign(hot.iloc[1].DP), None])
    if len(cold):
        tiles.append(["Coldest · " + B.last_name(cold.iloc[0].NAME), sign(cold.iloc[0].DP), COLD])
    t = hot.iloc[0] if len(hot) else None
    head = (f"Who's hot, who's not: {t.NAME} is scoring {t.DP:.1f} more a game" if t is not None
            else f"Who's hot, who's not: {cold.iloc[0].NAME} is scoring {abs(cold.iloc[0].DP):.1f} less a game")
    desc = (f"{B.day(lo)} to {B.day(hi)}, each player against his own season before: the five hottest and coldest scorers, "
            "updated every night.")
    path, go = "share/hot-cold.html", "/latest-games.html?ref=share-hot-cold#hot-cold"
    meta = B.share_meta(head, desc, path, eyebrow=f"Hot and cold · last two weeks · {B.SEASON}", card={"colors": [HOT, COLD], "tiles": tiles})
    out = Path(site_dir) / path
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex">
{meta}
<title>Who's hot, who's not {B.SEASON} · Nothing But Numbers</title>
<meta http-equiv="refresh" content="0; url={go}">
<script>location.replace("{go}");</script>
</head><body><p><a href="{go}">Hot and cold, last two weeks</a></p></body></html>
""")
    return 1


def hot_cold_html(B):
    """The hot and cold card for the Games page (latest-games.html#hot-cold): self-contained, styles included."""
    r = hot_cold(B)
    if not r:
        return ""
    lo, hi, hot, cold, back = r

    def card(title, rows, col):
        li = "".join(f'<li><span class="hcr num">{k}</span><span>{B.plink(x.NAME, "color: " + B.INK)} {B.team_tag(x.TEAM)}'
                     f'<span class="hcs">{x.PTS:.1f} pts (was {x.PTS_B:.1f}) · {x.TS * 100:.0f}% TS (was {x.TS_B * 100:.0f}%) · {int(x.G)} games</span></span>'
                     f'<span class="num hcv">{"+" if x.DP > 0 else "−"}{abs(x.DP):.1f}</span></li>' for k, (_, x) in enumerate(rows.iterrows(), 1))
        return f'<div class="hcc" style="border-left-color: {col}"><h3>{title}</h3><ol>{li}</ol></div>'
    note = f" {', '.join(back)}, back from injury, left off." if back else ""
    sub = (f"{B.day(lo)} to {B.day(hi)}, against each player's games before. Hot: scoring more, shooting no worse. "
           f"Cold: scoring less in the same minutes. TS = true shooting.{note}")
    style = ('<style>#hot-cold{scroll-margin-top:70px}.hcg2{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,340px),1fr));gap:16px}'
             '.hcc{border:1px solid #23262D;border-left:3px solid;border-radius:12px;padding:16px}.hcc h3{margin:0 0 6px;font-size:15px;font-weight:600}'
             '.hcc ol{margin:0;padding:0;list-style:none}.hcc li{display:grid;grid-template-columns:22px minmax(0,1fr) auto;gap:8px;font-size:14px;padding:6px 0;align-items:baseline}'
             '.hcr{color:#969CA7}.hcs{display:block;font-size:12px;color:#969CA7;margin-top:2px}.hcv{font-weight:600}</style>')
    return (style + '<section class="card" id="hot-cold" style="gap: 12px">' + B.section_head("Hot and cold, last two weeks", sub)
            + f'<div class="hcg2">{card("Hottest", hot, "#FB923C")}{card("Coldest", cold, "#6EA8FF")}</div></section>')

def build(d, B, master):
    """[(relative path, text)]: the page and its data file."""
    m, groups = tables(master, B)
    try:
        from player_bio import load_bio
        pos = load_bio(refresh=False)["POSITION"].to_dict()
    except Exception:
        pos = {}
    ids = sorted({r[1] for _, _, g in groups for s in g for r in s["rows"]})
    at = {pid: i for i, pid in enumerate(ids)}
    name = {pid: B.accent_names(B.show(m.at[pid, "PLAYER_NAME"])) for pid in ids}
    team = {pid: m.at[pid, "TEAM_ABBREVIATION"] for pid in ids}
    data = {"players": [[name[p], team[p], str(pos.get(p, "") or ""), B.PLAYER_FILES.get(B.A.norm_name(m.at[p, "PLAYER_NAME"]), "")] for p in ids],
            "stats": {s["slug"]: dict(label=s["label"], what=s["what"], unit=s["unit"], **({"approx": 1} if s["approx"] else {}), rows=[[k, at[p], v] + ([a] if a is not None else []) for k, p, v, a in s["rows"]])
                      for _, _, g in groups for s in g}}

    tabs = panels = ""
    for i, (group, note, stats) in enumerate(groups):
        tabs += f'<button type="button" class="pill{" on" if not i else ""}" data-g="{i}" aria-pressed="{"false" if i else "true"}">{B.e(group)}</button>'
        cards = ""
        for s in stats:
            li = "".join(f'<li><span class="sr num">{k}</span><span class="sw">{B.plink(m.at[p, "PLAYER_NAME"])} {B.team_tag(team[p])}</span><span class="num">{v}</span></li>'
                         for k, p, v, _ in s["rows"][:SHOWN])
            cards += (f'<div class="stc" id="c-{s["slug"]}"><h3>{B.e(s["label"])}</h3><div class="sub">{B.e(s["what"]) or "&nbsp;"}</div><ol>{li}</ol>'
                      f'<a class="stall" href="{FILE}#{s["slug"]}" data-s="{s["slug"]}">All {len(s["rows"])} →</a></div>')
        panels += (f'<section class="stg" data-g="{i}" id="g-{i}"><h2>{B.e(group)}</h2>' + (f'<div class="sub">{B.e(note)}.</div>' if note else "")
                   + f'<div class="sthub">{cards}</div></section>')
    total = sum(len(g) for _, _, g in groups)
    lead = lambda sl: next(s for _, _, g in groups for s in g if s["slug"] == sl)
    top = lambda sl: (lambda r: (B.accent_names(B.show(m.at[r[1], "PLAYER_NAME"])), r[2]))(lead(sl)["rows"][0])
    h = "Who leads the NBA in everything"
    sub = (f"{total} stats, from points to corner threes to points per isolation. Open any list to see every ranked player, "
           "by team or position. Updated every night.")
    p, t = top("points"), top("catch-and-shoot-threes")
    desc = (f"NBA stat leaders {B.SEASON}: {p[0]} leads in scoring ({p[1]}), {t[0]} in catch-and-shoot threes ({t[1]}). "
            f"{total} stats ranked: shooting, play types, playmaking, defense, rebounding and hustle.")
    card = {"head": h, "tiles": [[lab, B.last_name(top(sl)[0]), None] for lab, sl in (("Points", "points"), ("Catch-and-shoot 3s", "catch-and-shoot-threes"), ("Steals", "steals"))]}
    teams = "".join(f'<option value="{x}">{B.e(B.team_name(x))}</option>' for x in sorted(set(team.values()), key=B.team_name))
    return [(DATA, json.dumps(data, ensure_ascii=False, separators=(",", ":"))), (FILE, f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
{B.share_meta(h, desc, FILE, eyebrow="Stat leaders", card=card)}
<title>NBA Stat Leaders {B.SEASON}: Shooting, Play Types, Defense · Nothing But Numbers</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&amp;family=JetBrains+Mono:wght@500&amp;display=swap" rel="stylesheet">
<style>{B.CSS}{CSS}</style>
</head>
<body>
<div class="page"><div class="wrap">
{B.nav("stats")}
<header class="hero" style="display: flex; flex-direction: column; gap: 14px">
<div style="font-size: 12px; letter-spacing: 0.12em; text-transform: uppercase; color: {B.DIM}">Stat leaders · {B.SEASON} · games through {B.day(d['today'])}</div>
<h1>{B.e(h)}</h1>
<p style="margin: 0; font-size: 19px; line-height: 1.5; max-width: 720px; color: {B.MUTED}">{B.e(sub)}</p>
<div>{B.share_button()}</div>
</header>
<div id="sthubs"><div class="sttabs" role="group" aria-label="Kind of stat">{tabs}</div>
{panels}</div>
<section id="stlist" hidden><a class="stback" href="{FILE}">← All stats</a><h2 id="stname" tabindex="-1"></h2><div class="sub" id="stwhat"></div>
<div class="stf"><select id="stteam" aria-label="Team"><option value="">Every team</option>{teams}</select><span id="stpos" role="group" aria-label="Position"><button type="button" class="pill on" data-p="" aria-pressed="true">All</button><button type="button" class="pill" data-p="G" aria-pressed="false">Guards</button><button type="button" class="pill" data-p="F" aria-pressed="false">Forwards</button><button type="button" class="pill" data-p="C" aria-pressed="false">Centers</button></span></div>
<div class="sub" id="stcount" aria-live="polite"></div><ol id="strows"></ol><button type="button" class="pill" id="stmore" hidden></button></section>
<p class="sub" style="margin: 0; font-size: 12px">Ranked players average {S.MIN_MIN:g}+ minutes in at least half their team’s games. Percentages and points per play also need enough attempts, a game and in all, shown under each name, so a few lucky shots can’t top a list. Tied players share a rank.</p>
<footer style="font-size: 12px; color: {B.DIM}; line-height: 1.6; border-top: 1px solid {B.LINE}; padding-top: 20px">
Regular-season stats from NBA.com, including its tracking and play-type numbers. Games through {B.day(d['today'])}.</footer>
</div></div>
{SCRIPT}
</body>
</html>
""")]


CSS = """
.sttabs{display:flex;flex-wrap:wrap;gap:8px}.sttabs .pill,.stf .pill,#stmore{background:none;font:inherit;font-size:13px;cursor:pointer}.sttabs .pill.on,.stf .pill.on{color:#EEF0F3;border-color:#6EA8FF;background:rgba(110,168,255,.10)}
#sthubs{display:flex;flex-direction:column;gap:28px}#sthubs[hidden],#stlist[hidden],#stmore[hidden],.stg[hidden]{display:none}.stg{display:flex;flex-direction:column;gap:12px;border:0;padding:0}
.sthub{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,300px),1fr));gap:16px}
.stc{border:1px solid #23262D;border-radius:12px;padding:16px;display:flex;flex-direction:column;gap:6px}.stc h3{margin:0;font-size:15px;font-weight:600}
.stc ol,#strows{margin:6px 0;padding:0;list-style:none}.stc li{display:grid;grid-template-columns:22px minmax(0,1fr) auto;gap:8px;font-size:14px;padding:5px 0}.sr{color:#969CA7}.sw{min-width:0}
.stall{margin-top:auto;font-size:13px;text-decoration:underline;padding:4px 0}
#stlist{display:flex;flex-direction:column;gap:12px;max-width:720px;scroll-margin-top:70px}#stlist h2{font-size:26px;outline:0}.stback{font-size:13px}
.stf{display:flex;flex-wrap:wrap;gap:10px;align-items:center}#stpos{display:flex;gap:6px;flex-wrap:wrap}.stf select{font:inherit;font-size:16px;color:#EEF0F3;background:#0C0D10;border:1px solid #2A2E36;border-radius:999px;padding:6px 12px;max-width:100%}
#strows li{display:grid;grid-template-columns:38px minmax(0,1fr) auto 72px;gap:10px;align-items:baseline;padding:9px 0;border-bottom:1px solid #1A1C21;font-size:14px}#strows .sv{font-size:12px;color:#969CA7;text-align:right}#strows .sx{text-align:right}#stmore{align-self:flex-start}
#hot-cold{scroll-margin-top:70px}
@media (max-width:600px){#strows li{grid-template-columns:32px minmax(0,1fr) auto 62px;gap:8px}#stlist h2{font-size:22px}.stf .pill{padding:6px 10px}}
"""
SCRIPT = r"""<script>(function () {
  var $ = function (i) { return document.getElementById(i); }, hubs = $("sthubs"), list = $("stlist"), D = null, cur = null, pos = "", full = false, SHOW = 25;
  var esc = function (s) { return String(s).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); };
  var gs = document.querySelectorAll(".stg"), tabs = document.querySelectorAll(".sttabs .pill");
  function group(i) {
    tabs.forEach(function (b) { var on = b.dataset.g === i; b.classList.toggle("on", on); b.setAttribute("aria-pressed", on); });
    gs.forEach(function (g) { g.hidden = g.dataset.g !== i; });
  }
  tabs.forEach(function (b) { b.addEventListener("click", function () { group(b.dataset.g); }); });
  group("0");
  function draw() {
    var s = D.stats[cur], t = $("stteam").value;
    var rows = s.rows.filter(function (r) { var p = D.players[r[1]]; return (!t || p[1] === t) && (!pos || p[2].split("-").indexOf(pos) >= 0); });
    $("stname").textContent = s.label; $("stwhat").textContent = s.what;
    $("stcount").textContent = rows.length ? (t || pos ? rows.length + " of " + s.rows.length + " ranked players. The number is his league rank." : s.rows.length + " ranked players") : "No ranked player here fits that.";
    $("strows").innerHTML = (full ? rows : rows.slice(0, SHOW)).map(function (r) { var p = D.players[r[1]];
      return '<li><span class="sr num">' + r[0] + '</span><span class="sw">' + (p[3] ? '<a class="plink" style="color:#EEF0F3" href="' + p[3] + '#all-stats">' + esc(p[0]) + "</a>" : esc(p[0])) + ' <span style="color:#969CA7;font-size:12px">' + esc(p[1]) + '</span></span><span class="sv">' + (r.length > 3 ? (s.approx ? "about " : "") + r[3] + " " + esc(s.unit) : "") + '</span><span class="num sx">' + esc(r[2]) + "</span></li>"; }).join("");
    $("stmore").hidden = full || rows.length <= SHOW; $("stmore").textContent = "Show all " + rows.length;
  }
  function route() {
    var h = location.hash.slice(1);
    if (!document.getElementById("c-" + h)) { var was = cur; cur = null; hubs.hidden = false; list.hidden = true;
      if (was) document.getElementById("c-" + was).scrollIntoView({ block: "center" }); return; }
    group(document.getElementById("c-" + h).closest(".stg").dataset.g);
    (D ? Promise.resolve(D) : fetch("stats.json").then(function (r) { if (!r.ok) throw 0; return r.json(); })).then(function (x) {
      D = x; if (location.hash.slice(1) !== h) return; cur = h; full = false; hubs.hidden = true; list.hidden = false; draw(); list.scrollIntoView(); $("stname").focus({ preventScroll: true });
      if (window.goatcounter && goatcounter.count) goatcounter.count({ path: "stats/" + h, title: "stats/" + h, event: true });
    }).catch(function () { hubs.hidden = false; list.hidden = true; alert("That list didn’t load. Check your connection and try again."); });
  }
  document.querySelector(".stback").addEventListener("click", function (e) { e.preventDefault(); history.pushState(null, "", location.pathname + location.search); route(); });
  $("stteam").addEventListener("change", function () { full = false; draw(); });
  document.querySelectorAll("#stpos .pill").forEach(function (b) { b.addEventListener("click", function () { pos = b.dataset.p; full = false;
    document.querySelectorAll("#stpos .pill").forEach(function (x) { var on = x === b; x.classList.toggle("on", on); x.setAttribute("aria-pressed", on); }); draw(); }); });
  $("stmore").addEventListener("click", function () { full = true; draw(); });
  addEventListener("hashchange", route); addEventListener("popstate", route); if (location.hash) route();
})();</script>"""
