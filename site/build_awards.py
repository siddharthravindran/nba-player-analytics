"""Build the awards page (one static HTML file) from the models and the saved data.

    python3 site/build_awards.py                    # writes docs/index.html (the GitHub Pages site)
    python3 site/build_awards.py --publish          # ... then commits and pushes it: live in a minute or two
    python3 site/build_awards.py --out /tmp/a.html  # somewhere else, to look at first

Live at https://siddharthravindran.github.io/nba-player-analytics/ (Pages serves docs/ on main).

Everything on the page comes from here: the MVP chart and the voters' MVP and
Rookie of the Year numbers from data/award_history.parquet (save_award_snapshot),
the market from award_markets (Polymarket, fetched if today's copy is stale),
and the rest from the awards models fit on the current master. The notes beside
the tables are written from the numbers, so they stay true after tonight's games.
"""
import argparse
import subprocess
import math
import contextlib
import html
import io
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import nba_paths  # noqa: E402,F401  (awards, ratings and pipeline folders)
import awards as A  # noqa: E402
from award_markets import award_market  # noqa: E402
from player_ranking import fit_rating_model  # noqa: E402

SEASON = "2026-27"
MVP_LINES = ["#6EA8FF", "#FFB547"]          # the race's top two today; everyone else is gray
# the chart's races: tab id, label, history AWARD, what CHANCE is, accent (the leader's line, the tab, the section marks)
RACES = [("mvp", "MVP", "MVP", "chance of winning", "#6EA8FF"),
         ("roy", "Rookie of the Year", "Rookie of the Year", "chance of winning", "#4FD1C5"),
         ("mip", "Most Improved", "Most Improved (win)", "chance of winning", "#B794F6"),
         ("dpoy", "Defensive Player", "Defensive Player of the Year", "chance of winning", "#34D399"),
         ("smoy", "Sixth Man", "Sixth Man of the Year", "chance of winning", "#F6AD55"),
         ("allnba", "All-NBA", "All-NBA", "chance of making a team", "#F6C343"),
         ("alldef", "All-Defensive", "All-Defensive", "chance of making a team", "#A3E635")]
ACCENT = {r[0]: r[4] for r in RACES}
TIER = {"1st": ("#F6C343", "rgba(246,195,67,.14)"), "2nd": ("#C9D1DC", "rgba(201,209,220,.12)"),
        "3rd": ("#E0A274", "rgba(224,162,116,.14)")}
INK, DIM, MUTED, LINE = "#EEF0F3", "#7C828D", "#A3A8B2", "#23262D"
TEAM_ORDER = {"1st": 1, "2nd": 2, "3rd": 3}

e = html.escape
ACCENTS = {"Luka Doncic": "Luka Dončić", "Nikola Jokic": "Nikola Jokić", "Alperen Sengun": "Alperen Şengün",
           "Nikola Vucevic": "Nikola Vučević", "Bogdan Bogdanovic": "Bogdan Bogdanović", "Jonas Valanciunas": "Jonas Valančiūnas",
           "Kristaps Porzingis": "Kristaps Porziņģis", "Dennis Schroder": "Dennis Schröder"}
show = lambda n: ACCENTS.get(n, n)


# ---------------------------------------------------------------- data

def _quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def _market(award):
    """{normalized name: chance}, and the day it was priced. A failed fetch falls back to the newest saved copy."""
    try:
        m = award_market(award, SEASON)
    except Exception:
        saved = sorted((ROOT / "data" / "award_markets").glob(f"{award}_{SEASON}_*.parquet"))
        if not saved:
            return {}, None
        m = pd.read_parquet(saved[-1])
    day = pd.Timestamp(m["FETCHED"].max()).tz_convert("America/Los_Angeles")
    return dict(zip(m["Player"].map(A.norm_name), m["MARKET"])), day


def gather():
    started = time.time()
    df = pd.read_parquet(ROOT / "data" / "df_master_current.parquet")
    model = _quiet(fit_rating_model, df, verbose=False)
    bpm = _quiet(fit_rating_model, df, target="bpm", verbose=False)
    hist = pd.read_parquet(A.AWARD_HISTORY)
    hist = hist[hist["DATE"] >= hist["DATE"].max() - pd.Timedelta(days=40)]
    today = hist["DATE"].max()
    now = hist[hist["DATE"] == today]

    mip_v = _quiet(A.fit_mip_model, df, model, verbose=False)
    mip_w = _quiet(A.fit_mip_winner_model, df, model, verbose=False)
    dpoy_v = _quiet(A.fit_dpoy_model, df, model, verbose=False)
    nba_v = _quiet(A.fit_allnba_model, df, model, verbose=False)
    d = dict(
        today=today, hist=hist, now=now,
        mip=_quiet(A.predict_mip, mip_v, df, model, SEASON, top=None, winner=mip_w),
        mip_des=_quiet(A.deserving_mip, df, model, bpm, SEASON, top=1000, market=False),
        dpoy=_quiet(A.predict_dpoy, dpoy_v, df, model, SEASON, top=None),
        dpoy_des=_quiet(A.deserving_dpoy, df, model, bpm, SEASON, top=1000),
        nba=_quiet(A.predict_allnba, nba_v, df, model, SEASON, top=None),
        nba_des=_quiet(A.deserving_allnba, df, model, bpm, SEASON, next_up=1000),
        mvp_des=_quiet(A.deserving_mvp, df, model, bpm, SEASON, top=1000, market=False),
        markets={a: _market(a) for a in ("mvp", "mip", "dpoy")},
    )
    print(f"gathered in {time.time() - started:.0f}s")
    return d


# ---------------------------------------------------------------- formatting

def pct(v):
    if v is None or pd.isna(v):
        return ("—", DIM, -1, None)
    return ("<1%" if v < 0.01 else f"{round(v * 100)}%", INK, float(v), float(v))


def ordinal(n, good=10):
    if n is None or pd.isna(n):
        return ("—", DIM, -99999, None)
    n = int(n)
    suffix = "th" if 10 < n % 100 < 14 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return (f"{n}{suffix}", INK if n <= good else DIM, -n, None)


def short(v):
    return "under 1%" if v < 0.01 else f"{round(v * 100)}%"


def day(ts):
    return f"{ts:%b} {ts.day}"


def lookup(table, col, key="Player"):
    return dict(zip(table[key].map(A.norm_name), table[col]))


def last_name(name):
    parts = name.split()
    return parts[-1] if parts[-1] not in ("Jr.", "Sr.", "II", "III") else parts[-2]


# ---------------------------------------------------------------- pieces

def name_cell(name, team):
    return (f'<span role="cell" class="who">{e(show(name))} '
            f'<span style="color: {DIM}; font-size: 12px">{e(team)}</span></span>')


def _rgba(hex_color, a):
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a:.2f})"


def cell(v, accent=None):
    """One numeric cell. v: (text, color[, sort key[, heat]]). A heat value tints the cell in the table's accent."""
    text, color = v[0], v[1]
    key = v[2] if len(v) > 2 else None
    heat = v[3] if len(v) > 3 else None
    inner = e(text)
    if accent and heat is not None and heat >= 0.01:
        inner = f'<span class="heat" style="background: {_rgba(accent, 0.10 + 0.55 * min(heat, 1) ** 0.6)}">{inner}</span>'
    data = f' data-v="{key}"' if key is not None else ""
    return f'<span role="cell" class="num r"{data} style="color: {color}">{inner}</span>'


def table(label, cls, cols, heads, rows, lead="", sortable=False, accent=None):
    """rows: [(name, team, [cell values], prefix_html, line color)]. heads: numeric column titles.
    sortable: the column headers sort the rows (best first; again for the other way)."""
    def h(i, t):
        if not sortable:
            return f'<span role="columnheader" class="r">{e(t)}</span>'
        on = " on" if i == 0 else ""
        return (f'<span role="columnheader" class="r"><button class="sort{on}" data-col="{i}" style="--accent: {accent or INK}">'
                f'{e(t)}<span class="arrow" aria-hidden="true"></span></button></span>')
    head = (f'<div role="row" class="trow thead" style="grid-template-columns: {cols}">{lead}'
            f'<span role="columnheader">Player</span>' + "".join(h(i, t) for i, t in enumerate(heads)) + "</div>")
    body = ""
    for name, team, vals, pre, line, *attrs in rows:
        body += (f'<div role="row" class="trow body"{attrs[0] if attrs else ""} style="grid-template-columns: {cols}; border-bottom-color: {line}">{pre}'
                 + name_cell(name, team) + "".join(cell(v, accent) for v in vals) + "</div>")
    return f'<div role="table" class="tbl {cls}{" sortable" if sortable else ""}" aria-label="{e(label)}">{head}{body}</div>'


def bars(rows, top):
    out = ""
    for name, team, v in rows:
        w = max(1, round(v / top * 100))
        out += (f'<div class="bar"><div class="barline"><span>{e(show(name))} <span style="color: {DIM}; font-size: 12px">{e(team)}</span></span>'
                f'<span class="num" style="font-size: 13px">{pct(v)[0]}</span></div>'
                f'<div style="height: 2px; background: {LINE}" aria-hidden="true"><div style="height: 2px; background: #6EA8FF; width: {w}%"></div></div></div>')
    return out


def section_head(title, sub, accent=None):
    mark = f'<span class="mark" style="background: {accent}"></span>' if accent else ""
    return (f'<div style="display: flex; flex-direction: column; gap: 3px"><h2>{mark}{e(title)}</h2>'
            f'<div class="sub">{e(sub)}</div></div>')


def notes(paras, foot=None):
    out = "".join(f'<p><span style="color: {INK}">{e(a)}</span> {e(b)}</p>' for a, b in paras)
    if foot:
        out += f'<p class="foot">{e(foot)}</p>'
    return out


# ---------------------------------------------------------------- MVP

def mvp_chart(d):
    m = d["hist"][d["hist"]["AWARD"] == "MVP"]
    wide = m.pivot_table(index="DATE", columns="Player", values="CHANCE").fillna(0.0).sort_index()
    latest = wide.iloc[-1].sort_values(ascending=False)
    lead, top5 = list(latest.index[:2]), list(latest.index[:5])
    dates = list(wide.index)
    first, last = dates[0], dates[-1]
    span = max((last - first).days, 1)
    x = lambda t: 44 + (t - first).days / span * 596
    y = lambda v: 260 - v * 240

    def path(series):
        solid, gap = "", ""
        for i, (t, v) in enumerate(series.items()):
            p = f"{x(t):.1f} {y(v):.1f}"
            if i == 0:
                solid = "M" + p
            elif (t - prev).days > 2:                                        # no saved day in between
                gap += f"M{prev_p} L{p} "
                solid += " M" + p
            else:
                solid += " L" + p
            prev, prev_p = t, p
        return solid, gap or "M0 0"

    svg = []
    for v in (0, .25, .5, .75, 1):
        svg.append(f'<line x1="44" x2="640" y1="{y(v)}" y2="{y(v)}" stroke="{LINE}" stroke-width="1"/>'
                   f'<text x="36" y="{y(v) + 4}" fill="{DIM}" font-size="11" text-anchor="end" font-family="JetBrains Mono, monospace">{round(v * 100)}%</text>')
    t = first
    while t <= last:
        svg.append(f'<text x="{x(t):.1f}" y="290" fill="{DIM}" font-size="11" text-anchor="middle" font-family="JetBrains Mono, monospace">{day(t)}</text>')
        t += pd.Timedelta(days=7)
    for p in top5[2:]:
        s, g = path(wide[p])
        svg.append(f'<path d="{s}" fill="none" stroke="#5B616B" stroke-width="1.25"/>'
                   f'<path d="{g}" fill="none" stroke="#5B616B" stroke-width="1.25" stroke-dasharray="2 4"/>')
    for p, color in reversed(list(zip(lead, MVP_LINES))):
        s, g = path(wide[p])
        svg.append(f'<path d="{s}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"/>'
                   f'<path d="{g}" fill="none" stroke="{color}" stroke-width="2" stroke-dasharray="3 5" opacity="0.7"/>')
        for t2, v in wide[p].items():
            svg.append(f'<circle cx="{x(t2):.1f}" cy="{y(v):.1f}" r="7" fill="transparent"><title>{day(t2)}: {e(p)} {pct(v)[0]}</title></circle>')
        v = wide[p].iloc[-1]
        svg.append(f'<circle cx="{x(last):.1f}" cy="{y(v):.1f}" r="4" fill="{color}" stroke="#0C0D10" stroke-width="2"/>')
    ends = sorted([(y(wide[p].iloc[-1]), pct(wide[p].iloc[-1])[0], INK) for p in lead]
                  + [(y(0.03), f"≤{max(1, math.ceil(latest.iloc[2] * 100))}%", DIM)])
    lasty = -99
    for yy, label, color in ends:                                            # keep the end labels apart
        yy = max(yy, lasty + 14)
        svg.append(f'<text x="650" y="{yy + 4:.1f}" fill="{color}" font-size="12" font-family="JetBrains Mono, monospace">{e(label)}</text>')
        lasty = yy
    legend = "".join(f'<span><span class="key" style="background: {c}"></span>{e(last_name(p))}</span>' for p, c in zip(lead, MVP_LINES))
    legend += f'<span><span class="key" style="background: #5B616B; height: 1px"></span>Next three</span>'
    if any((b - a).days > 2 for a, b in zip(dates, dates[1:])):
        legend += ('<span><svg width="16" height="4" style="vertical-align: middle; margin-right: 6px" aria-hidden="true">'
                   f'<line x1="0" y1="2" x2="16" y2="2" stroke="{MUTED}" stroke-width="2" stroke-dasharray="3 3"/></svg>No update those days</span>')
    aria = f"MVP win chance from {day(first)} to {day(last)}: " + ", ".join(
        f"{p} {pct(wide[p].iloc[0])[0]} to {pct(wide[p].iloc[-1])[0]}" for p in lead)
    return wide, lead, (f'<div class="chart"><svg viewBox="0 0 700 300" style="width: 100%; height: auto" role="img" aria-label="{e(aria)}">'
                        + "".join(svg) + "</svg></div>"), legend


def race_data(d):
    """Every tab's chart: the five highest today, each with a value per saved day, and today's top eight."""
    import json
    out = {}
    for key, label, award, what, accent in RACES:
        h = d["hist"][d["hist"]["AWARD"] == award]
        if h.empty and award == "Most Improved (win)":                 # before the win chance was saved
            h, what = d["hist"][d["hist"]["AWARD"] == "Most Improved"], "chance of a top-five finish"
        if h.empty:
            continue
        wide = h.pivot_table(index="DATE", columns="Player", values="CHANCE").fillna(0.0).sort_index()
        latest = wide.iloc[-1].sort_values(ascending=False)
        teams = h.sort_values("DATE").drop_duplicates("Player", keep="last").set_index("Player")["TEAM"]
        first = wide.index[0]
        out[key] = dict(label=label, what=what, accent=accent, start=f"{first:%Y-%m-%d}",
                        days=[(t - first).days for t in wide.index], labels=[day(t) for t in wide.index],
                        series=[dict(name=show(p), vals=[round(float(v), 4) for v in wide[p]]) for p in latest.index[:5]],
                        today=[dict(name=show(p), team=teams.get(p, ""), v=round(float(v), 4)) for p, v in latest.head(8).items()])
    return json.dumps(out, ensure_ascii=False)


CHART_JS = r"""
const RACES = __RACES__;
const W = 700, X0 = 44, X1 = 640, ns = 'http://www.w3.org/2000/svg';
const pc = (v) => (v < .01 ? '<1' : Math.round(v * 100)) + '%';
const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'})[c]);
function draw(key) {
  const r = RACES[key]; if (!r) return;
  const span = Math.max(1, r.days[r.days.length - 1]);
  const peak = Math.max(...r.series.flatMap((s) => s.vals));
  const top = [.1, .2, .4, .6, .8, 1].find((t) => t >= peak * 1.08) || 1;            // the axis fits the race
  const x = (d) => X0 + d / span * (X1 - X0), y = (v) => 260 - v / top * 240;
  const pt = (i, vals) => x(r.days[i]).toFixed(1) + ' ' + y(vals[i]).toFixed(1);
  const path = (vals) => { let solid = 'M' + pt(0, vals), gap = '';
    for (let i = 1; i < vals.length; i++) {
      if (r.days[i] - r.days[i - 1] > 2) { gap += 'M' + pt(i - 1, vals) + ' L' + pt(i, vals) + ' '; solid += ' M' + pt(i, vals); }
      else solid += ' L' + pt(i, vals); }
    return [solid, gap || 'M0 0']; };
  const colors = [r.accent, '#E4E7EC'];
  let g = '';
  for (const f of [0, .25, .5, .75, 1]) { const v = f * top;
    g += `<line x1="${X0}" x2="${X1}" y1="${y(v)}" y2="${y(v)}" stroke="#23262D"/><text x="36" y="${y(v) + 4}" fill="#7C828D" font-size="11" text-anchor="end" font-family="JetBrains Mono, monospace">${+(v * 100).toFixed(1)}%</text>`; }
  for (let d = 0; d <= span; d += 7) {
    const first = new Date(r.start + 'T12:00:00'); first.setDate(first.getDate() + d);
    const lab = first.toLocaleString('en-US', {month: 'short'}) + ' ' + first.getDate();
    g += `<text x="${x(d)}" y="290" fill="#7C828D" font-size="11" text-anchor="middle" font-family="JetBrains Mono, monospace">${lab}</text>`;
  }
  r.series.slice(2).forEach((s) => { const [a, b] = path(s.vals);
    g += `<path d="${a}" fill="none" stroke="#5B616B" stroke-width="1.25"/><path d="${b}" fill="none" stroke="#5B616B" stroke-width="1.25" stroke-dasharray="2 4"/>`; });
  r.series.slice(0, 2).reverse().forEach((s, j) => { const c = colors[1 - j], [a, b] = path(s.vals);
    g += `<path d="${a}" fill="none" stroke="${c}" stroke-width="2" stroke-linejoin="round"/><path d="${b}" fill="none" stroke="${c}" stroke-width="2" stroke-dasharray="3 5" opacity=".7"/>`;
    s.vals.forEach((v, i) => { g += `<circle cx="${x(r.days[i])}" cy="${y(v)}" r="7" fill="transparent"><title>${esc(r.labels[i])}: ${esc(s.name)} ${pc(v)}</title></circle>`; });
    const v = s.vals[s.vals.length - 1];
    g += `<circle cx="${x(span)}" cy="${y(v)}" r="4" fill="${c}" stroke="#0C0D10" stroke-width="2"/>`; });
  const ends = r.series.slice(0, 2).map((s) => [y(s.vals[s.vals.length - 1]), pc(s.vals[s.vals.length - 1]), '#EEF0F3']);
  if (r.series.length > 2) { const rest = Math.max(...r.series.slice(2).map((s) => s.vals[s.vals.length - 1]));
    ends.push([y(rest), '≤' + Math.max(1, Math.ceil(rest * 100)) + '%', '#7C828D']); }
  ends.sort((a, b) => a[0] - b[0]); let last = -99;
  for (const [yy, t, c] of ends) { const yv = Math.max(yy, last + 14); last = yv;
    g += `<text x="650" y="${yv + 4}" fill="${c}" font-size="12" font-family="JetBrains Mono, monospace">${esc(t)}</text>`; }
  document.getElementById('chart-svg').innerHTML = g;
  document.getElementById('chart-svg').setAttribute('aria-label', `${r.label} ${r.what}, ${r.labels[0]} to ${r.labels[r.labels.length - 1]}`);
  document.getElementById('chart-title').textContent = `${r.label} · ${r.what}, day by day`;
  const gaps = r.days.some((t, i) => i && t - r.days[i - 1] > 2);
  document.getElementById('chart-legend').innerHTML = r.series.slice(0, 2).map((s, j) =>
      `<span><span class="key" style="background:${colors[j]}"></span>${esc(s.name.split(' ').slice(-1)[0])}</span>`).join('')
    + (r.series.length > 2 ? '<span><span class="key" style="background:#5B616B;height:1px"></span>Next three</span>' : '')
    + (gaps ? '<span><svg width="16" height="4" style="vertical-align:middle;margin-right:6px" aria-hidden="true"><line x1="0" y1="2" x2="16" y2="2" stroke="#A3A8B2" stroke-width="2" stroke-dasharray="3 3"/></svg>No update those days</span>' : '');
  const barTop = Math.max(.5, r.today[0] ? r.today[0].v : .5);
  document.getElementById('today-title').innerHTML = `<span class="mark" style="background:${r.accent}"></span>${esc(r.label)} · today`;
  document.getElementById('today-sub').textContent = r.what[0].toUpperCase() + r.what.slice(1);
  document.getElementById('today-bars').innerHTML = r.today.map((p) =>
    `<div class="bar"><div class="barline"><span>${esc(p.name)} <span style="color:#7C828D;font-size:12px">${esc(p.team)}</span></span><span class="num" style="font-size:13px">${pc(p.v)}</span></div>`
    + `<div style="height:2px;background:#23262D" aria-hidden="true"><div style="height:2px;background:${r.accent};width:${Math.max(1, Math.round(p.v / barTop * 100))}%"></div></div></div>`).join('');
  document.querySelectorAll('.tab').forEach((b) => { const on = b.dataset.race === key;
    b.setAttribute('aria-selected', on); b.style.background = on ? RACES[b.dataset.race].accent + '26' : '';
    b.style.borderColor = on ? RACES[b.dataset.race].accent : ''; b.style.color = on ? '#EEF0F3' : ''; });
}
function show(key) {
  document.querySelectorAll('.view').forEach((v) => { v.hidden = v.dataset.view !== key; });
}
document.querySelectorAll('.tab').forEach((b) => b.addEventListener('click', () => {
  show(b.dataset.race);
  draw(b.dataset.race); history.replaceState(null, '', '#' + b.dataset.race); }));
const start = RACES[location.hash.slice(1)] ? location.hash.slice(1) : 'mvp';
draw(start); show(start);

// All-NBA: one team at a time (who deserves it, and who voters put there)
function tier(t) {
  document.querySelectorAll('.segb').forEach((b) => b.classList.toggle('on', b.dataset.tier === t));
  document.querySelectorAll('.tan .trow.body').forEach((r) => {
    r.hidden = !(t === 'all' || r.dataset.d === t || r.dataset.v === t); });
}
document.querySelectorAll('.segb').forEach((b) => b.addEventListener('click', () => tier(b.dataset.tier)));
tier('1st');

// sortable tables: best first on the first click, the other way on the second
document.querySelectorAll('.tbl.sortable').forEach((t) => {
  const btns = t.querySelectorAll('button.sort');
  btns.forEach((b) => b.addEventListener('click', () => {
    const col = +b.dataset.col, rows = [...t.querySelectorAll('.trow.body')];
    const flip = b.classList.contains('on') && !b.classList.contains('up');
    btns.forEach((o) => o.classList.remove('on', 'up')); b.classList.add('on'); if (flip) b.classList.add('up');
    const val = (r) => { const c = r.querySelectorAll('[data-v]')[col]; return c ? +c.dataset.v : -1e9; };
    rows.sort((a, c) => flip ? val(a) - val(c) : val(c) - val(a)).forEach((r) => t.appendChild(r));
  }));
});
"""


def headline(wide, lead):
    a, b = lead
    va, vb = wide[a].iloc[-1], wide[b].iloc[-1]
    leader = wide.idxmax(axis=1)
    since = leader[leader != a].index.max()
    led_from = wide.index[0] if pd.isna(since) else leader[leader.index > since].index.min()
    rest = wide.iloc[-1].drop([a, b]).max()
    if va - vb >= 0.3:
        h = f"{last_name(a)} has pulled away"
    elif va - vb >= 0.1:
        h = f"{last_name(a)} leads the MVP race"
    else:
        h = f"{last_name(a)} and {last_name(b)} are neck and neck"
    led = (f"He has led every day since {day(led_from)}" if led_from > wide.index[0]
           else f"He has led every day since {day(wide.index[0])}")
    sub = f"{led} and sits at {short(va)}, with {b} at {short(vb)} and nobody else above {max(1, math.ceil(rest * 100))}%."
    return h, sub


def mvp_table(d):
    now = d["now"]
    voters = now[now["AWARD"] == "MVP"].sort_values("CHANCE", ascending=False).head(8)
    tracker = lookup(now[now["AWARD"] == "MVP (B-Ref tracker)"], "CHANCE")
    market = d["markets"]["mvp"][0]
    des = lookup(d["mvp_des"], "RANK")
    rows, views = [], []
    for _, r in voters.iterrows():
        k = A.norm_name(r["Player"])
        t = tracker.get(k) or None
        rows.append((r["Player"], r["TEAM"], [pct(r["CHANCE"]), pct(market.get(k)), pct(t), ordinal(des.get(k))], "", "#1A1C21"))
        views.append(dict(name=r["Player"], voters=r["CHANCE"], market=market.get(k, 0), tracker=t or 0, des=des.get(k)))
    v = pd.DataFrame(views)
    paras = []
    firsts = {c: v.loc[v[c].idxmax(), "name"] for c in ("voters", "market", "tracker")}
    firsts["des"] = v.loc[v["des"].idxmin(), "name"]
    if len(set(firsts.values())) == 1:
        seconds = {c: v.sort_values(c, ascending=(c == "des")).iloc[1]["name"] for c in ("voters", "market", "tracker", "des")}
        same2 = len(set(seconds.values())) == 1
        paras.append(("Everyone has the same top two." if same2 else "Everyone has the same leader.",
                      f"{firsts['voters']} is first in all four" + (f", and {seconds['voters']} second." if same2 else ".")))
    else:
        paras.append(("The four disagree at the top.", "First: " + "; ".join(
            f"{n} ({lab})" for lab, n in zip(("our voters", "market", "B-Ref", "deserving"), firsts.values())) + "."))
    sources = v[["voters", "market", "tracker"]]
    spread = sources.max(axis=1) - sources.min(axis=1)
    o = spread.iloc[2:].idxmax() if len(v) > 2 else None             # the biggest split outside the top two
    if o is not None and spread[o] >= 0.05:
        r = v.loc[o]
        hi = sources.loc[o].idxmax()
        name = {"voters": "our voter model", "market": "the market", "tracker": "Basketball-Reference’s tracker"}
        others = [name[c] for c in ("voters", "market", "tracker") if c != hi]
        paras.append((f"{last_name(r['name'])} is the outlier.",
                      f"{name[hi][0].upper() + name[hi][1:]} gives him {short(r[hi])}; {others[0]} and {others[1]} have him at "
                      f"{short(r[[c for c in ('voters', 'market', 'tracker') if c != hi][0]])} and "
                      f"{short(r[[c for c in ('voters', 'market', 'tracker') if c != hi][1]])}."))
    return table("MVP", "t4", "minmax(0, 1fr) 64px 64px 72px 76px", ["Voters", "Market", "B-Ref", "Deserving"], rows,
                 sortable=True, accent=ACCENT["mvp"]), notes(
        paras, "Click a column to sort by it. Deserving ranks wins added so far. A dash means that source doesn’t list him.")


# ---------------------------------------------------------------- MIP, DPOY

def mip_table(d):
    p = d["mip"].copy()
    saved = d["now"][d["now"]["AWARD"] == "Most Improved (win)"]
    if len(saved):
        p["WIN_PCT"] = p["Player"].map(saved.set_index("Player")["CHANCE"] * 100).fillna(0.0)
    p = p.sort_values("WIN_PCT", ascending=False).head(6)
    market = d["markets"]["mip"][0]
    des = lookup(d["mip_des"], "RANK")
    rows = []
    for _, r in p.iterrows():
        k = A.norm_name(r["Player"])
        rows.append((r["Player"], r["TEAM"], [pct(r["WIN_PCT"] / 100), pct(market.get(k)), ordinal(des.get(k))], "", "#1A1C21"))
    ours, = p["Player"].head(1)
    mk = max(market, key=market.get) if market else None
    mk_name = next((n for n in d["mip"]["Player"] if A.norm_name(n) == mk), mk)
    best = d["mip_des"].iloc[0]["Player"]
    if ours == mk_name == best:
        paras = [("Everyone agrees on the favorite.", f"{ours} leads our voter model, the market and the deserving ranking.")]
    elif ours == mk_name:
        paras = [("Voters and the market agree.", f"Both favor {ours}, but {best} has improved most.")]
    else:
        paras = [("Three different questions.", f"Our voter model favors {ours}, the market {mk_name}, and {best} has improved most.")]
    paras.append(("How improvement is measured.",
                  "Both of our models compare a player with his best of the last three seasons, not just last season, "
                  "so a bounce-back from a down or short year doesn’t count as a breakout."))
    return table("Most Improved", "t3", "minmax(0, 1fr) 64px 64px 76px", ["Voters", "Market", "Deserving"], rows,
                 sortable=True, accent=ACCENT["mip"]), notes(
        paras, "A dash under Deserving: under 1,000 minutes in his last full season, so there’s nothing to measure from.")


def dpoy_table(d):
    p = d["dpoy"].copy()
    saved = d["now"][d["now"]["AWARD"] == "Defensive Player of the Year"]        # what the chart shows, when saved
    if len(saved):
        p["WIN_CHANCE"] = p["Player"].map(saved.set_index("Player")["CHANCE"]).fillna(0.0)
    p = p.sort_values("WIN_CHANCE", ascending=False).head(6)
    market = d["markets"]["dpoy"][0]
    des = d["dpoy_des"]
    rank, asg = lookup(des, "RANK"), lookup(des, "ASSIGNMENT_RANK")
    rows = []
    for _, r in p.iterrows():
        k = A.norm_name(r["Player"])
        rows.append((r["Player"], r["TEAM"], [pct(r["WIN_CHANCE"]), pct(market.get(k)), ordinal(rank.get(k)), ordinal(asg.get(k))], "", "#1A1C21"))
    top = des.iloc[0]
    leads = [lab for c, lab in (("ADVANCED_RANK", "advanced numbers"), ("DEFENDED_RANK", "opponent shooting"),
                                ("ACTIVITY_RANK", "activity"), ("ASSIGNMENT_RANK", "assignment")) if top[c] == 1]
    paras = [("What assignment means.",
              f"How good the scorers he guards are, ranked among {len(des)} rotation players. It counts toward the deserving "
              "rank. Centers rank low on it because they guard other centers or roam off the weakest scorer.")]
    if leads:
        paras.append((f"{top['Player']} deserves it most.",
                      "He leads the league in " + (", ".join(leads[:-1]) + " and " + leads[-1] if len(leads) > 1 else leads[0]) + "."))
    return table("Defensive Player of the Year", "t4", "minmax(0, 1fr) 56px 56px 72px 80px",
                 ["Voters", "Market", "Deserving", "Assignment"], rows, sortable=True, accent=ACCENT["dpoy"]), notes(paras)


# ---------------------------------------------------------------- All-NBA

def allnba_table(d):
    des = d["nba_des"]
    vote = d["nba"][d["nba"]["PROJECTED"] != ""]
    team_of = lookup(vote, "PROJECTED")
    chance = lookup(d["nba"], "CHANCE")
    saved = d["now"][d["now"]["AWARD"] == "All-NBA"]                 # match the chart when today was saved
    if len(saved):
        chance.update(lookup(saved, "CHANCE"))
    gp = lookup(d["nba"], "GP")
    team_games = lookup(d["nba"], "TEAM_GAMES")
    deserving = des[des["RANK"] <= 15]
    extra = vote[~vote["Player"].map(A.norm_name).isin(deserving["Player"].map(A.norm_name))]
    rank_all = lookup(des, "RANK")
    rows, ups, downs = [], [], []
    entries = [(r.RANK, r.Player, r.TEAM, r.DESERVES) for r in deserving.itertuples()]
    entries += [(rank_all.get(A.norm_name(r.Player)), r.Player, r.TEAM, "") for r in extra.itertuples()]
    for rank, name, team, deserves in entries:
        k = A.norm_name(name)
        v = team_of.get(k, "")
        dn, vn = TEAM_ORDER.get(deserves), TEAM_ORDER.get(v)
        arrow = "" if dn == vn else (" ↑" if vn and (not dn or vn < dn) else " ↓")
        if dn and vn and vn < dn:
            ups.append((name, v))
        elif dn and vn and vn > dn:
            downs.append((name, v))
        rows.append((name, team, [("@chip:" + deserves if deserves else "—", DIM),
                                  (("@chip:" + v if v else "—") + ("@arrow:" + arrow if arrow else ("" if v else "")), INK if arrow else "#5B616B"),
                                  pct(chance.get(k))],
                     f'<span role="cell" class="num r" style="font-size: 12px; color: {DIM}">{"—" if rank is None or pd.isna(rank) else int(rank)}</span>',
                     "#1A1C21", f' data-d="{deserves}" data-v="{v}"'))
    firsts_d = set(deserving.loc[deserving["DESERVES"] == "1st", "Player"])
    firsts_v = set(vote.loc[vote["PROJECTED"] == "1st", "Player"])
    paras = []
    if firsts_d == firsts_v:
        paras.append(("The First Team is settled.", ", ".join(sorted(firsts_d, key=lambda n: rank_all.get(A.norm_name(n), 99))[:-1])
                      + " and " + sorted(firsts_d, key=lambda n: rank_all.get(A.norm_name(n), 99))[-1] + " make it on both lists."))
    else:
        paras.append(("The First Team is up for grabs.", "The two lists share "
                      f"{len(firsts_d & firsts_v)} of five: voters pick {', '.join(sorted(firsts_v - firsts_d))}, the numbers "
                      f"{', '.join(sorted(firsts_d - firsts_v))}."))
    moved = []
    if ups:
        moved.append("voters lift " + _join([n for n, _ in ups]) + " a team")
    if downs:
        moved.append("drop " + _join([n for n, _ in downs]) + " one")
    if moved:
        paras.append(("The edges are where they split.", (moved[0][0].upper() + moved[0][1:] + (", and " + moved[1] if len(moved) > 1 else "")) + "."))
    out_d = [r for r in deserving.itertuples() if A.norm_name(r.Player) not in team_of]
    if out_d or len(extra):
        bits = []
        for r in out_d:
            bits.append(f"{r.Player} is {ordinal(r.RANK)[0]} in wins added, but voters give him {short(chance.get(A.norm_name(r.Player), 0))}")
        for r in extra.itertuples():
            k = A.norm_name(r.Player)
            rk = rank_all.get(k)
            bits.append(f"they take {r.Player} instead, {ordinal(rk)[0] if rk else 'well down'} in wins added"
                        + (f" after playing {int(gp[k])} of his team’s {int(team_games[k])} games" if gp.get(k, 99) < 0.8 * team_games.get(k, 0) else ""))
        paras.append(("Swaps." if len(bits) > 2 else "One swap.", "; ".join(bits) + "."))
    picker = ('<div class="seg" role="group" aria-label="Team shown">'
              + "".join(f'<button class="segb{" on" if t == "1st" else ""}" data-tier="{t}" style="--tc: {TIER[t][0]}; --tb: {TIER[t][1]}">'
                        f'{n} Team</button>' for t, n in (("1st", "First"), ("2nd", "Second"), ("3rd", "Third")))
              + '<button class="segb" data-tier="all" style="--tc: #EEF0F3; --tb: rgba(238,240,243,.08)">All 15</button></div>')
    html_out = picker + table("All-NBA", "tan", "28px minmax(0, 1fr) 76px 76px 64px", ["Deserves", "Voters", "Chance"], rows,
                     lead='<span role="columnheader" class="r">#</span>', accent=ACCENT["allnba"])
    return _chips(html_out), notes(
        paras, "An arrow marks a disagreement: ↑ voters put him on a higher team, ↓ lower or off. Chance is his chance of making "
               "any team; even the top players stop near 80%, because they still have to play 65 games.")


def _chips(text):
    """Turn the @chip:1st / @arrow: markers in the All-NBA table into tier chips: gold, silver, bronze."""
    import re

    def chip(m):
        tier, arrow = m.group(1), m.group(2) or ""
        fg, bg = TIER[tier]
        a = f'<span class="arr">{e(arrow.strip())}</span>' if arrow else ""
        return f'<span class="chip" style="color: {fg}; background: {bg}">{tier}</span>{a}'
    text = re.sub(r"@chip:(1st|2nd|3rd)(?:@arrow:([^<]+))?", chip, text)
    return re.sub(r"—@arrow:([^<]+)", lambda m: f'—<span class="arr">{e(m.group(1).strip())}</span>', text)


def _join(names):
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


# ---------------------------------------------------------------- page

CSS = """
body{margin:0;background:#0C0D10}
a{color:#A3A8B2;text-decoration:none}a:hover{color:#EEF0F3}
.num{font-family:'JetBrains Mono',ui-monospace,monospace;font-variant-numeric:tabular-nums}
.page{font-family:Inter,system-ui,sans-serif;color:#EEF0F3;background:#0C0D10;padding:40px 24px 64px;box-sizing:border-box}
.wrap{max-width:1120px;margin:0 auto;display:flex;flex-direction:column;gap:40px}
h1{margin:0;font-size:56px;line-height:1;font-weight:700;letter-spacing:-0.035em}
h2{margin:0;font-size:15px;font-weight:600}
.sub{font-size:12px;color:#7C828D}
section{border-top:1px solid #23262D;padding-top:28px}
.pair{display:flex;flex-wrap:wrap;gap:32px 48px}
.main{flex:999 1 560px;display:flex;flex-direction:column;gap:12px;min-width:0}
.side{flex:1 1 280px;display:flex;flex-direction:column;gap:12px;font-size:13px;line-height:1.6;color:#A3A8B2;padding-top:4px}
.side p,.card p{margin:0}.foot{font-size:12px;color:#7C828D}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,460px),1fr));gap:40px 48px}
.card{display:flex;flex-direction:column;gap:12px;min-width:0;font-size:12px;line-height:1.6;color:#A3A8B2}
.trow{display:grid;gap:8px;align-items:baseline;font-size:14px;padding:9px 0;border-bottom:1px solid #1A1C21;color:#EEF0F3}
.thead{font-size:11px;letter-spacing:0.06em;text-transform:uppercase;color:#7C828D;padding:0 0 8px;border-bottom:1px solid #23262D !important}
.trow .num{font-size:13px}.r{text-align:right}
.who{min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.bar{display:flex;flex-direction:column;gap:5px}
.barline{display:flex;justify-content:space-between;align-items:baseline;gap:8px;font-size:14px}
.key{display:inline-block;width:12px;height:2px;vertical-align:middle;margin-right:6px}
.legend{display:flex;flex-wrap:wrap;gap:16px;font-size:12px;color:#A3A8B2}
.pill{padding:6px 12px;border:1px solid #23262D;border-radius:999px;color:#A3A8B2}
.chart{overflow-x:auto}
.view[hidden],.trow[hidden]{display:none}
.seg{display:flex;flex-wrap:wrap;gap:6px;margin:2px 0 4px}
.segb{all:unset;cursor:pointer;font-size:12px;padding:5px 12px;border-radius:999px;border:1px solid #23262D;color:#A3A8B2}
.segb:hover{color:#EEF0F3}
.segb.on{color:var(--tc);background:var(--tb);border-color:var(--tc)}
.segb:focus-visible{outline:2px solid #6EA8FF;outline-offset:2px}
.hero{position:relative}
.hero::before{content:"";position:absolute;inset:-260px -400px -200px -400px;z-index:-1;pointer-events:none;
  background:radial-gradient(closest-side at 32% 48%,rgba(110,168,255,.15),transparent),
             radial-gradient(closest-side at 55% 40%,rgba(183,148,246,.10),transparent),
             radial-gradient(closest-side at 72% 58%,rgba(246,195,67,.06),transparent)}
.page{position:relative;z-index:0;overflow:hidden}
button.pill{font:inherit;font-size:13px;background:transparent;cursor:pointer;display:inline-flex;align-items:center;gap:8px}
button.pill:hover{color:#EEF0F3;border-color:#3A3F48}
.dot{width:8px;height:8px;border-radius:50%;display:inline-block}
.mark{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:8px;vertical-align:-1px}
.heat{display:inline-block;padding:2px 6px;border-radius:4px;margin:-2px -6px -2px 0}
.chip{display:inline-block;padding:2px 7px;border-radius:999px;font-size:12px;font-weight:500}
.arr{margin-left:4px;color:#EEF0F3}
button.sort{all:unset;cursor:pointer;display:inline-flex;align-items:center;gap:4px;text-transform:uppercase;letter-spacing:inherit}
button.sort:hover{color:#EEF0F3}
button.sort.on{color:var(--accent)}
button.sort .arrow::after{content:"";}
button.sort.on .arrow::after{content:"↓"}
button.sort.on.up .arrow::after{content:"↑"}
button.sort:focus-visible,button.pill:focus-visible{outline:2px solid #6EA8FF;outline-offset:2px}
@media (max-width:600px){
h1{font-size:40px}
.chart{direction:rtl}.chart svg{min-width:600px;direction:ltr}
.tbl .trow{gap:6px;font-size:13px}
.tbl .who{white-space:normal;overflow:visible}
.tbl .thead{font-size:9.5px;letter-spacing:.02em}
.t3 .trow{grid-template-columns:minmax(0,1fr) 48px 48px 64px !important}
.t4 .trow{grid-template-columns:minmax(0,1fr) 42px 44px 58px 64px !important}
.tan .trow{grid-template-columns:20px minmax(0,1fr) 54px 54px 40px !important}
}
"""


def page(d):
    wide, lead, chart, legend = mvp_chart(d)
    races = race_data(d)
    h, sub = headline(wide, lead)
    chart_inner = chart.split(">", 2)[2].rsplit("</svg>", 1)[0] if "<svg" in chart else ""      # no-script fallback: MVP
    mvp_t, mvp_n = mvp_table(d)
    mip_t, mip_n = mip_table(d)
    dpoy_t, dpoy_n = dpoy_table(d)
    nba_t, nba_n = allnba_table(d)
    mdays = [m[1] for m in d["markets"].values() if m[1] is not None]
    mday = day(max(mdays)) if mdays else "—"
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Awards race · {SEASON} · Court Notes</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&amp;family=JetBrains+Mono:wght@500&amp;display=swap" rel="stylesheet">
<style>{CSS}</style>
</head>
<body>
<div class="page"><div class="wrap">

<nav style="display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; font-size: 13px">
<a href="#" style="font-weight: 700; color: {INK}; letter-spacing: -0.01em">Court Notes</a>
<div style="display: flex; gap: 24px; flex-wrap: wrap"><a href="#" style="color: {INK}">Awards</a></div>
</nav>

<header class="hero" style="display: flex; flex-direction: column; gap: 14px">
<div style="font-size: 12px; letter-spacing: 0.12em; text-transform: uppercase; color: {DIM}">Awards race · {SEASON} · updated {day(d['today'])}</div>
<h1>{e(h)}</h1>
<p style="margin: 0; font-size: 19px; line-height: 1.5; max-width: 720px; color: {MUTED}">{e(sub)}</p>
<div role="tablist" aria-label="Award shown in the chart" style="display: flex; flex-wrap: wrap; gap: 8px; font-size: 13px">
{"".join(f'<button class="tab pill" role="tab" data-race="{k}"><span class="dot" style="background: {c}"></span>{e(lab)}</button>' for k, lab, _, _, c in RACES)}
</div>
</header>

<section id="chart" style="display: flex; flex-wrap: wrap; gap: 40px">
<div style="flex: 999 1 560px; display: flex; flex-direction: column; gap: 16px; min-width: 0">
<div style="display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 8px">
<h2 id="chart-title">MVP · chance of winning, day by day</h2><div class="legend" id="chart-legend">{legend}</div>
</div>
<div class="chart"><svg id="chart-svg" viewBox="0 0 700 300" style="width: 100%; height: auto" role="img">{chart_inner}</svg></div>
</div>
<div style="flex: 1 1 280px; display: flex; flex-direction: column; gap: 14px">
<div style="display: flex; flex-direction: column; gap: 3px"><h2 id="today-title">Today</h2><div class="sub" id="today-sub"></div></div>
<div id="today-bars" style="display: flex; flex-direction: column; gap: 14px"></div>
</div>
</section>

<section class="pair view" data-view="mvp" id="mvp-views">
<div class="main">{section_head('MVP · four ways to call it', 'Our voter model, the betting market, Basketball-Reference’s tracker, and who has earned it', ACCENT['mvp'])}{mvp_t}</div>
<div class="side">{mvp_n}</div>
</section>

<section class="pair view" data-view="mip" id="mip-view">
<div class="main">{section_head('Most Improved · three ways to call it', 'Our voter model’s chance of winning, beside the market and who has improved most', ACCENT['mip'])}{mip_t}</div>
<div class="side">{mip_n}</div>
</section>

<section class="pair view" data-view="dpoy" id="dpoy-view">
<div class="main">{section_head('Defensive Player · four ways to call it', 'Our voter model’s chance of winning, the market, who deserves it, and how hard his assignments are', ACCENT['dpoy'])}{dpoy_t}</div>
<div class="side">{dpoy_n}</div>
</section>

<section class="pair view" data-view="allnba" id="allnba-table">
<div class="main">{section_head('All-NBA · who deserves it, and where voters will put him', 'Ranked by wins added so far; five a team, no positions', ACCENT['allnba'])}{nba_t}</div>
<div class="side">{nba_n}</div>
</section>

<footer style="font-size: 12px; color: {DIM}; line-height: 1.6; border-top: 1px solid {LINE}; padding-top: 20px; max-width: 760px">
<span style="color: {MUTED}">How to read this.</span> The chart, the list beside it and every “Voters” column predict how voters
will vote, from models trained on every vote since 2015-16. “Deserving” ranks who has actually earned it, and the two can disagree.
“Market” is the Polymarket price on {mday}, with the house margin taken out; a dash means the market doesn’t list him.
Early in the season a hot or cold week moves these a lot.
</footer>

</div></div>
<script>{CHART_JS.replace("__RACES__", races)}</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(ROOT / "docs" / "index.html"))
    ap.add_argument("--publish", action="store_true", help="commit and push the page (only with the default --out)")
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = page(gather())
    for plain, accented in ACCENTS.items():                  # names come from the stats unaccented, in notes too
        text = text.replace(plain, accented).replace(last_name(plain), last_name(accented))
    out.write_text(text)
    print(f"wrote {out}")
    if args.publish:
        publish(out)


def publish(out):
    """Commit the page alone and push it. Nothing else in the working tree is staged."""
    git = ["git", "-C", str(ROOT)]
    rel = str(out.resolve().relative_to(ROOT))
    if not subprocess.run(git + ["status", "--porcelain", "--", rel], capture_output=True, text=True).stdout.strip():
        print("page unchanged: nothing to publish")
        return
    stamp = pd.Timestamp.now(tz="America/Los_Angeles").strftime("%Y-%m-%d")
    subprocess.run(git + ["commit", "-q", "-m", f"awards page: {stamp}", "--", rel], check=True)
    subprocess.run(git + ["-c", "credential.helper=", "-c", "credential.helper=!gh auth git-credential",
                          "push", "-q", "origin", "main"], check=True)
    print("🌐 pushed: https://siddharthravindran.github.io/nba-player-analytics/ (a minute or two to update)")


if __name__ == "__main__":
    main()
