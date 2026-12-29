"""Team pages' "Roster stats" card: the roster's numbers in six tabs (scoring, shooting, playmaking, defense, rebounding,
play types), each value with its league percentile among rotation players. The user's idea, Dec 29, 2026, after seeing
a roster table posted on X; ours is our own layout and our own saved data (data/df_master_current.parquet, the same
frame Ask reads), so it makes no requests.

    card(B, d, team) -> html, or "" when there's nothing to show
"""
import html
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

# (column, header, format, sample column (per game), what the sample counts)
#   format: "1" one decimal, "2" two decimals, "%" a 0-1 share shown as a percentage
TABS = [
    ("Scoring", [("PTS", "Pts", "1", None), ("USG_PCT", "Usage", "%", None), ("TS_PCT", "TS%", "%", "FGA"),
                 ("FTA", "FTA", "1", None), ("DRIVES", "Drives", "1", None)]),
    ("Shooting", [("FG3A", "3PA", "1", None), ("FG3_PCT", "3P%", "%", "FG3A"), ("CATCH_SHOOT_FG3_PCT", "C&S 3P%", "%", "CATCH_SHOOT_FG3A"),
                  ("PULL_UP_FG3_PCT", "Pull-up 3P%", "%", "PULL_UP_FG3A"), ("Mid_Range_FG_PCT", "Mid FG%", "%", "Mid_Range_FGA")]),
    ("Playmaking", [("AST", "Ast", "1", None), ("AST_PCT", "Ast%", "%", None), ("POTENTIAL_AST", "Pot. ast", "1", None),
                    ("AST_TO", "Ast/TO", "2", None), ("TOV", "TOV", "1", None)]),
    ("Defense", [("STL", "Stl", "1", None), ("BLK", "Blk", "1", None), ("DEFLECTIONS", "Defl.", "1", None),
                 ("RIM_SAVED", "Rim saved/100", "s1", None), ("DEF_RIM_FG_PCT", "Opp. rim FG%", "%", "DEF_RIM_FGA")]),
    ("Rebounding", [("OREB_PCT", "OReb%", "%", None), ("DREB_PCT", "DReb%", "%", None), ("OREB", "OReb", "1", None),
                    ("DREB", "DReb", "1", None), ("BOX_OUTS", "Box-outs", "1", None)]),
    ("Creating", [("ISO_PPP", "Iso", "2", "ISO_POSS"), ("PNRBH_PPP", "P&R handler", "2", "PNRBH_POSS"), ("POST_PPP", "Post-up", "2", "POST_POSS"),
                  ("DHO_PPP", "Handoff", "2", "DHO_POSS"), ("OFFSCREEN_PPP", "Off screen", "2", "OFFSCREEN_POSS")]),
    ("Finishing", [("RM_PPP", "Roll man", "2", "RM_POSS"), ("CUT_PPP", "Cut", "2", "CUT_POSS"), ("SPOT_PPP", "Spot-up", "2", "SPOT_POSS"),
                   ("TRANS_PPP", "Transition", "2", "TRANS_POSS"), ("PUTBACK_PPP", "Putback", "2", "PUTBACK_POSS")]),
]
LOWER = {"TOV", "DEF_RIM_FG_PCT"}
MIN_SAMPLE = 25          # attempts or plays over the season before a rate is shown (all_stats.floor's 25)


@lru_cache(maxsize=1)
def _season(season):
    """This season's regular-season rows, one per player (season totals, his latest team), with the rotation flag."""
    import all_stats
    import ask_data
    raw = pd.read_parquet(ROOT / "data" / "df_master_current.parquet")
    raw = raw.reset_index() if isinstance(raw.index, pd.MultiIndex) else raw
    m = all_stats._derived(ask_data._master(raw))
    m["ROTATION"] = all_stats.rotation(m).astype(int)
    c = m[(m["SEASON"] == season) & (m["SEASON_TYPE"] == "Regular Season")].drop_duplicates("PLAYER_NAME", keep="last").copy()
    c["RIM_SAVED"] = np.nan
    try:                          # rim points saved per 100 opponent shots (pipeline/rim_saved.py); left blank if it's not there
        import rim_saved
        f = rim_saved.OUT / f"rim_saved_{season}.parquet"
        if f.exists():
            r = pd.read_parquet(f)
            r = r[r.shots >= rim_saved.MIN_SHOTS]
            c["RIM_SAVED"] = c["PLAYER_ID"].astype(str).map(r.set_index(r.PLAYER_ID.astype(str))["saved"]).values
    except Exception as ex:
        print(f"⚠️ rim points saved left out of roster stats ({type(ex).__name__}: {ex})")
    return c.set_index("PLAYER_NAME")


def _shown(df, col, samp):
    """The values a cell may show: a rate only with MIN_SAMPLE attempts/plays over the season."""
    v = pd.to_numeric(df[col], errors="coerce") if col in df else pd.Series(np.nan, index=df.index)
    if samp:
        n = pd.to_numeric(df[samp], errors="coerce").fillna(0) * pd.to_numeric(df["GP"], errors="coerce").fillna(0) if samp in df else 0
        v = v.where(n >= MIN_SAMPLE)
    return v


def _pctile(pool, col, samp):
    """value -> league percentile among rotation players with enough sample (100 = best)."""
    v = _shown(pool, col, samp).dropna().to_numpy()
    if not len(v):
        return lambda x: None
    lower = col in LOWER
    def f(x):
        if x is None or pd.isna(x):
            return None
        p = ((v > x).sum() + 0.5 * (v == x).sum()) / len(v) if lower else ((v < x).sum() + 0.5 * (v == x).sum()) / len(v)
        return int(round(100 * p))
    return f


def _fmt(x, f):
    if x is None or pd.isna(x):
        return None
    if f == "s1":
        return f"{x:+.1f}"
    return f"{100 * x:.1f}" if f == "%" else f"{x:.{int(f)}f}"


def card(B, d, team):
    try:
        c = _season(B.SEASON)
    except Exception as ex:
        print(f"⚠️ roster stats left out ({type(ex).__name__}: {ex})")
        return ""
    ro = d["roster"]
    names = [n for n in ro[ro["TEAM"] == team].sort_values("MPG", ascending=False, na_position="last")["NAME"] if n in c.index]
    names = [n for n in names if (c.loc[n, "GP"] or 0) > 0]
    if len(names) < 3:
        return ""
    pool = c[c["ROTATION"] == 1]
    e = html.escape
    DIM, INK, MUTED = B.DIM, B.INK, B.MUTED
    uid = f"rs-{team.lower()}"
    cols = "minmax(0,1fr) repeat(5, 62px)"
    tabs, panes = [], []
    for k, (tab, stats) in enumerate(TABS):
        tabs.append(f'<button type="button" role="tab" class="pill{" on" if k == 0 else ""}" data-p="{k}" aria-selected="{"true" if k == 0 else "false"}">{e(tab)}</button>')
        head = (f'<div role="row" class="trow thead" style="grid-template-columns:{cols}"><span role="columnheader">Player</span>'
                + "".join(f'<span role="columnheader" class="r">{e(h)}</span>' for _, h, _, _ in stats) + "</div>")
        pct = {col: _pctile(pool, col, samp) for col, _, _, samp in stats}
        vals = {col: _shown(c.loc[names], col, samp) for col, _, _, samp in stats}
        rows = ""
        for n in names:
            cells = ""
            for col, _, f, _ in stats:
                x = vals[col].get(n)
                s = _fmt(x, f)
                if s is None:
                    cells += f'<span role="cell" class="num r" style="color:{DIM}">—</span>'
                    continue
                p = pct[col](x)
                tone = "#6EA8FF" if p is not None and p >= 80 else "#F6AD55" if p is not None and p <= 20 else DIM
                cells += (f'<span role="cell" class="num r" style="color:{INK}">{s}'
                          + (f'<span class="rsp" style="color:{tone}">{p}</span>' if p is not None else "") + "</span>")
            gp, mpg = int(c.loc[n, "GP"]), c.loc[n, "MIN"]
            rows += (f'<div role="row" class="trow body" style="grid-template-columns:{cols}"><span role="cell" class="who">{B.plink(n)} '
                     f'<span class="sub">{gp} g · {mpg:.0f} min</span></span>{cells}</div>')
        panes.append(f'<div role="tabpanel" class="rsv" data-p="{k}"{"" if k == 0 else " hidden"}><div role="table" class="tbl" aria-label="{e(tab)}">{head}{rows}</div></div>')
    name = B.TEAMS_FULL.get(team, team) if hasattr(B, "TEAMS_FULL") else team
    css = (f'<style>#{uid} .pill.on{{color:#EEF0F3;border-color:#6EA8FF;background:rgba(110,168,255,.12)}}'
           f'#{uid} .rsp{{display:block;font-size:11px;line-height:1.2}}'
           f'@media (max-width:640px){{#{uid} .trow{{grid-template-columns:minmax(0,1fr) repeat(5,44px) !important;gap:4px}}#{uid} .num{{font-size:12px}}#{uid} .who .sub{{display:block;font-size:11px}}#{uid} .thead span{{font-size:10px}}}}</style>')
    js = (f'<script>(function(){{var r=document.getElementById("{uid}");r.querySelectorAll("[role=tab]").forEach(function(b){{b.onclick=function(){{'
          f'r.querySelectorAll("[role=tab]").forEach(function(x){{var on=x===b;x.classList.toggle("on",on);x.setAttribute("aria-selected",on)}});'
          f'r.querySelectorAll(".rsv").forEach(function(p){{p.hidden=p.dataset.p!==b.dataset.p}})}}}})}})()</script>')
    return (f'<section class="card">{B.section_head("Roster stats", "Per game this season, by minutes. The small number under each is his percentile among the league’s rotation players (100 is best; blue top 20%, orange bottom 20%)")}'
            f'<div id="{uid}">{css}<div role="tablist" aria-label="Stats shown" style="display:flex;flex-wrap:wrap;gap:8px;margin:4px 0 12px">{"".join(tabs)}</div>'
            f'{"".join(panes)}</div>'
            f'<p class="foot">Shooting rates need {MIN_SAMPLE} attempts this season and play types {MIN_SAMPLE} plays, or they show a dash. '
            f'Play types are points per play. Rim saved/100: points he saves per 100 opponent shots while he’s on the floor, by keeping shots away from the rim and making the ones taken there miss (adjusted for teammates and the offense, steadied by his last four seasons; see <a href="skills/rim-protection.html" style="text-decoration:underline">Rim protection</a>). Traded players show their whole season, both teams. <a href="play-types.html" style="text-decoration:underline">Play types for every player</a>.</p>'
            f'{js}</section>')
