"""The "All stats" section on a player's page: shooting, play types, playmaking, advanced, defense, rebounding and
hustle, each stat with how much he does it and his rank in the league.

Two rules keep the ranks honest:
  - The pool is rotation players: MIN_MIN minutes a game and half his team's games (as the Skills pages).
  - A rate (a percentage, points a play) is ranked only among players with enough attempts a game; a player short of
    that still sees his number, dimmed, with the volume it takes ("needs 1.5+"), and never a rank.
All from NBA.com's tracking, play-type, hustle and advanced numbers in the master (refreshed nightly).
"""
import pandas as pd

MIN_MIN, GP_SHARE = 12.0, 0.5
BEST_SHOWN, BEST_MAX_RANK, BEST_TOP_SHARE = 4, 30, 0.25     # "where he ranks highest": his four best ranks, in the top quarter
NOT_BEST = {"Miles run", "Average speed, mph", "Loose balls recovered", "Passes", "Touches", "Minutes with the ball", "Box-outs",
            "Minutes", "Turnovers per 100 plays"}   # how much he's out there, not what he's best at
# near-twins: only the better of each pair gets a box
FAMILY = {k: i for i, ks in enumerate([
    ("Assists", "Potential assists", "Points from his assists", "Hockey assists", "Assist rate: teammates' baskets he assists"),
    ("Catch-and-shoot threes", "Open threes (defender 4+ feet away)", "Above-the-break threes", "Three-point %", "Threes made", "Spot-ups"),
    ("True shooting", "Effective field goal %", "Field goal %"),
    ("Rebounds", "Defensive rebound rate", "Contested rebounds", "Offensive rebound rate", "Rebound chances he grabs"),
    ("Drives", "Shooting on drives"), ("Steals", "Deflections"), ("Points", "Usage: share of team plays he finishes"),
    ("Net rating, on minus off", "Points allowed per 100, on minus off"),
    ("Opponents' shooting at the rim", "Opponents' shooting against their usual")]) for k in ks}


def _tot(m, cols):
    """Season totals from per-game columns with two decimals (exact: per game x games, rounded)."""
    return sum((m[c].fillna(0) * m["GP"]).round() for c in cols)


EXACT = ("FGA", "FG3A", "FTA")


def _exact(m):
    """This season's shots, threes and free throws a game from NBA.com's game log. The averages come with one decimal,
    so times games they can miss by a few (Moritz Wagner: 1.8 x 19 = 34, he had taken 35)."""
    try:
        import ask_data
        import build_awards as B
        log = ask_data._log()
        if log is None:
            return m
        t = log.groupby(log["PLAYER_ID"].astype("int64")).agg(G=("GAME_ID", "nunique"), **{c: (c, "sum") for c in EXACT})
    except Exception as ex:
        print(f"⚠️ exact attempts not read ({type(ex).__name__}: {ex})")
        return m
    pid = m["PLAYER_ID"].astype("int64")
    ok = (m["SEASON"] == B.SEASON) & (m["SEASON_TYPE"] == "Regular Season") & (pid.map(t["G"]) == m["GP"])
    for c in EXACT:
        m[c] = m[c].where(~ok, pid.map(t[c]) / m["GP"])
    return m


def _derived(m):
    m = _exact(m.copy())
    for name, parts in (("OPEN3", ("4_6", "6P")), ("TIGHT3", ("0_2", "2_4"))):
        made = _tot(m, [f"CLOSESTDEF_{p}_FG3M" for p in parts])
        att = _tot(m, [f"CLOSESTDEF_{p}_FG3A" for p in parts])
        m[f"{name}_PCT"], m[f"{name}_A"] = made / att.where(att > 0), att / m["GP"]
    return m


# (label, value column, format, volume column or None, volume needed a game to be ranked, lower is better)
# formats: pct (a share, shown x100), ppp (two decimals), n (one decimal), n2 (two decimals), pm (signed), pmpct
GROUPS = [
    ("Basics", "", [
        ("Points", "PTS", "n", None, 0, False),
        ("Rebounds", "REB", "n", None, 0, False),
        ("Assists", "AST", "n", None, 0, False),
        ("Field goal %", "FG_PCT", "pct", "FGA", 4.0, False),
        ("Three-point %", "FG3_PCT", "pct", "FG3A", 1.5, False),
        ("Free throw %", "FT_PCT", "pct", "FTA", 1.5, False),
        ("Threes made", "FG3M", "n", None, 0, False),
        ("Minutes", "MIN", "n", None, 0, False)]),
    ("Shooting", "", [
        ("At the rim", "Restricted_Area_FG_PCT", "pct", "Restricted_Area_FGA", 1.5, False),
        ("In the paint, outside the rim", "In_The_Paint_Non_RA_FG_PCT", "pct", "In_The_Paint_Non_RA_FGA", 1.0, False),
        ("Mid-range", "Mid_Range_FG_PCT", "pct", "Mid_Range_FGA", 1.0, False),
        ("Corner threes", "Corner_3_FG_PCT", "pct", "Corner_3_FGA", 0.8, False),
        ("Above-the-break threes", "Above_the_Break_3_FG_PCT", "pct", "Above_the_Break_3_FGA", 1.5, False),
        ("Catch-and-shoot threes", "CATCH_SHOOT_FG3_PCT", "pct", "CATCH_SHOOT_FG3A", 1.5, False),
        ("Pull-up threes", "PULL_UP_FG3_PCT", "pct", "PULL_UP_FG3A", 1.0, False),
        ("Pull-up jumpers, twos and threes", "PULL_UP_FG_PCT", "pct", "PULL_UP_FGA", 2.0, False),
        ("Open threes (defender 4+ feet away)", "OPEN3_PCT", "pct", "OPEN3_A", 1.5, False),
        ("Contested threes (defender within 4 feet)", "TIGHT3_PCT", "pct", "TIGHT3_A", 0.7, False)]),
    ("Play types", "1.00 points a play is about average for a half-court play; transition and cuts run higher", [
        ("Pick-and-roll, handling", "PNRBH_PPP", "ppp", "PNRBH_POSS", 2.0, False),
        ("Pick-and-roll, rolling", "RM_PPP", "ppp", "RM_POSS", 1.0, False),
        ("Isolation", "ISO_PPP", "ppp", "ISO_POSS", 1.0, False),
        ("Post-ups", "POST_PPP", "ppp", "POST_POSS", 0.8, False),
        ("Spot-ups", "SPOT_PPP", "ppp", "SPOT_POSS", 1.5, False),
        ("Transition", "TRANS_PPP", "ppp", "TRANS_POSS", 1.5, False),
        ("Handoffs", "DHO_PPP", "ppp", "DHO_POSS", 0.8, False),
        ("Off screens", "OFFSCREEN_PPP", "ppp", "OFFSCREEN_POSS", 0.8, False),
        ("Cuts", "CUT_PPP", "ppp", "CUT_POSS", 0.8, False),
        ("Putbacks", "PUTBACK_PPP", "ppp", "PUTBACK_POSS", 0.6, False)]),
    ("Playmaking", "", [
        ("Touches", "TOUCHES", "n", None, 0, False),
        ("Minutes with the ball", "TIME_OF_POSS", "n", None, 0, False),
        ("Drives", "DRIVES", "n", None, 0, False),
        ("Shooting on drives", "DRIVE_FG_PCT", "pct", "DRIVE_FGA", 2.0, False),
        ("Passes", "PASSES_MADE", "n", None, 0, False),
        ("Potential assists", "POTENTIAL_AST", "n", None, 0, False),
        ("Points from his assists", "AST_POINTS_CREATED", "n", None, 0, False),
        ("Hockey assists", "SECONDARY_AST", "n", None, 0, False),
        ("Assists per turnover", "AST_TO", "n2", "AST", 2.0, False)]),
    ("Advanced", "", [
        ("Usage: share of team plays he finishes", "USG_PCT", "pct", None, 0, False),
        ("True shooting", "TS_PCT", "pct", "FGA", 4.0, False),
        ("Effective field goal %", "EFG_PCT", "pct", "FGA", 4.0, False),
        ("Assist rate: teammates' baskets he assists", "AST_PCT", "pct", None, 0, False),
        ("Turnovers per 100 plays", "TM_TOV_PCT", "n", None, 0, True),
        ("Baskets nobody assisted", "PCT_UAST_FGM", "pct", "FGM", 2.0, False),
        ("Net rating, on minus off", "ONOFF_NET_RATING", "pm", None, 0, False)]),
    ("Defense", "", [
        ("Opponents' shooting at the rim", "DEF_RIM_FG_PCT", "pct", "DEF_RIM_FGA", 2.0, True),
        ("Opponents' shooting against their usual", "PCT_PLUSMINUS", "pmpct", "D_FGA", 6.0, True),
        ("Shots contested", "CONTESTED_SHOTS", "n", None, 0, False),
        ("Deflections", "DEFLECTIONS", "n", None, 0, False),
        ("Steals", "STL", "n", None, 0, False),
        ("Blocks", "BLK", "n", None, 0, False),
        ("Points allowed per 100, on minus off", "ONOFF_DEF_RATING", "pm", None, 0, True)]),
    ("Rebounding & hustle", "", [
        ("Offensive rebound rate", "OREB_PCT", "pct", None, 0, False),
        ("Defensive rebound rate", "DREB_PCT", "pct", None, 0, False),
        ("Contested rebounds", "REB_CONTEST", "n", None, 0, False),
        ("Rebound chances he grabs", "REB_CHANCE_PCT", "pct", "REB_CHANCES", 4.0, False),
        ("Box-outs", "BOX_OUTS", "n", None, 0, False),
        ("Screen assists", "SCREEN_ASSISTS", "n", None, 0, False),
        ("Loose balls recovered", "LOOSE_BALLS_RECOVERED", "n", None, 0, False),
        ("Miles run", "DIST_MILES", "n", None, 0, False),
        ("Average speed, mph", "AVG_SPEED", "n2", None, 0, False)]),
]
UNIT = {"FGM": "baskets", "AST": "assists", "D_FGA": "shots", "REB_CHANCES": "chances"}      # what a volume counts; "plays" and "shots" otherwise
FMT = {"pct": lambda v: f"{v * 100:.1f}%", "ppp": lambda v: f"{v:.2f}", "n": lambda v: f"{v:.1f}", "n2": lambda v: f"{v:.2f}",
       "pm": lambda v: f"{v:+.1f}".replace("-", "−"), "pmpct": lambda v: f"{v:+.1f}".replace("-", "−") + " pts"}


def rotation(m):
    """Who can be ranked: MIN_MIN minutes a game and GP_SHARE of his team's games. Ask uses the same rule, for every
    season and for the playoffs (grouped by season and season type)."""
    team_gp = m.groupby(["SEASON", "SEASON_TYPE", "TEAM_ABBREVIATION"])["GP"].transform("max")
    return (m["MIN"] >= MIN_MIN) & (m["GP"] >= GP_SHARE * team_gp)


ENOUGH = 25        # attempts in all, for any stat with a minimum: a team's games so far, up to this


# stats nearly everyone piles up need twice that (Moritz Wagner led three-point % on 34 attempts, Curry had 158)
COMMON = {"FG3_PCT", "CATCH_SHOOT_FG3_PCT", "OPEN3_PCT", "SPOT_PPP"}


def times(col):
    return 2 if col in COMMON else 1


def floor(m):
    """The attempts in all a percentage needs: 25, or one per team game while there have been fewer (October, the
    playoffs). 0.8 a game alone let 14 corner threes lead the league (Muse, Dec 21)."""
    return m.groupby(["SEASON", "SEASON_TYPE", "TEAM_ABBREVIATION"])["GP"].transform("max").clip(upper=ENOUGH)


def total(m, vol):
    """A season's attempts, from the average a game (whole numbers, as Ask rounds them): exact for EXACT this season,
    within a few for the rest."""
    return (m[vol].fillna(0) * m["GP"] + 0.5 + 1e-6) // 1


def a_game(m, vol):
    """The attempts a game the minimum is checked on: as shown, one decimal, for the exact ones (3.96 reads 4.0)."""
    v = m[vol].fillna(0)
    return (v * 10 + 0.5 + 1e-6) // 1 / 10 if vol in EXACT else v


def minimums():
    """{stat column: [attempts column, how many a game, how many times the floor in all]} for every stat that needs a volume."""
    return {col: [vol, need, times(col)] for _, _, stats in GROUPS for _, col, _, vol, need, _ in stats if vol}


def _shown(v):
    """Four significant figures, as Ask's data files keep them: two players level at +1.3 tie, whatever the 15th decimal."""
    return v.map(lambda x: float(f"{x:.4g}"))


def prepare(master, B):
    """This season's rows with every stat's rank among the players who qualify: {stat: (ranks by player id, pool size)}."""
    m = master[(master["SEASON"] == B.SEASON) & (master["SEASON_TYPE"] == "Regular Season")].drop_duplicates("PLAYER_ID")
    m = _derived(m)
    m.index = m["PLAYER_ID"].astype(int)
    in_rotation, least = rotation(m), floor(m)
    m["FLOOR"] = least
    ranks = {}
    for _, _, stats in GROUPS:
        for label, col, _, vol, need, low in stats:
            if col not in m:
                continue
            ok = in_rotation & m[col].notna() & ((a_game(m, vol) >= need) & (total(m, vol) >= least * times(col)) if vol else True)
            ranks[label] = (_shown(m.loc[ok, col]).rank(ascending=low, method="min").astype(int), int(ok.sum()))
    return m, in_rotation, ranks


def section(ready, pid, B, last):
    """The section's html for one player, or "" when he has no numbers yet."""
    m, in_rotation, ranks = ready
    if pid not in m.index or pd.isna(m.at[pid, "PTS"]):
        return ""
    r = m.loc[pid]
    dimst, asb = f'style="color:{B.DIM}"', '<span class="asb" aria-hidden="true">{}</span>'
    tabs, panels, best = "", "", []
    for i, (group, volnote, stats) in enumerate(GROUPS):
        rows, has_vol = "", any(s[3] for s in stats)
        for label, col, fmt, vol, need, low in stats:
            if label not in ranks:
                continue
            v, a = r[col], (r[vol] if vol else None)
            if pd.isna(v) or (vol and (pd.isna(a) or a <= 0)):
                val, rk, bar, a, dim = "none", "", "", None, True
            else:
                val, (order, n), dim = FMT[fmt](v), ranks[label], False
                if pid in order.index:
                    k = int(order[pid])
                    share = 1 - (k - 1) / max(n - 1, 1)
                    rk = f'<b>{B.ordinal(k)[0]}</b> of {n}'
                    bar = f'<i style="width:{max(share * 100, 2):.0f}%"></i>'
                    if label not in NOT_BEST:
                        best.append((k, -n, k / n, label, label.split(":")[0].split(" (")[0],
                                     val + (" points a play" if fmt == "ppp" else " a game" if fmt == "n" else "")))
                else:
                    rk, bar, dim = ("few minutes" if not in_rotation.get(pid) else f"needs {need:g}+" if a is None or pd.isna(a) or a < need else f"{r['FLOOR'] * times(col):.0f}+ total"), "", True
            unit = UNIT.get(vol) or ("plays" if str(vol).endswith("_POSS") else "free throws" if vol == "FTA" else "shots")
            vtxt = "" if a is None or pd.isna(a) else f'{a:.1f} <small>{unit}</small>'
            rows += (f'<div class="trow body asr" role="row"><span role="cell">{B.e(label)}</span>'
                     f'<span role="cell" class="num r" style="color:{B.DIM}">{vtxt}</span><span role="cell" class="num r"{chr(32) + dimst if dim else ""}>{val}</span>'
                     f'<span role="cell" class="ask"><span>{rk}</span>{asb.format(bar) if bar else ""}</span></div>')
        head = (f'<div class="trow thead asr" role="row"><span role="columnheader">{B.e(group)}</span>'
                f'<span role="columnheader" class="r">{"A game" if has_vol else ""}</span><span role="columnheader" class="r">{"Points a play" if group == "Play types" else ""}</span>'
                f'<span role="columnheader">League rank</span></div>')
        tabs += f'<button type="button" class="pill{" on" if i == 0 else ""}" data-as="{i}" aria-pressed="{"true" if i == 0 else "false"}">{B.e(group)}</button>'
        note = f'<p class="foot">{B.e(volnote[0].upper() + volnote[1:])}.</p>' if volnote else ""
        panels += f'<div class="asp" data-as="{i}"><div class="tbl" role="table" aria-label="{B.e(group)}">{head}{rows}</div>{note}</div>'
    seen, picks = set(), []
    for b in sorted(best):
        fam = FAMILY.get(b[3], b[3])
        if b[0] <= BEST_MAX_RANK and b[2] <= BEST_TOP_SHARE and fam not in seen:
            seen.add(fam)
            picks.append(b)
    best = picks[:BEST_SHOWN]
    top = ('<div class="asbest">' + "".join(f'<div><b>{B.ordinal(k)[0]}</b><span>{B.e(lab)}</span><span class="num">{val}</span></div>'
                                            for k, _, _, _, lab, val in best) + "</div>") if best else ""
    pool = ("" if in_rotation.get(pid) else f" {B.e(last)} hasn’t played enough to be ranked yet.")
    return (f'<section class="card" id="all-stats">{B.section_head("All stats", f"{B.SEASON} regular season. Ranked best first among rotation players: 12 minutes a game and half their team’s games")}'
            f'<div class="sub">{int(r["GP"])} game{"" if r["GP"] == 1 else "s"}, {r["MIN"]:.1f} minutes a game</div>'
            + (f'<div class="sub">Where he ranks highest</div>{top}' if top else "")
            + f'<div class="astabs" role="group" aria-label="Kind of stat">{tabs}</div>{panels}'
            f'<p class="foot">“Needs 1.5+” means a player has to average that many a game to be ranked, and “25+ total” that he needs that many in all, so a few lucky shots can’t top a list. '
            f'On defense and turnovers, 1st is the lowest where lower is better.{pool}</p>{SCRIPT}</section>')


CSS = """
#all-stats{scroll-margin-top:70px}
.astabs{display:flex;flex-wrap:wrap;gap:8px}.astabs .pill{background:none;font:inherit;font-size:13px;cursor:pointer}.astabs .pill.on{color:#EEF0F3;border-color:#6EA8FF;background:rgba(110,168,255,.10)}
.asr{grid-template-columns:minmax(0,1fr) 120px 84px 190px}.asr small{font:12px Inter,sans-serif;color:#7C828D}.ask{display:flex;align-items:center;gap:10px;font-size:13px;color:#7C828D;padding-left:14px}.ask>span:first-child{width:86px;white-space:nowrap}.ask b{color:#EEF0F3;font-weight:600}
.thead.asr>:last-child{padding-left:14px}
.asb{flex:1;height:4px;border-radius:2px;background:#1E2128;overflow:hidden}.asb i{display:block;height:100%;border-radius:2px;background:#6EA8FF}
.asbest{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}.asbest div{display:flex;flex-direction:column;gap:2px;padding:12px 14px;border:1px solid #23262D;border-radius:10px;font-size:13px;color:#A3A8B2}.asbest b{font-size:22px;font-weight:600;color:#EEF0F3}
@media (max-width:600px){.asr{grid-template-columns:minmax(0,1fr) 52px 56px 84px !important}.asr small{display:block;font-size:11px}.ask{padding-left:6px;flex-direction:column;align-items:stretch;gap:5px}.ask>span:first-child{width:auto}.thead.asr>:last-child{padding-left:6px}.asb{flex:none}.asbest{grid-template-columns:1fr 1fr}}
"""
SCRIPT = ("<script>(function(){var s=document.getElementById('all-stats'),b=s.querySelectorAll('button[data-as]'),p=s.querySelectorAll('.asp');"
          "function show(i){b.forEach(function(x){var on=x.dataset.as===i;x.classList.toggle('on',on);x.setAttribute('aria-pressed',on)});"
          "p.forEach(function(x){x.hidden=x.dataset.as!==i})}"
          "b.forEach(function(x){x.onclick=function(){show(x.dataset.as)}});show('0')})()</script>")
