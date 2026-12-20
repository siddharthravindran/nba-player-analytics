"""Team identity: what a team does, what it does well and badly, and how it guards the pick-and-roll, one view per team.

    from team_identity import *
    ids = identity_inputs(df_master)                  # style, skills, PnR scheme and coaches for the season (~1 minute)
    team_identity("GSW", ids)                         # one team: printed summary, the full table returned
    identity_table(ids, "style")                      # every team, one kind: ranks 1 (most / best) to 30

Nothing new is fetched; it puts together what the project already has:
  style   what a team chooses to do, ranked 1 = does it most (awards/coaches.team_coaching_stats): pace, shot diet
          (threes, rim, mid-range, corners), play-type mix (transition, isolation, pick-and-roll, cuts, spot-ups, off
          screens), ball movement, crashing the offensive glass, getting to the line, and the shots it gives up.
          COACH marks the stats follow_the_coach found travel with a coach who changes teams ("follows the coach"):
          those are likelier to be the coach's system than the roster's.
  skill   how well it does things, ranked 1 = best (team_stats.report_card's numbers, plus offensive and defensive
          rating and shot making): points per play by play type on both ends, rim and three-point finishing and
          defense, contests, ball security, rebounding.
  pnr     how it guards the pick-and-roll (pnr_defense.team_pnr_profile), ranked 1 = most: how often opponents run
          it, points allowed on it (ranked 1 = fewest), handler turnovers forced (aggressive coverage: blitzes,
          hedges), the roll man's share (what aggressive coverage gives up), centers ending handler plays (drop
          coverage) and centers guarding guards (switching). These describe a scheme; they don't name it.
  bigs    each of its centers' own split (pnr_defense.big_coverage), as percentiles among the league's centers: how much
          he guards guards (switch) and ends handler plays (drop). A team that mixes coverages shows it here: one big
          dropping, another switching (Cleveland 2025-26: Allen drop, Mobley switch; the real tags say a lean, 61/20 vs
          51/31 drop/switch, and the team columns are weak: see pnr_defense's notes).

Style is a choice and skill is a result: a team can run lots of isolation (style) and be bad at it (skill). Early in a
season both are noisy; the ranks are against this season's other 29 teams.
"""
import contextlib
import io

import numpy as np
import pandas as pd

__all__ = ["identity_inputs", "team_identity", "identity_table", "STYLE", "SKILL", "PNR"]

# stat: (label, higher is "more" / better)
STYLE = {
    "PACE": "pace", "FG3A_RATE": "shots from three", "RIM_FREQ": "shots at the rim", "MID_FREQ": "mid-range shots",
    "CORNER3_FREQ": "corner threes", "TRANSITION_FREQ": "transition plays", "ISO_FREQ": "isolation",
    "PNR_FREQ": "pick-and-roll (handler)", "CUT_FREQ": "cuts", "SPOTUP_FREQ": "spot-ups", "OFFSCREEN_FREQ": "plays off screens",
    "AST_PCT": "baskets assisted", "OREB_PCT": "crashing the offensive glass", "FTA_RATE": "getting to the line",
    "OPP_FG3A_RATE": "threes given up", "OPP_RIM_FREQ": "rim shots given up", "OPP_MID_FREQ": "mid-range shots given up",
    "OPP_TRANSITION_FREQ": "transition given up",
}
SKILL = {  # label, lower is better
    "ORTG": ("offense overall", False), "DRTG": ("defense overall", True),
    "HALF_COURT_OFF": ("half-court offense", False), "HALF_COURT_DEF": ("half-court defense", True),
    "TRANSITION_OFF": ("transition offense", False), "TRANSITION_DEF": ("transition defense", True),
    "PNR_OFF": ("pick-and-roll offense", False), "PNR_DEF": ("pick-and-roll defense", True),
    "ISO_OFF": ("isolation offense", False), "ISO_DEF": ("isolation defense", True),
    "SPOTUP_OFF": ("spot-up offense", False), "SPOTUP_DEF": ("spot-up defense", True),
    "RIM_OFF": ("finishing at the rim", False), "RIM_DEF": ("rim defense", True),
    "THREE_OFF": ("three-point shooting", False), "THREE_DEF": ("three-point defense", True),
    "MAKING": ("shot making beyond shot quality", False), "XEFG": ("shot quality", False),
    "CONTEST_RATE_DEF": ("contesting shots", False), "CONTEST_EFG_DEF": ("defending contested shots", True),
    "TM_TOV": ("ball security", True), "OPP_TOV_PCT": ("forcing turnovers", False),
    "OREB": ("offensive rebounding", False), "DREB": ("defensive rebounding", False),
}
PNR = {  # label, rank ascending (1 = smallest)
    "PNR_FREQ": ("opponents run pick-and-roll at them", False), "PNR_PPP": ("points allowed per pick-and-roll", True),
    "BH_TOV": ("handler turnovers forced (aggressive on the ball)", False),
    "RM_SHARE": ("roll man's share of the action (what aggressive coverage gives up)", False),
    "BIG_FINISH": ("center ends handler plays (drop coverage)", False),
    "SWITCH": ("centers guarding guards (switching)", False),
}
# From 2025-26, NBA.com's coverage tags (pipeline/ball_screens.py) replace BIG_FINISH and SWITCH, which were estimates
# (checked against the tags: the drop estimate had no signal, switch r 0.42).
PNR_TAGGED = {k: v for k, v in PNR.items() if k not in ("BIG_FINISH", "SWITCH")} | {
    "DROP": ("drop coverage, share of ball screens (NBA.com tags)", False),
    "SWITCH": ("switch, share of ball screens (NBA.com tags)", False),
    "BLITZ": ("blitz, share of ball screens (NBA.com tags)", False),
    "BS_PPP": ("points allowed per ball screen (NBA.com tags)", True),
}
EDGE = 5           # top or bottom five of 30 goes in the summary
BIGS_SHOWN = 3     # a team's centers in the summary, most matchup possessions first
LEAN = 2 / 3       # a big "leans" switch or drop at this percentile among centers on one signal and below half on the other


def identity_inputs(df_master, season=None, data=None, style=None, pnr=None, coaches=None, ftc=None, bigs=None):
    """Everything team_identity needs for `season` (default: the current one). Pass any piece you already have:
    data (team_stats.load_team_data), style (coaches.team_coaching_stats(current=True)), pnr
    (pnr_defense.team_pnr_profile(df_master)), coaches (coaches.fetch_coaches()), ftc (coaches.follow_the_coach),
    bigs (pnr_defense.big_coverage(df_master, season))."""
    from team_projection import CURRENT
    import coaches as C
    import team_stats as TS
    from pnr_defense import team_pnr_profile, big_coverage, fetch_pnr_defense

    season = season or CURRENT
    with contextlib.redirect_stdout(io.StringIO()):
        data = data or TS.load_team_data(season)
        style = C.team_coaching_stats(current=True) if style is None else style
        raw = fetch_pnr_defense() if pnr is None or bigs is None else None
        pnr = team_pnr_profile(df_master, raw) if pnr is None else pnr
        bigs = big_coverage(df_master, season, raw) if bigs is None else bigs
        coaches = C.fetch_coaches() if coaches is None else coaches
        ftc = C.follow_the_coach(style, coaches) if ftc is None else ftc
    st = style[style["SEASON"] == season].set_index("TEAM")
    raw, _ = TS._skill_values(data)
    skills = raw.join(st[[c for c in ("ORTG", "DRTG", "MAKING", "XEFG", "OPP_TOV_PCT") if c in st]], how="left")
    sch = pnr[pnr["SEASON"] == season].set_index("TEAM")
    tagged, bigs_tagged = False, None
    try:                                                       # the real coverage tags, where they exist
        import ball_screens as BS
        if season >= BS.FIRST:
            tm = BS.team_coverage(BS.load_pairs(season, max_age_days=1))
            sch = sch.drop(columns=[c for c in ("BIG_FINISH", "SWITCH") if c in sch]).join(
                tm[["Drop", "Switch", "Blitz", "PPP"]].rename(columns={"Drop": "DROP", "Switch": "SWITCH", "Blitz": "BLITZ", "PPP": "BS_PPP"}))
            tagged = True
            bigs_tagged = BS.big_coverage_tags(BS.load_pairs(season, max_age_days=1))
    except Exception as ex:
        print(f"⚠️ ball-screen tags left out, using the estimates ({type(ex).__name__}: {ex})")
    v = ftc.reset_index() if "STAT" not in ftc.columns else ftc
    v = v.set_index(v.columns[0])["VERDICT"]
    coach = coaches[coaches["SEASON"] == season].sort_values("ORDER").groupby("TEAM")["COACH"].last()
    return {"season": season, "style": st, "skill": skills, "pnr": sch, "pnr_spec": PNR_TAGGED if tagged else PNR, "bigs_tagged": bigs_tagged, "coach_stats": set(v[v == "follows the coach"].index),
            "coach": coach, "bigs": bigs}


def _lean(r):
    sw, dr = r["VS_GUARD_PCT"], r["BH_FIN_PCT"]
    if sw >= LEAN and dr < 0.5:
        return "leans switch"
    if dr >= LEAN and sw < 0.5:
        return "leans drop"
    return "both" if sw >= LEAN and dr >= LEAN else "neither strongly"


def _big(r):
    def pct(x):
        n = int(round(100 * x))
        return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"
    return (f"{r['PLAYER_NAME']} ({_lean(r)}: on guards {pct(r['VS_GUARD_PCT'])}, ends handler plays "
            f"{pct(r['BH_FIN_PCT'])}, {r['POSS']:.0f} poss)")


def _ranked(frame, spec, kind, coach_stats=()):
    rows = []
    for c, lab in spec.items():
        if c not in frame or frame[c].notna().sum() < 10:
            continue
        low = lab[1] if isinstance(lab, tuple) else False
        x = frame[c]
        rows.append(pd.DataFrame({"KIND": kind, "STAT": c, "LABEL": lab[0] if isinstance(lab, tuple) else lab,
                                  "VALUE": x, "LEAGUE": x.median(),
                                  "RANK": x.rank(ascending=low, method="min"),
                                  "COACH": c in coach_stats}))
    return pd.concat(rows).rename_axis("TEAM").reset_index()


def identity_table(ids, kind="style"):
    """Every team, one kind ('style', 'skill' or 'pnr'): RANK per stat, teams as rows."""
    spec = {"style": STYLE, "skill": SKILL, "pnr": ids.get("pnr_spec", PNR)}[kind]
    t = _ranked(ids[kind], spec, kind, ids["coach_stats"])
    return t.pivot(index="TEAM", columns="STAT", values="RANK")[[c for c in spec if c in set(t["STAT"])]].astype("Int64")


def _fmt(r):
    v = r["VALUE"]
    s = f"{v:.1f}" if abs(v) >= 2 else f"{v:.3f}"
    return f"{r['LABEL']} ({int(r['RANK'])}{'*' if r['COACH'] else ''}, {s})"


def team_identity(team, ids, show=True):
    """One team's identity: prints what it does most and least, what it's best and worst at, and its pick-and-roll
    scheme (ranks of 30; * = a stat that follows the coach); returns the full table (KIND, LABEL, VALUE, LEAGUE, RANK)."""
    parts = [_ranked(ids["style"], STYLE, "style", ids["coach_stats"]), _ranked(ids["skill"], SKILL, "skill"),
             _ranked(ids["pnr"], ids.get("pnr_spec", PNR), "pnr")]
    t = pd.concat(parts)
    t = t[t["TEAM"] == team].drop(columns="TEAM").reset_index(drop=True)
    if show:
        st, sk, pn = (t[t["KIND"] == k] for k in ("style", "skill", "pnr"))
        coach = ids["coach"].get(team, "?")
        print(f"{team} {ids['season']} (coach: {coach}). Ranks of 30; * = follows the coach.")
        print("  Does a lot:  " + "; ".join(_fmt(r) for _, r in st[st["RANK"] <= EDGE].sort_values("RANK").iterrows()))
        print("  Rarely:      " + "; ".join(_fmt(r) for _, r in st[st["RANK"] > 30 - EDGE].sort_values("RANK", ascending=False).iterrows()))
        print("  Good at:     " + "; ".join(_fmt(r) for _, r in sk[sk["RANK"] <= EDGE].sort_values("RANK").iterrows()))
        bad = sk[sk["RANK"] > 30 - EDGE]
        lab = "  Bad at:      "
        if bad.empty:                                                # nothing bottom-five: its weakest three
            bad, lab = sk.nlargest(3, "RANK"), "  Weakest:     "
        print(lab + "; ".join(_fmt(r) for _, r in bad.sort_values("RANK", ascending=False).iterrows()))
        print("  PnR defense: " + "; ".join(_fmt(r) for _, r in pn.iterrows()))
        tb = ids.get("bigs_tagged")
        if tb is not None and len(tb[tb["TEAM"] == team]):          # the tags: each big's own coverage mix
            tb = tb[tb["TEAM"] == team].head(BIGS_SHOWN)
            print("  Bigs (NBA.com coverage tags, share of screens he guarded): " + "; ".join(
                f"{r.NAME} (drop {r.Drop:.0f}%, switch {r.Switch:.0f}%, blitz {r.Blitz:.0f}%, {r.SCREENS:.0f} screens)" for r in tb.itertuples()))
            return t.round(3)
        b = ids.get("bigs")
        b = b[b["TEAM"] == team].head(BIGS_SHOWN) if b is not None else b
        if b is not None and len(b):
            print("  Bigs (percentile among centers): " + "; ".join(_big(r) for _, r in b.iterrows()))
    return t.round(3)
