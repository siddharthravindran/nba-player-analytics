"""Who owns which draft pick, and what each holding is worth, swaps and "least favorable of" picks included.

    from pick_ownership import *
    hold = pick_holdings(curve, odds, proj)       # every pick a team holds, 2027-2033, in $M
    team_picks("PHX", hold)                       # one team's
    stepien("PHX", hold)                          # drafts with no 1st two years running ('' = fine)

Data: data/pick_ownership_realgm.json, a copy of RealGM's future-draft table
(https://basketball.realgm.com/nba/draft/future_drafts/team), saved by hand: RealGM
refuses scripted requests. It only changes when picks are traded; to refresh, open the
page in a browser, collect each team table's rows (team, year, first-round cell,
second-round cell, line breaks joined with " | ") and save them in the same format.

Each cell lists what a team holds in a draft, one clause per line, and a count. A
clause becomes an expression over the teams' draft slots:
    ("team", code, lo, hi)        that team's pick, conveying only at slots lo-hi
    ("rank", k, members, min_n)   the k-th most favorable (k=1 best, k=-1 worst) of the members that convey;
                                  min_n: needs that many to convey ("most / two most favorable")
    ("gate", first, expr)         expr, but only if `first` conveys ("2-30 Own or SAN")
Value is by simulation: every team's slot is drawn on its own from draft_picks'
odds (this season's from the projection, later ones mixed toward an average team),
the expression picks the slot, and the slot is priced like pick_value.

STATUS: parsed; approx (a condition was dropped: "if not already settled", "if either
is 5-30", or a hand-written stand-in for a complex chain); complex (not parsed, no
value). PARSED_N against REALGM_N flags cells where the count doesn't match.

Approximations: slots are drawn independently (two teams can share a slot; it averages
out), each draft is valued on its own (a protected pick that rolls over to the next
year isn't followed), and "Frozen" picks (apron penalty) count as held but can't be traded.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["load_realgm", "parse_cell", "pick_holdings", "team_picks", "held_firsts", "stepien", "value_expr",
           "holdings_for", "held_row", "check_picks",
           "OVERRIDES", "PICKS_PATH"]

PICKS_PATH = Path(__file__).resolve().parents[1] / "data" / "pick_ownership_realgm.json"
CODES = {"BRK": "BKN", "GOS": "GSW", "PHL": "PHI", "SAN": "SAS", "UTH": "UTA"}
NAMES = {
    "Atlanta Hawks": "ATL", "Boston Celtics": "BOS", "Brooklyn Nets": "BKN", "Charlotte Hornets": "CHA",
    "Chicago Bulls": "CHI", "Cleveland Cavaliers": "CLE", "Dallas Mavericks": "DAL", "Denver Nuggets": "DEN",
    "Detroit Pistons": "DET", "Golden State Warriors": "GSW", "Houston Rockets": "HOU", "Indiana Pacers": "IND",
    "Los Angeles Clippers": "LAC", "Los Angeles Lakers": "LAL", "Memphis Grizzlies": "MEM", "Miami Heat": "MIA",
    "Milwaukee Bucks": "MIL", "Minnesota Timberwolves": "MIN", "New Orleans Pelicans": "NOP", "New York Knicks": "NYK",
    "Oklahoma City Thunder": "OKC", "Orlando Magic": "ORL", "Philadelphia Sixers": "PHI", "Phoenix Suns": "PHX",
    "Portland Trail Blazers": "POR", "Sacramento Kings": "SAC", "San Antonio Spurs": "SAS", "Toronto Raptors": "TOR",
    "Utah Jazz": "UTA", "Washington Wizards": "WAS",
}
SIMS = 20_000

_T = lambda c, lo=None, hi=None: ("team", c, lo, hi)
# Chains too tangled to parse, written by hand as the closest simple form. {(owner, year, round): [(terms, expr)]}
OVERRIDES = {
    # CHA holds the least favorable of UTA, CLE and MIN 6-30 and may swap it for its own; PHX gets what's left
    ("PHX", 2029, 1): [("Least favorable of CHA and (least favorable of UTA, CLE, MIN 6-30) [stand-in for the CHA-MIN chain]",
                        ("rank", -1, [_T("CHA"), ("rank", -1, [_T("UTA"), _T("CLE"), _T("MIN", 6, 30)], 0)], 0))],
    ("CHA", 2029, 1): [("More favorable of CHA and (least favorable of UTA, CLE, MIN 6-30) [stand-in for the CHA-MIN chain]",
                        ("rank", 1, [_T("CHA"), ("rank", -1, [_T("UTA"), _T("CLE"), _T("MIN", 6, 30)], 0)], 0))],
    # CHA may swap its own for what MIN ends up with: MIN's own if it's 1st, else the worse of MIN 2-30 and the better of SAS and
    # DAL (SAS takes the best of the three). RealGM has the right in a footnote. Stand-in: the swap covers MIN's own at 1 too.
    ("CHA", 2030, 1): [("More favorable of CHA and (less favorable of MIN and the better of SAS and DAL) [stand-in for the CHA-MIN swap]",
                        ("rank", 1, [_T("CHA"), ("first", [_T("MIN", 1, 1), ("rank", -1, [_T("MIN", 2, 30),
                                                 ("rank", 1, [_T("SAS"), _T("DAL")], 0)], 0)])], 0))],
    ("MIN", 2030, 1): [("Less favorable of CHA and (less favorable of MIN and the better of SAS and DAL) [stand-in for the CHA-MIN swap]",
                        ("rank", -1, [_T("CHA"), ("first", [_T("MIN", 1, 1), ("rank", -1, [_T("MIN", 2, 30),
                                                 ("rank", 1, [_T("SAS"), _T("DAL")], 0)], 0)])], 0))],
    # UTA keeps its own if it's 1-5; otherwise the middle of UTA / CLE / MIN (MEM the best, PHX the worst)
    ("UTA", 2027, 1): [("UTA 1-5, else second most favorable of UTA, CLE and MIN",
                        ("first", [_T("UTA", 1, 5), ("rank", 2, [_T("UTA", 6, 30), _T("CLE"), _T("MIN")], 0)]))],
    # 2028: BKN swaps among BKN / PHI 9-30 / PHX / NYK, WAS swaps for the worst of them, then MIL / POR swap with WAS.
    # Stand-in: BKN the two best of the four, NYK the third, WAS and MIL as RealGM writes them.
    ("BKN", 2028, 1): [(f"{w} of BKN, PHI 9-30, PHX and NYK [stand-in for the 2028 BKN-NYK-PHX-WAS chain]",
                        ("rank", k, [_T("BKN"), _T("PHI", 9, 30), _T("PHX"), _T("NYK")], 0)) for w, k in (("Best", 1), ("2nd best", 2))],
    ("NYK", 2028, 1): [("3rd best of BKN, PHI 9-30, PHX and NYK [stand-in for the 2028 BKN-NYK-PHX-WAS chain]",
                        ("rank", 3, [_T("BKN"), _T("PHI", 9, 30), _T("PHX"), _T("NYK")], 0))],
    ("WAS", 2028, 1): [("More favorable of (i) more favorable of WAS and least of BKN / PHI 9-30 / PHX and (ii) less favorable of MIL and POR",
                        ("rank", 1, [("rank", 1, [_T("WAS"), ("rank", -1, [_T("BKN"), _T("PHI", 9, 30), _T("PHX")], 0)], 0),
                                     ("rank", -1, [_T("MIL"), _T("POR")], 0)], 0))],
    ("MIL", 2028, 1): [("Less favorable of (i) more favorable of WAS and least of BKN / PHI 9-30 / PHX and (ii) less favorable of MIL and POR",
                        ("rank", -1, [("rank", 1, [_T("WAS"), ("rank", -1, [_T("BKN"), _T("PHI", 9, 30), _T("PHX")], 0)], 0),
                                      ("rank", -1, [_T("MIL"), _T("POR")], 0)], 0))],
}

_RANKW = (r"(most and least|most / two most|two most / more|most / more|least / less|two most|two least|"
          r"second most|third most|most|more|least|less)")
_RANKS = {"most": ([1], 0), "more": ([1], 0), "most / more": ([1], 0), "second most": ([2], 0), "third most": ([3], 0),
          "least": ([-1], 0), "less": ([-1], 0), "least / less": ([-1], 0), "two most": ([1, 2], 0),
          "two least": ([-1, -2], 0), "most and least": ([1, -1], 0), "most / two most": ([1, 2], 3),
          "two most / more": ([1, 2], 3)}
_TEAM = r"([A-Z]{3})(?: \(cannot be (\d+)(?:-(\d+))?\))?(?: (\d+)-(\d+))?"


def _code(c):
    return CODES.get(c, c)


# Trades since the RealGM table was saved: (date, team, draft, round, line to take out, line to put in), lines as RealGM writes
# them ("" for none). One dated on or before the table's "fetched" day is skipped, so saving a fresh table retires them.
TRADES_SINCE = [
    # Dec 11, 2026, Nets-Pelicans (Hoops Rumors). If the 2027 NYK 1st doesn't convey, NOP gets two 2nds instead (2029 MEM,
    # 2031 BKN); they're left with the Nets here.
    ("2026-12-11", "BKN", 2027, 1, "NYK", "NYK 1-16"),
    ("2026-12-11", "NOP", 2027, 1, "", "NYK 17-30"),
    ("2026-12-11", "BKN", 2029, 1, "Least favorable of DAL, PHX and HOU", ""),
    ("2026-12-11", "NOP", 2029, 1, "", "Least favorable of DAL, PHX and HOU"),
    ("2026-12-11", "BKN", 2027, 2, "LAL if LAL conveys 1st round pick to UTH in 2027", ""),
    ("2026-12-11", "NOP", 2027, 2, "", "LAL if LAL conveys 1st round pick to UTH in 2027"),
    ("2026-12-11", "BKN", 2028, 2, "Own", ""),
    ("2026-12-11", "NOP", 2028, 2, "", "BRK"),
    # Dec 3, 2026, Suns-Pelicans (Hoops Rumors). Not entered: the swap rights on 2032 2nds that went with it.
    ("2026-12-03", "NOP", 2033, 2, "Own", ""),
    ("2026-12-03", "PHX", 2033, 2, "", "NOP"),
    # Dec 16, 2026, Nuggets-Clippers (Hoops Rumors): the Gordon trade
    ("2026-12-16", "DEN", 2031, 1, "CLE", ""),
    ("2026-12-16", "LAC", 2031, 1, "", "CLE"),
    ("2026-12-16", "DEN", 2032, 2, "SAC", ""),
    ("2026-12-16", "LAC", 2032, 2, "", "SAC"),
    # Dec 29, 2026, Wizards-Warriors (ESPN; reported, not official yet): the Anthony Davis trade
    ("2026-12-29", "GSW", 2032, 1, "Own", ""),
    ("2026-12-29", "WAS", 2032, 1, "", "GSW"),
    # Dec 19, 2026: the league took the Bucks' own 2031 and 2032 1sts (Gary Trent Jr. cap circumvention). They keep MIA 2031.
    ("2026-12-19", "MIL", 2031, 1, "Own", ""),
    ("2026-12-19", "MIL", 2032, 1, "Own", ""),
]


def _trades_since(out, fetched):
    """TRADES_SINCE applied to the table. A line that isn't there any more is an error, not a silent miss."""
    for date, team, year, rnd, take, put in TRADES_SINCE:
        if fetched and date <= fetched:
            continue
        at = out.index[(out["TEAM"] == team) & (out["YEAR"] == year) & (out["ROUND"] == rnd)][0]
        segs = out.at[at, "CELL"].split(" | ")
        lines, n = segs[:-1], sum(int(x) for x in re.findall(r"\d+", segs[-1]))
        if take:
            hit = [i for i, x in enumerate(lines) if _clean(x).rstrip("; ") == take]
            if len(hit) != 1:
                raise ValueError(f"pick trade {date}: {team} {year} round {rnd} has no line '{take}'")
            lines.pop(hit[0])
            n -= 1
        if put:
            lines.append(put)
            n += 1
        out.at[at, "CELL"] = " | ".join([*lines, str(n)])
    return out


def load_realgm(path=PICKS_PATH):
    """The saved RealGM table: TEAM, YEAR, ROUND, CELL (one row per team, draft and round)."""
    d = json.load(open(path))
    rows = []
    for name, year, first, second in d["rows"]:
        for rnd, cell in ((1, first), (2, second)):
            rows.append({"TEAM": NAMES[name], "YEAR": int(year), "ROUND": rnd, "CELL": cell.replace("\xa0", " ")})
    out = pd.DataFrame(rows)
    out = _trades_since(out, d.get("fetched"))
    out.attrs["fetched"] = d.get("fetched")
    return out


def _clean(s):
    s = re.sub(r"\s*\(via [^)]*\)", "", s)
    s = re.sub(r"\s*\[[^\]]*\]", "", s)
    s = s.replace("*", "")
    s = re.sub(r"favorable (?=[A-Z]{3}\b)", "favorable of ", s)
    return re.sub(r"\s+", " ", s).strip().rstrip(";").strip()


def _team(m, lo_idx=1):
    """A TEAMSPEC match -> ("team", code, lo, hi). 'UTH (cannot be 1-5)' -> 6 and up; 'MIN 6-30' -> 6-30."""
    c, cb_lo, cb_hi, lo, hi = m.group(lo_idx), m.group(lo_idx + 1), m.group(lo_idx + 2), m.group(lo_idx + 3), m.group(lo_idx + 4)
    if cb_lo:
        return _T(_code(c), int(cb_hi or cb_lo) + 1, None)
    return _T(_code(c), int(lo) if lo else None, int(hi) if hi else None)


def _members(text):
    """'A, B and C' or '(i) X and (ii) Y' -> expressions."""
    if "(a)" in text:
        raise ValueError("nested (a)/(b)")
    if "(i)" in text:
        parts = [p.strip().rstrip(",").strip() for p in re.split(r"\s*\((?:i|ii|iii|iv)\)\s*", text) if p.strip()]
        parts = [re.sub(r"\s+and$", "", p).strip() for p in parts]
        out = []
        for p in parts:
            m = re.fullmatch(_TEAM, p)
            if m:
                out.append(_team(m))
                continue
            m = re.fullmatch(_RANKW + r" favorable of (.+)", p, flags=re.I)
            if not m:
                raise ValueError(f"can't read {p!r}")
            ranks, min_n = _RANKS[m.group(1).lower()]
            if len(ranks) > 1:
                raise ValueError("several ranks inside a nested clause")
            out.append(("rank", ranks[0], _members(m.group(2)), min_n))
        return out
    items = [x.strip() for x in re.split(r",\s*|\s+and\s+", text) if x.strip()]
    out = []
    for it in items:
        m = re.fullmatch(_TEAM, it)
        if not m:
            raise ValueError(f"can't read team {it!r}")
        out.append(_team(m))
    return out


def _rank_clause(s, owner):
    """'Least favorable of A, B and C', with who gets what. -> [expr, ...] that `owner` holds."""
    m = re.match(_RANKW + r" favorable of (.+)$", s, flags=re.I)
    word, body = m.group(1).lower(), m.group(2)
    cut = re.search(r" then |; ", body)
    head, rest = (body[:cut.start()], body[cut.start():]) if cut else (body, "")
    dest = re.search(r" to ([A-Z]{3})$", head)
    if dest:
        head = head[:dest.start()]
    members = _members(head)
    ranks, min_n = _RANKS[word]
    if dest and _code(dest.group(1)) != owner:
        # who else gets a share: '...; second most favorable to UTH', '... then other to BRK'
        ranks = []
        for w, to in re.findall(_RANKW + r" favorable(?: of all)? to ([A-Z]{3})", rest, flags=re.I):
            if _code(to) == owner:
                ranks += _RANKS[w.lower()][0]
        for to in re.findall(r"others? to ([A-Z]{3})", rest):
            if _code(to) == owner:
                taken = {r if r > 0 else len(members) + 1 + r for r in _RANKS[word][0]}
                ranks += [p - len(members) - 1 for p in range(1, len(members) + 1) if p not in taken]
        if not ranks:
            return []
        if re.search(r"of all to", rest):
            raise ValueError("'of all' share")
    elif not dest and re.search(r"others? to [A-Z]{3}", rest):
        pass        # 'Two most favorable of HOU, DAL and PHX then other to BRK': the head is ours
    out = [("rank", r, members, min_n if r == 2 else 0) for r in ranks]
    mine = [m for m in members if m[0] == "team" and m[1] == owner and (m[2] or m[3])]
    return [("gate", mine[0], e) for e in out] if mine else out


def _clause(seg, owner):
    """One line of a cell -> ([expr, ...], status, frozen)."""
    raw = seg.strip()
    s = _clean(raw)
    if not s or s.startswith(("or ", "---")) or raw.startswith("*") or s.startswith("("):
        return [], None, False
    if s.startswith(("To ", "Forfeited")) or re.match(r"^\d+(?:-\d+)? to ", s):
        return [], None, False
    if s.startswith("Frozen"):
        return [_T(owner)], "parsed", True
    status = "parsed"
    if not s.lower().startswith("if ") and " if " in s and "; or " not in s:
        s, cond = s.split(" if ", 1)
        status = "approx"
    # who the clause hands the pick to: the first ' to XXX' before ' then ' / '; '. Another team's, and we're never named: not ours
    head = re.split(r" then |; ", s)[0]
    dest = re.search(r" to ([A-Z]{3})\b", head)
    named = {_code(t) for t in re.findall(r"\bto ([A-Z]{3})\b", s)}
    if (dest and _code(dest.group(1)) != owner and owner not in named) or (s.lower().startswith("if ") and owner not in named):
        return [], None, False
    if s.lower().startswith("if ") or "; or " in s:
        return [None], "complex", False
    m = re.fullmatch(r"(?:(\d+)(?:-(\d+))? )?Own(?: \(cannot be \d+\))?", s)
    if m:
        lo = int(m.group(1)) if m.group(1) else None
        return [_T(owner, lo, int(m.group(2) or m.group(1)) if lo else None)], status, False
    m = re.fullmatch(r"(?:(\d+)-(\d+) )?Own or swap for " + _TEAM, s)
    if m:
        me = _T(owner, *(int(x) for x in m.group(1, 2))) if m.group(1) else _T(owner)
        e = ("rank", 1, [me, _team(m, 3)], 0)
        return [("gate", me, e) if m.group(1) else e], status, False
    m = re.fullmatch(r"(?:(\d+)-(\d+) )?Own or " + _TEAM, s)
    if m:
        me = _T(owner, *(int(x) for x in m.group(1, 2))) if m.group(1) else _T(owner)
        e = ("rank", -1, [me, _team(m, 3)], 0)
        return [("gate", me, e) if m.group(1) else e], status, False
    m = re.fullmatch(_TEAM, s)
    if m:
        return [_team(m)], status, False
    if re.match(_RANKW + r" favorable of", s, flags=re.I):
        try:
            return _rank_clause(s, owner), status, False
        except ValueError:
            return [None], "complex", False
    return [None], "complex", False


def parse_cell(cell, owner, year=None, rnd=None):
    """A RealGM cell -> (holdings [(terms, expr, status, frozen)], RealGM's count)."""
    segs = [x for x in cell.split(" | ")]
    count = sum(int(x) for x in re.findall(r"\d+", segs[-1])) if re.fullmatch(r"[\d +]+", segs[-1].strip()) else None
    if (owner, year, rnd) in OVERRIDES:
        return [(t, e, "approx", False) for t, e in OVERRIDES[(owner, year, rnd)]], count
    return _parse_segs(segs[:-1], owner), count


def _own_ranged(e, owner):
    return e is not None and ((e[0] == "team" and e[1] == owner and (e[2] or e[3])) or (e[0] == "gate" and _own_ranged(e[1], owner)))


def _parse_segs(segs, owner):
    out = []
    for seg in segs:
        exprs, status, frozen = _clause(seg, owner)
        for e in exprs:
            out.append((_clean(seg), e, status, frozen))
    split = [h for h in out if _own_ranged(h[1], owner)]
    if len(split) > 1:              # '1-3 Own' + '4-30 Own or PHL': one pick, whichever line applies
        merged = ("; ".join(h[0] for h in split), ("first", [h[1] for h in split]),
                  "approx" if any(h[2] == "approx" for h in split) else "parsed", any(h[3] for h in split))
        out = [merged] + [h for h in out if not _own_ranged(h[1], owner)]
    return out


def _draws(teams, year, rnd, odds, carry, rng, n):
    from draft_picks import _slot_probs
    base = 30 if rnd == 2 else 0
    out = {}
    for t in teams:
        p = _slot_probs(t, year, rnd, odds, carry)
        c = np.cumsum(p / p.sum())
        out[t] = base + 1 + np.searchsorted(c, rng.random(n), side="right").clip(0, 29)
    return out


def _eval(e, S):
    kind = e[0]
    if kind == "team":
        _, c, lo, hi = e
        s = S[c].astype(float)
        if lo is not None:
            s = np.where(s >= lo, s, np.nan)
        if hi is not None:
            s = np.where(s <= hi, s, np.nan)
        return s
    if kind == "gate":
        first = _eval(e[1], S)
        return np.where(np.isnan(first), np.nan, _eval(e[2], S))
    if kind == "first":
        out = np.full(len(next(iter(S.values()))), np.nan)
        for sub in e[1]:
            v = _eval(sub, S)
            out = np.where(np.isnan(out), v, out)
        return out
    if kind == "protect":
        s = _eval(e[1], S)
        return np.where(s > e[2], s, np.nan)
    _, k, members, min_n = e
    M = np.sort(np.vstack([_eval(m, S) for m in members]), axis=0)        # nan sorts last
    n = (~np.isnan(M)).sum(axis=0)
    cols = np.arange(M.shape[1])
    if k > 0:
        idx = np.clip(k - 1, 0, M.shape[0] - 1)
        ok = n >= max(k, min_n)
    else:
        idx = np.clip(n + k, 0, M.shape[0] - 1)
        ok = n >= -k
    return np.where(ok, M[idx, cols], np.nan)


def _teams_in(e):
    if e[0] == "team":
        return {e[1]}
    if e[0] == "first":
        return set().union(*(_teams_in(m) for m in e[1]))
    if e[0] in ("gate", "protect"):
        return _teams_in(e[1]) | (_teams_in(e[2]) if e[0] == "gate" else set())
    return set().union(*(_teams_in(m) for m in e[2]))


def _dollars(curve, year):
    from draft_picks import SALARY_CAP, CURRENT, CAP_GROWTH, DRAFT_NOW
    ahead = year - DRAFT_NOW + 1
    v = curve.loc[np.arange(1, 61), "VALUE"].to_numpy() * SALARY_CAP[CURRENT] * (1 + CAP_GROWTH) ** -ahead / 1e6
    return np.r_[0.0, v]                                                   # index by pick number


def value_expr(e, year, rnd, curve, odds, proj=None, carry=None, protect=None, sims=SIMS, seed=7):
    """One expression's value: {VALUE_M, CONVEYS, EXPECTED_SLOT}. protect=N: only slots after N convey."""
    from draft_picks import carry_over
    carry = carry_over(proj) if carry is None and proj is not None else (0.6 if carry is None else carry)
    if protect:
        e = ("protect", e, protect)
    rng = np.random.default_rng(seed + year * 10 + rnd)
    S = _draws(sorted(_teams_in(e)), year, rnd, odds, carry, rng, sims)
    s = _eval(e, S)
    conv = ~np.isnan(s)
    d = _dollars(curve, year)
    val = np.where(conv, d[np.nan_to_num(s, nan=0).astype(int)], 0.0)
    return {"VALUE_M": float(val.mean()), "CONVEYS": float(conv.mean()),
            "EXPECTED_SLOT": float(np.nanmean(s)) if conv.any() else np.nan}


def _describe(e):
    if e is None:
        return ""
    if e[0] == "team":
        _, c, lo, hi = e
        return c + (f" {lo or 1}-{hi or (60 if (lo or 0) > 30 else 30)}" if lo or hi else "")
    if e[0] == "gate":
        return f"{_describe(e[2])} if {_describe(e[1])}"
    if e[0] == "first":
        return " / else ".join(_describe(m) for m in e[1])
    if e[0] == "protect":
        return f"{_describe(e[1])}, top-{e[2]} protected"
    k = e[1]
    word = {1: "best", 2: "2nd best", 3: "3rd best", -1: "worst", -2: "2nd worst"}.get(k, f"rank {k}")
    return f"{word} of ({', '.join(_describe(m) for m in e[2])})"


def pick_holdings(curve, odds, proj=None, carry=None, path=PICKS_PATH, rounds=(1, 2), sims=SIMS):
    """Every pick each team holds, one row each, valued. Rows with PARSED_N != REALGM_N need a look."""
    raw = load_realgm(path)
    rows = []
    for r in raw[raw["ROUND"].isin(rounds)].itertuples():
        held, count = parse_cell(r.CELL, r.TEAM, r.YEAR, r.ROUND)
        for i, (terms, e, status, frozen) in enumerate(held):
            v = value_expr(e, r.YEAR, r.ROUND, curve, odds, proj, carry, sims=sims) if e is not None else \
                {"VALUE_M": np.nan, "CONVEYS": np.nan, "EXPECTED_SLOT": np.nan}
            rows.append({"OWNER": r.TEAM, "YEAR": r.YEAR, "ROUND": r.ROUND, "WHICH": i, "TERMS": terms,
                         "READ_AS": _describe(e), "STATUS": status, "FROZEN": frozen, **v,
                         "PARSED_N": len(held), "REALGM_N": count, "EXPR": e})
        if not held:
            rows.append({"OWNER": r.TEAM, "YEAR": r.YEAR, "ROUND": r.ROUND, "WHICH": -1, "TERMS": "", "READ_AS": "",
                         "STATUS": "none", "FROZEN": False, "VALUE_M": 0.0, "CONVEYS": 0.0, "EXPECTED_SLOT": np.nan,
                         "PARSED_N": 0, "REALGM_N": count, "EXPR": None})
    out = pd.DataFrame(rows)
    out["COUNT_OK"] = out["PARSED_N"] == out["REALGM_N"]
    for c in ("VALUE_M", "CONVEYS", "EXPECTED_SLOT"):
        out[c] = out[c].round(2 if c == "CONVEYS" else 1)
    out.attrs["fetched"] = raw.attrs.get("fetched")
    return out


def team_picks(team, holdings, rounds=(1, 2)):
    """What `team` holds, by draft. WHICH numbers a team's picks within one draft and round (held_pick uses it)."""
    h = holdings[(holdings["OWNER"] == team) & (holdings["ROUND"].isin(rounds)) & (holdings["WHICH"] >= 0)]
    return h.drop(columns=["EXPR", "OWNER"]).reset_index(drop=True)


def held_firsts(team, holdings, sent=(), received=()):
    """{year: number of 1sts held} after sending / receiving [(year, ...)] picks."""
    from draft_picks import DRAFT_NOW
    h = holdings[(holdings["OWNER"] == team) & (holdings["ROUND"] == 1) & (holdings["WHICH"] >= 0)]
    n = {y: int((h["YEAR"] == y).sum()) for y in range(DRAFT_NOW, DRAFT_NOW + 7)}
    for y in sent:
        n[y] = n.get(y, 0) - 1
    for y in received:
        n[y] = n.get(y, 0) + 1
    return n


def stepien(team, holdings, sent=(), received=()):
    """The Stepien rule: no two drafts in a row without a 1st, over the next seven. '' = fine, else which drafts.

    Counts any 1st held, protected ones included (the league is stricter about protections) and frozen ones.
    """
    n = held_firsts(team, holdings, sent, received)
    years = sorted(n)
    bad = [f"{a} and {b}" for a, b in zip(years, years[1:]) if n[a] <= 0 and n[b] <= 0]
    return ("no 1st in " + "; ".join(bad)) if bad else ""


_CACHE = {}


def holdings_for(curve, odds, proj=None, carry=None):
    """pick_holdings, built once per (curve, odds) and reused."""
    key = (id(curve), id(odds), carry)
    if key not in _CACHE:
        _CACHE[key] = pick_holdings(curve, odds, proj, carry)
    return _CACHE[key]


def held_row(holdings, owner, year, rnd=1, which=0):
    h = holdings[(holdings["OWNER"] == owner) & (holdings["YEAR"] == year) & (holdings["ROUND"] == rnd)
                 & (holdings["WHICH"] == which)]
    if h.empty:
        have = team_picks(owner, holdings, rounds=(rnd,))
        have = have[have["YEAR"] == year]
        raise ValueError(f"{owner} holds no pick #{which} in the {year} round {rnd}; it holds: "
                         + ("; ".join(f"#{r.WHICH} {r.READ_AS}" for r in have.itertuples()) or "nothing"))
    return h.iloc[0]


def check_picks(picks, holdings):
    """picks: [(from, to, pick_team, year, round, which)] -> warnings: picks the sender doesn't hold, frozen picks, Stepien."""
    warn, sent, got = [], {}, {}
    for frm, to, team, year, rnd, which in picks:
        h = holdings[(holdings["OWNER"] == frm) & (holdings["YEAR"] == year) & (holdings["ROUND"] == rnd) & (holdings["WHICH"] >= 0)]
        if which is None:
            h = h[h["EXPR"].map(lambda e: e is not None and e[0] == "team" and e[1] == team)]
            if h.empty:
                have = holdings[(holdings["OWNER"] == frm) & (holdings["YEAR"] == year) & (holdings["ROUND"] == rnd) & (holdings["WHICH"] >= 0)]
                warn.append(f"{frm} doesn't hold {team}'s {year} {'1st' if rnd == 1 else '2nd'}"
                            + (f"; it holds {', '.join(f'#{r.WHICH} {r.READ_AS}' for r in have.itertuples())}"
                               f" (pass Pick({frm!r}, {year}, {rnd}, which=N))" if len(have) else "; it holds none that year"))
        else:
            h = h[h["WHICH"] == which]
        if len(h) and h["FROZEN"].any():
            warn.append(f"{frm}'s {year} 1st is frozen (apron penalty) and can't be traded")
        if rnd == 1:
            sent.setdefault(frm, []).append(year)
            got.setdefault(to, []).append(year)
    for t in sorted(set(sent) | set(got)):
        s = stepien(t, holdings, sent.get(t, ()), got.get(t, ()))
        if s:
            warn.append(f"{t} breaks the Stepien rule after the trade: {s}")
    return warn
