"""All-time leaders (regular season, NBA only) from Basketball-Reference, for Ask's career answers: data/alltime_leaders.parquet.

    python3 pipeline/alltime_bbref.py      # 23 pages, 4 s apart (~2 min): career totals and per game, top 250 each

The backup to pipeline/alltime.py (NBA.com's AllTimeLeadersGrids, which timed out Dec 31). Same file, same columns, plus
SOURCE, so Ask's footnote names where the list came from. Uses the NBA-only table on each page ("nba"; the default "tot"
mixes in the ABA, which NBA.com's list doesn't). Bold names are active players. Names are matched to NBA.com player ids
(cache/common_all_players.parquet) so Ask can bring current players' totals up to date; a player NBA.com's list doesn't
know gets a unique negative id. One try per page, no retries (bbref_stats._get pauses 4 s after every request).
"""
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "alltime_leaders.parquet"
BASE = "https://www.basketball-reference.com/leaders/"
# our stat name: Basketball-Reference's page slug
SLUGS = {"PTS": "pts", "REB": "trb", "AST": "ast", "STL": "stl", "BLK": "blk", "FG3M": "fg3", "FGM": "fg", "FTM": "ft",
         "GP": "g", "TOV": "tov", "OREB": "orb", "DREB": "drb"}
_ROW = re.compile(r"<tr>(.*?)</tr>", re.S)
_TD = re.compile(r"<td[^>]*>(.*?)</td>", re.S)
_TAG = re.compile(r"<[^>]+>")


def parse(html):
    """[(name, value, active)] from the page's NBA-only table."""
    start = html.find('id="nba"')
    if start < 0:
        raise ValueError("NBA-only table not found")
    end = html.find("</table>", start)
    out = []
    for row in _ROW.findall(html[start:end]):
        cells = _TD.findall(row)
        if len(cells) < 3:
            continue
        name = _TAG.sub("", cells[1]).replace("*", "").replace("&nbsp;", " ").strip()
        val = _TAG.sub("", cells[2]).strip()
        try:
            v = float(val)
        except ValueError:
            continue
        out.append((name, v, "<strong>" in cells[1]))
    return out


def ids():
    """{folded name: [NBA.com player ids], most recent last}. Two players can share a name: see match()."""
    import bbref_stats as b
    cap = pd.read_parquet(ROOT / "cache" / "common_all_players.parquet")
    cap = cap.assign(TO=pd.to_numeric(cap["TO_YEAR"], errors="coerce").fillna(0)).sort_values("TO")
    out = {}
    for n, i in zip(cap["DISPLAY_FIRST_LAST"], cap["PERSON_ID"]):
        out.setdefault(b.name_key(n), []).append(int(i))
    return out


def match(found, active):
    """One NBA.com id, or None. A shared name only matches an active player (the most recent of them), so a retired
    leader is never given a current namesake's id (Ask would swap in the namesake's career)."""
    if not found:
        return None
    if len(found) == 1 or active:
        return found[-1]
    return None


def fetch():
    import bbref_stats as b
    pid, fake, rows = ids(), {}, []
    for stat, slug in SLUGS.items():
        for mode, page in (("Totals", f"{slug}_career.html"), ("PerGame", f"{slug}_per_g_career.html")):
            if mode == "PerGame" and stat == "GP":
                continue
            try:
                got = parse(b._get(BASE + page))
            except Exception as ex:                     # one page down doesn't cost the rest; no retry
                print(f"⚠️ {page}: {type(ex).__name__}: {ex}")
                continue
            for rank, (name, v, active) in enumerate(got, 1):
                k = b.name_key(name)
                i = match(pid.get(k), active) or fake.setdefault(k, -(len(fake) + 1))
                rows.append(dict(MODE=mode, STAT=stat, PLAYER_ID=i, PLAYER_NAME=name, VALUE=v, ACTIVE=active, RANK=rank))
            print(f"{mode:8} {stat:5} {len(got)} players")
    out = pd.DataFrame(rows).assign(FETCHED=pd.Timestamp.today().normalize(), SOURCE="Basketball-Reference")
    if not ((out["MODE"] == "Totals") & (out["STAT"] == "PTS")).any():
        raise SystemExit("career points page missing: not saved")
    out.to_parquet(OUT, index=False)
    return out, len(fake)


if __name__ == "__main__":
    sys.path[:0] = [str(ROOT / "pipeline")]
    x, n_fake = fetch()
    print(f"saved {OUT.name}: {len(x):,} rows, {x['STAT'].nunique()} stats, {x['MODE'].nunique()} modes; "
          f"{n_fake} players not in NBA.com's list (negative ids)")
