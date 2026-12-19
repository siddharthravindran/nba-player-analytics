"""Terms of traded first-round picks (protections, swaps, "more favorable of"), from Wikipedia's season transaction pages.

    from pick_terms_wiki import *
    wiki = load_wiki_picks()              # one row per pick line on the pages: DATE, TO, YEAR, ROUND, PICK_TEAM, TERMS, ...
    tr = add_wiki_terms(load_trades())    # Basketball-Reference's trade rows, first-round picks given Wikipedia's terms

Source: "List of 20XX–YY NBA season transactions" on English Wikipedia (CC BY-SA 4.0: credit Wikipedia when shown),
read through the MediaWiki API and cached in data/wiki_transactions/. Basketball-Reference records terms for few traded
firsts; Wikipedia footnotes them on most. A pick listed with no footnote and no "protected" is read as unprotected.

Each pick gets CONVEY_LO / CONVEY_HI: the draft slots at which it changes hands (1-30 = unprotected; top-10 protected
= 11-30). KIND says what it is: "pick", "swap" (a right to swap picks), "favorable" (the more or less favorable of
two or more), "returned" (a pick given back), or "unknown" (marked protected but the terms didn't parse). Only the
first year's protection is read: what happens if it doesn't convey (rolls over, turns into seconds) isn't followed.
"""
import html as _html
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

__all__ = ["load_wiki_picks", "add_wiki_terms", "parse_terms", "SEASONS_START"]

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "wiki_transactions"
SEASONS_START = range(2020, 2026)          # pages 2020–21 to 2025–26 (match trade_history.SEASONS_END 2021-2026)
UA = "Mozilla/5.0 (compatible; nba-research-script)"

TEAMS = {"Atlanta Hawks": "ATL", "Boston Celtics": "BOS", "Brooklyn Nets": "BRK", "Charlotte Hornets": "CHO",
         "Chicago Bulls": "CHI", "Cleveland Cavaliers": "CLE", "Dallas Mavericks": "DAL", "Denver Nuggets": "DEN",
         "Detroit Pistons": "DET", "Golden State Warriors": "GSW", "Houston Rockets": "HOU", "Indiana Pacers": "IND",
         "Los Angeles Clippers": "LAC", "Los Angeles Lakers": "LAL", "Memphis Grizzlies": "MEM", "Miami Heat": "MIA",
         "Milwaukee Bucks": "MIL", "Minnesota Timberwolves": "MIN", "New Orleans Pelicans": "NOP", "New York Knicks": "NYK",
         "Oklahoma City Thunder": "OKC", "Orlando Magic": "ORL", "Philadelphia 76ers": "PHI", "Phoenix Suns": "PHO",
         "Portland Trail Blazers": "POR", "Sacramento Kings": "SAC", "San Antonio Spurs": "SAS", "Toronto Raptors": "TOR",
         "Utah Jazz": "UTA", "Washington Wizards": "WAS"}
ABBR = {"PHX": "PHO", "BKN": "BRK", "CHA": "CHO", "NO": "NOP", "NOR": "NOP", "SA": "SAS", "GS": "GSW", "NY": "NYK",
        "UTAH": "UTA", "WSH": "WAS"}
MONTHS = {m: i for i, m in enumerate(["January", "February", "March", "April", "May", "June", "July", "August",
                                      "September", "October", "November", "December"], 1)}


def _fetch(start):
    """One season page's wikitext, cached for good once the season is over (the current one refetched daily)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{start}.txt"
    current = start >= max(SEASONS_START)
    if path.exists() and (not current or time.time() - path.stat().st_mtime < 86400):
        return path.read_text()
    title = f"List of {start}–{str(start + 1)[2:]} NBA season transactions"
    url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(
        dict(action="parse", page=title, prop="wikitext", format="json", formatversion=2))
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=30) as r:
        text = json.load(r)["parse"]["wikitext"]
    path.write_text(text)
    time.sleep(1)
    return text


def _plain(s):
    """Wiki markup to text: links, templates like {{cn}}, tags."""
    s = re.sub(r"\{\{(?:cn|citation needed|clarify|when)[^{}]*\}\}", "", s, flags=re.I)
    s = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", s)
    s = re.sub(r"<[^>]+>", "", s)
    return _html.unescape(s).replace("\xa0", " ").strip()


def _footnotes(text):
    """Named footnote definitions on the page, so a later <ref name=x/> can be read."""
    named = {}
    for m in re.finditer(r'<ref\s+group\s*=\s*"?lower-alpha"?\s+name\s*=\s*"?([^">/]+?)"?\s*>(.*?)</ref>', text, re.S):
        named[m.group(1).strip()] = _plain(m.group(2))
    for m in re.finditer(r'<ref\s+name\s*=\s*"?([^">/]+?)"?\s+group\s*=\s*"?lower-alpha"?\s*>(.*?)</ref>', text, re.S):
        named[m.group(1).strip()] = _plain(m.group(2))
    return named


def _line_notes(line, named):
    """The footnote text attached to one asset line."""
    notes = [_plain(m) for m in re.findall(r"<ref[^>/]*lower-alpha[^>/]*>(.*?)</ref>", line, re.S)]
    notes += [named.get(m.strip(), "") for m in re.findall(r'<ref[^>]*name\s*=\s*"?([^">/]+?)"?\s*/>', line)]
    for m in re.finditer(r"\{\{(?:refn|efn)\s*\|", line):           # {{refn|group=lower-alpha|text {{cn}} }}: balance braces
        i, depth = m.end(), 2
        while i < len(line) and depth:
            depth += {"{": 1, "}": -1}.get(line[i], 0)
            i += 1
        body = re.sub(r"^\s*group\s*=\s*[^|]*\|", "", line[m.end():i - 2])
        body = re.sub(r"^\s*name\s*=\s*[^|]*\|", "", body)
        notes.append(_plain(body))
    return " ".join(n for n in notes if n)


def parse_terms(line_text, note):
    """(KIND, CONVEY_LO, CONVEY_HI) from a pick line and its footnote."""
    t = f"{line_text} {note}"
    low = t.lower()
    if re.search(r"\breturned\b|\brelinquished\b", low):
        return "returned", 1, 30
    if "swap" in low:
        return "swap", 1, 30
    if re.search(r"more favorable|less favorable|most favorable|least favorable", low):
        return "favorable", 1, 30
    m = re.search(r"top[- ](\d+)[- ]protected", low)
    if m:
        return "pick", int(m.group(1)) + 1, 30
    m = re.search(r"\(if no\.\s*(\d+)\s*[–-]\s*30\)", low)                                     # "conveys in 2027 (if No. 6–30)"
    if m:
        return "pick", int(m.group(1)), 30
    m = re.search(r"if [^.]*?\bno\.\s*1\s*[–-]\s*(\d+)\b[^.]*?\binstead\b", low)                 # "If it's No. 1–14, X will instead receive"
    if m:
        return "pick", int(m.group(1)) + 1, 30
    if re.search(r"lottery[- ]protected", low):
        return "pick", 15, 30
    m = re.search(r"(?:receive|get|convey)[^.]*?\bno\.\s*(\d+)\s*[–-]\s*(\d+)", low)       # "X will receive the pick if it's No. 5–30"
    if m:
        return "pick", int(m.group(1)), int(m.group(2))
    m = re.search(r"(?:retain|keep)[^.]*?\bno\.\s*(\d+)\s*[–-]\s*(\d+)", low)              # "Y will retain the pick if it's No. 1–10"
    if m and int(m.group(1)) == 1:
        return "pick", int(m.group(2)) + 1, 30
    m = re.search(r"(?:retain|keep)[^.]*?\bno\.\s*1\b", low)                               # "will retain the pick if it's No. 1"
    if m:
        return "pick", 2, 30
    m = re.search(r"\bprotected\s+(\d+)\s*[–-]\s*(\d+)", low)                               # "protected 1–14"
    if m and int(m.group(1)) == 1:
        return "pick", int(m.group(2)) + 1, 30
    if "protected" in low and "unprotected" not in low:
        return "unknown", 1, 30
    return "pick", 1, 30


def _parse_page(text, start):
    named = _footnotes(text)
    m = re.search(r"^===\s*Trades\s*===", text, re.M)
    if not m:
        return []
    body = text[m.end():text.find("\n==", m.end())]
    rows, date = [], None
    for row in re.split(r"\n\|-", body):
        m = re.search(r"^\|\s*(?:rowspan\s*=\s*\"?\d+\"?\s*\|)?\s*(?:\{\{dts\|)?([A-Z][a-z]+)\s+(\d{1,2})\b", row.strip("\n"), re.M)
        if m and m.group(1) in MONTHS:
            mo = MONTHS[m.group(1)]
            date = pd.Timestamp(start + (mo < 6), mo, int(m.group(2)))      # June on is the start year (the draft)
        if date is None:
            continue
        for cell in re.finditer(r"To \[\[([^\]|]+)(?:\|[^\]]*)?\]\][^\n]*\n((?:\*.*\n?)+)", row):
            team = TEAMS.get(cell.group(1).strip())
            if team is None:
                continue
            for line in cell.group(2).splitlines():
                p = re.match(r"\*\s*(\d{4})\s+(?:([A-Z]{2,4})\s+)?(.*?)(first|second)-round pick(.*)$", line)
                if not p:
                    continue
                note = _line_notes(line, named)
                head = _plain(re.sub(r"<ref.*?(</ref>|/>)|\{\{(?:refn|efn).*$", "", line, flags=re.S))
                kind, lo, hi = parse_terms(head, note)
                code = p.group(2)
                rows.append({"DATE": date, "TO": team, "YEAR": int(p.group(1)), "ROUND": 1 if p.group(4) == "first" else 2,
                             "PICK_TEAM": ABBR.get(code, code) if code else None, "LINE": head, "NOTE": note,
                             "KIND": kind, "CONVEY_LO": lo, "CONVEY_HI": hi,
                             "CITATION_NEEDED": bool(re.search(r"\{\{(cn|citation needed)", line, re.I)), "PAGE": start})
    return rows


def load_wiki_picks():
    return pd.DataFrame([r for s in SEASONS_START for r in _parse_page(_fetch(s), s)])


def add_wiki_terms(trades, wiki=None, days=4):
    """Basketball-Reference trade rows with Wikipedia's terms on first-round picks: WIKI_KIND, CONVEY_LO, CONVEY_HI,
    WIKI_NOTE. Matched on receiving team, draft year and date (within `days`); where Wikipedia names whose pick it is,
    that must agree too. Unmatched picks keep WIKI_KIND None (treated as unprotected, as before)."""
    wiki = load_wiki_picks() if wiki is None else wiki
    w1 = wiki[wiki["ROUND"] == 1]
    out = trades.copy()
    for c in ("WIKI_KIND", "WIKI_NOTE", "WIKI_LINE"):
        out[c] = None
    out["CONVEY_LO"], out["CONVEY_HI"] = 1, 30
    used = set()
    for i, a in out[(out["KIND"] == "pick") & (out["ROUND"].astype(str).str.startswith("1"))].iterrows():
        c = w1[(w1["TO"] == a["TO"]) & (w1["YEAR"] == int(a["PICK_YEAR"])) & ((w1["DATE"] - a["DATE"]).abs().dt.days <= days)]
        c = c[~c.index.isin(used)]
        named = c[c["PICK_TEAM"].notna()]
        exact = named[named["PICK_TEAM"] == a["PICK_TEAM"]]
        pick = exact if len(exact) else c[c["PICK_TEAM"].isna()] if len(c[c["PICK_TEAM"].isna()]) else c if len(c) == 1 else c.iloc[0:0]
        if not len(pick):
            continue
        r = pick.iloc[0]
        used.add(pick.index[0])
        out.loc[i, ["WIKI_KIND", "WIKI_NOTE", "WIKI_LINE", "CONVEY_LO", "CONVEY_HI"]] = [r["KIND"], r["NOTE"], r["LINE"], r["CONVEY_LO"], r["CONVEY_HI"]]
    return out
