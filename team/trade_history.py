"""Every completed NBA trade, from Basketball-Reference's transaction pages, as who sent what to whom.

    from trade_history import *
    tr = load_trades()                     # one row per asset moved: TRADE_ID, DATE, FROM, TO, KIND, ...
    tr = load_trades(refresh=True)         # re-download the pages (one per season, about 3 seconds apart)

KIND is "player" (NAME, BBREF_ID), "pick" (PICK_YEAR, ROUND, PICK_TEAM: whose pick it is, when the page says;
else the sender's own, which is wrong for picks a team was holding from someone else), "cash", "rights" (draft
rights to an unsigned player), or "exception". SEASON_END is the season the page covers (July 1 to June 30;
draft-night trades of the June before are listed there too).

Read with care
  - Pick terms (protections, swaps, "least favorable of") are kept as text in NOTE when the page gives them, not
    parsed: a protected pick is treated like an unprotected one by anything that values these rows.
  - Multi-team trades are split into their legs; TRADE_ID ties the legs together.
"""
import html as _html
import re

import pandas as pd

from bbref_stats import DATA_DIR, _get
from nba_viz_utils import norm_name

__all__ = ["load_trades", "parse_page", "SEASONS_END"]

SEASONS_END = range(2021, 2027)          # pages NBA_2021 (July 2020 on) to NBA_2026 (through June 2026)
PATH = DATA_DIR / "trades_bbref.parquet"

_TEAM_FROM = r'<a data-attr-from="([A-Z]{3})"[^>]*>[^<]*</a>'
_TEAM_TO = r'<a data-attr-to="([A-Z]{3})"[^>]*>[^<]*</a>'
_PLAYER = re.compile(r'<a href="/players/\w/(\w+)\.html">([^<]+)</a>')
_PICK = re.compile(r"(\d{4}) (1st|2nd) round draft pick")
_NOTE_OWN = re.compile(r"(\d{4}) (1st|2nd)-rd pick is ([A-Z]{3}) own")


def _text(s):
    return _html.unescape(re.sub(r"<[^>]+>", "", s)).replace("\xa0", " ")


def _assets(chunk):
    """The assets named in one side of a trade (HTML), as dicts. Pick detail in parentheses is dropped."""
    out = [{"KIND": "player", "BBREF_ID": pid, "NAME": _html.unescape(name)} for pid, name in _PLAYER.findall(
        re.sub(r"\([^)]*\)", "", chunk))]                     # "(X was later selected)" names a player who didn't move
    plain = _text(chunk)
    for year, rnd in _PICK.findall(plain):
        out.append({"KIND": "pick", "PICK_YEAR": int(year), "ROUND": 1 if rnd == "1st" else 2})
    if re.search(r"\bcash\b", plain):
        out.append({"KIND": "cash"})
    if re.search(r"draft rights|the rights to", plain) and not out:
        out.append({"KIND": "rights"})
    if "trade exception" in plain and not out:
        out.append({"KIND": "exception"})
    return out


def _legs(p):
    """One paragraph -> [(from, to, assets_html)], or [] if it isn't a trade."""
    body = p
    legs = []
    two = re.match(r"\s*The " + _TEAM_FROM + r" traded (.*?) to the " + _TEAM_TO + r" for (.*?)\.(?:\s|$)", body, re.S)
    if two and "team trade" not in body:
        a, sent, b, got = two.groups()
        return [(a, b, sent), (b, a, got)]
    for frm, sent, to in re.findall(r"[Tt]he " + _TEAM_FROM + r" traded (.*?) to the " + _TEAM_TO, body, re.S):
        legs.append((frm, to, sent))                # multi-team legs, and one-way deals (a dump into cap space)
    return legs


def parse_page(page, season_end):
    """All trades on one season's transaction page -> rows (one per asset)."""
    rows = []
    for day in re.findall(r"<li><span>([^<]+)</span>(.*?)</li>", page, re.S):
        date, block = day
        for k, p in enumerate(re.findall(r"<p>(.*?)</p>", block, re.S)):
            if " traded " not in p:
                continue
            legs = _legs(p)
            if not legs:
                continue
            notes = _text(p.split("</a>.", 1)[-1]) if "</a>." in p else ""
            own = {}                                   # (year, round) -> owners, in the order the notes give them
            for y, r, t in _NOTE_OWN.findall(_text(p)):
                own.setdefault((int(y), 1 if r == "1st" else 2), []).append(t)
            tid = f"{season_end}-{pd.Timestamp(date):%m%d}-{k}"
            for frm, to, chunk in legs:
                for a in _assets(chunk):
                    if a["KIND"] == "pick":
                        left = own.get((a["PICK_YEAR"], a["ROUND"]), [])
                        a["PICK_TEAM_GIVEN"] = bool(left)
                        a["PICK_TEAM"] = left.pop(0) if left else frm
                    rows.append({"TRADE_ID": tid, "SEASON_END": season_end, "DATE": pd.Timestamp(date),
                                 "FROM": frm, "TO": to, **a, "NOTE": notes.strip()[:300],
                                 "TEXT": _text(p).strip()[:600]})
    return rows


def load_trades(refresh=False, seasons_end=SEASONS_END):
    """Every trade on the pages in seasons_end, cached in data/trades_bbref.parquet."""
    if PATH.exists() and not refresh:
        return pd.read_parquet(PATH)
    rows = []
    for y in seasons_end:
        rows += parse_page(_get(f"https://www.basketball-reference.com/leagues/NBA_{y}_transactions.html"), y)
    d = pd.DataFrame(rows)
    d["name_key"] = d["NAME"].map(lambda n: norm_name(n) if isinstance(n, str) else None)
    d.to_parquet(PATH, index=False)
    return d
