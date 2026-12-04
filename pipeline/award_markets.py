"""What the betting market thinks of this season's awards: Polymarket's prediction markets, as win chances.

    from award_markets import *
    award_market("mvp")                  # one row per player: MARKET (chance he wins), BID, ASK, VOLUME
    award_market("dpoy", max_age_hours=0)   # skip today's saved copy and fetch again
    python3 pipeline/award_markets.py    # every award, printed

Awards: mvp, dpoy, roy, smoy, mip (Polymarket's "NBA: 2026-27 MVP" and so on). Its public API needs no key.

Pricing a player: the middle of the best bid and ask when the spread is tight (MAX_SPREAD); otherwise the best bid,
what someone will actually pay (a thin market's last trade can be weeks old: Holiday's sixth man price was 0.54 on a
0.002 bid). DPOY, sixth man and MIP had under $30k traded in December 2026, against $600k for MVP and $8M for rookie
of the year, so their small numbers are rough. The prices are then scaled to add up to 1 across the players listed (they don't quite, before).
VOLUME is dollars traded on that player; THIN on the frame (.attrs) says the whole market is thin.

Each fetch is saved to data/award_markets/{award}_{season}_{date}.parquet, so the market's view over the season
is kept for comparing against the real votes later.
"""
import sys
from datetime import datetime

import pandas as pd
import requests

from nba_viz_utils import DATA_DIR, SEASONS

FOLDER = DATA_DIR / "award_markets"
API = "https://gamma-api.polymarket.com"
TITLES = {"mvp": "MVP", "dpoy": "Defensive Player of the Year", "roy": "Rookie of the Year",
          "smoy": "Sixth Man of the Year", "mip": "Most Improved Player"}
MAX_SPREAD = 0.05            # bid-ask spread (in chance) up to which the midpoint is the price
THIN_VOLUME = 100_000        # dollars traded on the whole award, below which the market is called thin


def _event(award, season):
    """Polymarket's open event for this award and season ("NBA: 2026-27 MVP")."""
    title = f"NBA: {season} {TITLES[award]}"
    r = requests.get(f"{API}/public-search", params={"q": title, "limit_per_type": 10}, timeout=30)
    r.raise_for_status()
    for e in r.json().get("events", []):
        if (e.get("title") or "").strip() == title:
            r = requests.get(f"{API}/events", params={"slug": e["slug"]}, timeout=30)
            r.raise_for_status()
            return r.json()[0]
    raise LookupError(f"no Polymarket event titled {title!r}")


def _price(m):
    bid, ask = float(m.get("bestBid") or 0), float(m.get("bestAsk") or 1)
    return (bid + ask) / 2 if ask - bid <= MAX_SPREAD else bid


def fetch_award_market(award, season=None):
    season = season or max(SEASONS)
    e = _event(award, season)
    rows = [{"Player": m["groupItemTitle"], "PRICE": _price(m), "BID": float(m.get("bestBid") or 0),
             "ASK": float(m.get("bestAsk") or 1), "VOLUME": float(m.get("volumeNum") or 0)}
            for m in e["markets"]
            if m.get("active") and not m.get("closed") and m.get("acceptingOrders") and m.get("groupItemTitle")]
    d = pd.DataFrame(rows)
    d["MARKET"] = d["PRICE"] / d["PRICE"].sum()
    d = d.sort_values("MARKET", ascending=False).reset_index(drop=True)
    d["MARKET_RANK"] = d.index + 1
    d["FETCHED"] = pd.Timestamp.now(tz="UTC")
    FOLDER.mkdir(parents=True, exist_ok=True)
    d.to_parquet(FOLDER / f"{award}_{season}_{datetime.now():%Y%m%d}.parquet", index=False)
    return d


def award_market(award, season=None, max_age_hours=12):
    """The market for one award: today's saved copy if it's fresh enough, else a new fetch."""
    season = season or max(SEASONS)
    path = FOLDER / f"{award}_{season}_{datetime.now():%Y%m%d}.parquet"
    d = None
    if path.exists() and max_age_hours:
        d = pd.read_parquet(path)
        if pd.Timestamp.now(tz="UTC") - d["FETCHED"].max() > pd.Timedelta(hours=max_age_hours):
            d = None
    d = fetch_award_market(award, season) if d is None else d
    d.attrs.update(award=award, season=season, THIN=bool(d["VOLUME"].sum() < THIN_VOLUME))
    return d


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    for a in sys.argv[1:] or TITLES:
        d = award_market(a)
        print(f"\n{TITLES[a]}{' (thin market)' if d.attrs['THIN'] else ''}")
        print(d.head(8)[["MARKET_RANK", "Player", "MARKET", "BID", "ASK", "VOLUME"]].round(3).to_string(index=False))
