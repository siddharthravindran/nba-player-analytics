"""This season's Basketball-Reference advanced stats as they stood on past days, from the Wayback Machine's saved
copies of the page, for the history recompute (recompute_history.py) on days before we saved our own.

    /usr/bin/python3 pipeline/bbref_wayback.py        # fetch every saved copy, write data/bbref_advanced_wayback.parquet

Each copy is parsed with bbref_stats.parse_advanced, the same code as the nightly job. SNAP_TIME is when the copy
was saved (UTC); a day uses the latest copy saved before 10am Pacific that day, so it never sees that day's games.
"""
import gzip
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).parent))
from bbref_stats import parse_advanced  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "bbref_advanced_wayback.parquet"
END_YEAR = 2027
PAGE = f"basketball-reference.com/leagues/NBA_{END_YEAR}_advanced.html"
HEADERS = {"User-Agent": "nothingbutnumbers-history/1.0"}


def snapshots(start="20261001"):
    url = f"https://web.archive.org/cdx/search/cdx?url={PAGE}&from={start}&filter=statuscode:200&collapse=timestamp:8&fl=timestamp"
    r = requests.get(url, headers=HEADERS, timeout=60)
    r.raise_for_status()
    return r.text.split()


def fetch(ts):
    r = requests.get(f"https://web.archive.org/web/{ts}id_/https://www.{PAGE}", headers=HEADERS, timeout=120)
    r.raise_for_status()
    raw = r.content
    if raw[:2] == b"\x1f\x8b":                      # the archive serves some copies still gzipped
        raw = gzip.decompress(raw)
    return raw.decode("utf-8", errors="replace")


def build():
    frames = []
    for ts in snapshots():
        try:
            t = parse_advanced(fetch(ts), END_YEAR)
        except Exception as ex:                      # the preseason page has no table
            print(f"{ts}: skipped ({type(ex).__name__}: {ex})")
            continue
        t["SNAP_TIME"] = pd.to_datetime(ts, format="%Y%m%d%H%M%S")
        frames.append(t)
        print(f"{ts}: {len(t)} players, most games {pd.to_numeric(t['BBR_G'], errors='coerce').max():.0f}")
        time.sleep(2)
    out = pd.concat(frames, ignore_index=True)
    out.to_parquet(OUT, index=False)
    print(f"wrote {OUT} ({out['SNAP_TIME'].nunique()} copies)")
    return out


def asof(day, copies=None):
    """The copy a day should use (saved before 10am Pacific that day, so games through the day before), without
    SNAP_TIME, or None if there's none."""
    copies = pd.read_parquet(OUT) if copies is None else copies
    cut = pd.Timestamp(day) + pd.Timedelta(hours=18)            # 10am Pacific in UTC (17h in PDT; 18h is the safe side)
    ok = copies[copies["SNAP_TIME"] < cut - pd.Timedelta(hours=1)]
    if ok.empty:
        return None
    t = ok["SNAP_TIME"].max()
    return ok[ok["SNAP_TIME"] == t].drop(columns="SNAP_TIME"), t


if __name__ == "__main__":
    build()
