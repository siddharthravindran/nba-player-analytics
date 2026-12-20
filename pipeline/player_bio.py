"""Height, weight, position, draft, college and country for every player on a roster, from NBA.com's player index.

    from player_bio import load_bio
    bio = load_bio()          # DataFrame by PLAYER_ID (int): HEIGHT ("6-1"), WEIGHT (lbs), POSITION, DRAFT, COLLEGE, COUNTRY

One request covers the league. The file (data/player_index_<season>.parquet) is refetched when it's a week old;
if NBA.com doesn't answer, the old file is used.
"""
import time

import pandas as pd

from nba_viz_utils import ACTIVE_SEASON, DATA_DIR

MAX_AGE_DAYS = 7
POSITIONS = {"G": "guard", "F": "forward", "C": "center", "G-F": "guard-forward", "F-G": "forward-guard",
             "F-C": "forward-center", "C-F": "center-forward"}


def _path(season):
    return DATA_DIR / f"player_index_{season}.parquet"


def fetch(season=ACTIVE_SEASON):
    from nba_api.stats.endpoints import playerindex
    t = playerindex.PlayerIndex(season=season, timeout=45).get_data_frames()[0]
    t.to_parquet(_path(season))
    return t


def load_bio(season=ACTIVE_SEASON, refresh=None):
    f = _path(season)
    stale = not f.exists() or (time.time() - f.stat().st_mtime) > MAX_AGE_DAYS * 86400
    t = None
    if refresh or (refresh is None and stale):
        try:
            t = fetch(season)
        except Exception as ex:
            print(f"⚠️ player index not refreshed ({type(ex).__name__}); using the saved copy")
    if t is None:
        if not f.exists():
            return pd.DataFrame(columns=["HEIGHT", "WEIGHT", "POSITION", "DRAFT", "COLLEGE", "COUNTRY"])
        t = pd.read_parquet(f)

    def draft(r):
        if pd.isna(r.DRAFT_YEAR):
            return "Undrafted"
        if pd.isna(r.DRAFT_NUMBER):
            return f"{int(r.DRAFT_YEAR)}"
        return f"{int(r.DRAFT_YEAR)}, round {int(r.DRAFT_ROUND)}, pick {int(r.DRAFT_NUMBER)}"
    out = pd.DataFrame({
        "PLAYER_ID": t["PERSON_ID"].astype(int),
        "HEIGHT": t["HEIGHT"].where(t["HEIGHT"].astype(str).str.contains("-"), None),
        "WEIGHT": pd.to_numeric(t["WEIGHT"], errors="coerce"),
        "POSITION": t["POSITION"].replace("", None),
        "DRAFT": [draft(r) for r in t.itertuples()],
        "COLLEGE": t["COLLEGE"].replace("", None),
        "COUNTRY": t["COUNTRY"].replace("", None),
    })
    return out.set_index("PLAYER_ID")


def birthdates(ids=None, sleep=0.7):
    """{PLAYER_ID: "YYYY-MM-DD"} from NBA.com's commonplayerinfo, one request per player. Kept in
    data/player_birthdates.parquet; only players not in it yet are fetched (a birthday never changes)."""
    from nba_api.stats.endpoints import commonplayerinfo
    f = DATA_DIR / "player_birthdates.parquet"
    have = pd.read_parquet(f) if f.exists() else pd.DataFrame(columns=["PLAYER_ID", "BIRTHDATE"])
    known = set(have["PLAYER_ID"].astype(int))
    ids = [int(i) for i in (ids if ids is not None else load_bio(refresh=False).index) if int(i) not in known]
    new = []
    for n, pid in enumerate(ids):
        try:
            t = commonplayerinfo.CommonPlayerInfo(player_id=pid, timeout=30).get_data_frames()[0]
            new.append({"PLAYER_ID": pid, "BIRTHDATE": str(t["BIRTHDATE"].iloc[0])[:10]})
        except Exception as ex:
            print(f"  {pid}: {type(ex).__name__}")
        if new and (len(new) % 50 == 0 or n == len(ids) - 1):
            have = pd.concat([have, pd.DataFrame(new)], ignore_index=True).drop_duplicates("PLAYER_ID", keep="last")
            have.to_parquet(f)
            new = []
        time.sleep(sleep)
    if new:
        have = pd.concat([have, pd.DataFrame(new)], ignore_index=True).drop_duplicates("PLAYER_ID", keep="last")
        have.to_parquet(f)
    return dict(zip(have["PLAYER_ID"].astype(int), have["BIRTHDATE"]))
