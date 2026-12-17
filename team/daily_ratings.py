"""Every player's rating as it stood each day, saved before the next games and never changed, so it can be graded later.

    from daily_ratings import *
    save_daily_ratings(proj, df_master, "2026-12-16")   # the site build does this; a day already saved is left alone
    load_daily_ratings()                                # every day stacked, with a THROUGH column

One file a day, data/daily_ratings/<last day of games it includes>.csv; it counts for games after that day and after
SAVED_AT (UTC). The nightly backup pushes it to a private repo, whose push date backs up when it was made.
  RATING          the mix used for a player changing teams: last season counts like MOVED_GAMES games. The one to grade
  RATING_SITE     what the standings use: last season's for veterans, this season blended in for first- and second-years
  RATING_SEASON   this season alone (empty before his first game)
"""
import pandas as pd

import team_projection as TP
from nba_viz_utils import DATA_DIR

__all__ = ["save_daily_ratings", "load_daily_ratings", "save_deserving", "load_deserving"]
DAILY_DIR = DATA_DIR / "daily_ratings"
DESERVING_DIR = DATA_DIR / "deserving_history"
DESERVING_TOP = 50


def save_daily_ratings(proj, df_master, through, root=DAILY_DIR):
    """Write the day's file unless it exists. Returns its path, or None if that day was already saved."""
    path = root / f"{pd.Timestamp(through):%Y-%m-%d}.csv"
    if path.exists():
        return None
    season, r = TP.CURRENT, proj.ratings
    TP._refresh_current(proj, df_master, season)
    now = r[season]
    last = [r[s] for s in TP.SEASONS[-3:-1] if s in r]                 # players who haven't played yet this season too
    pids = now.index.union(pd.Index(sorted(set().union(*(x.index[x["MINUTES"] >= TP.RELIABLE_MIN] for x in last)))))
    soph = proj.sophomore_games
    names = df_master.sort_values("SEASON").assign(PLAYER_ID=lambda d: d["PLAYER_ID"].astype(int)).drop_duplicates("PLAYER_ID", keep="last")
    names = names.set_index("PLAYER_ID")
    out = pd.DataFrame({
        "PLAYER": names["PLAYER_NAME"].reindex(pids), "TEAM": names["TEAM_ABBREVIATION"].reindex(pids),
        "GP": now["GP"].reindex(pids).fillna(0).astype(int), "MINUTES": now["MINUTES"].reindex(pids).fillna(0).round(0).astype(int),
        "RATING": TP._moved_rating(pids, season, r, current=True, sophomore_games=soph).round(4),
        "RATING_SITE": TP._known_rating(pids, season, r, current=True, sophomore_games=soph).round(4),
        "RATING_SEASON": now["RATING"].reindex(pids).round(4)}, index=pids)
    out["TEAM"] = out["PLAYER"].map(TP.KNOWN_MOVES).fillna(out["TEAM"])
    if len(out) < 300 or out["RATING"].isna().any():
        raise ValueError(f"{len(out)} players, {int(out['RATING'].isna().sum())} without a rating: not saved")
    out["SAVED_AT"] = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    root.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")                                   # whole or not at all
    out.rename_axis("PLAYER_ID").sort_values("RATING", ascending=False).to_csv(part)
    part.rename(path)
    return path


def load_daily_ratings(root=DAILY_DIR):
    return pd.concat([pd.read_csv(f).assign(THROUGH=f.stem) for f in sorted(root.glob("*.csv"))], ignore_index=True)


def save_deserving(d, through, root=DESERVING_DIR, top=DESERVING_TOP):
    """Each award's "most deserving" table that day (the build's <award>_des frames, top 50, every column), one file a day,
    data/deserving_history/<last day of games>.csv with an AWARD column, for charts of how those rankings move. A day
    already saved is left alone. Returns its path, or None."""
    path = root / f"{pd.Timestamp(through):%Y-%m-%d}.csv"
    if path.exists():
        return None
    parts = [t.head(top).assign(AWARD=k[:-4]) for k, t in d.items()
             if k.endswith("_des") and isinstance(t, pd.DataFrame) and len(t)]
    if len(parts) < 5:
        raise ValueError(f"only {len(parts)} deserving tables: not saved")
    out = pd.concat(parts, ignore_index=True)
    out.insert(0, "AWARD", out.pop("AWARD"))
    out["SAVED_AT"] = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    root.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    out.to_csv(part, index=False)
    part.rename(path)
    return path


def load_deserving(root=DESERVING_DIR):
    return pd.concat([pd.read_csv(f).assign(THROUGH=f.stem) for f in sorted(root.glob("*.csv"))], ignore_index=True)
