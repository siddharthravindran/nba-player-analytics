"""Each game's starting five per team, and who played, from the saved play-by-play (no NBA.com calls).

Dec 27, 2026: built so Ask can show a team's current five beside its opening-night five, and so the Sixth Man model can
tell a fill-in starter (Cam Spencer starting while Ty Jerome is out) from a player who has moved into the lineup.
Cached in data/rapm/starting_fives_<season>.parquet; each run adds only games it hasn't seen.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def game_fives(season="2026-27"):
    """Rows: game, team, five (5 person ids), played (ids who logged any action). Regular season only."""
    import rapm_stints as R
    sd = R.PBP / season
    cache = ROOT / "data" / "rapm" / f"starting_fives_{season}.parquet"
    old = pd.read_parquet(cache) if cache.exists() else pd.DataFrame(columns=["game", "team", "five", "played"])
    seen = set(old["game"])
    todo = [f for f in sorted(sd.glob("00226*.parquet")) if f.stem not in seen]
    rows = []
    if todo:
        pm = R._name_map(sd)
        for f in todo:
            try:
                d = pd.read_parquet(f)
                got, _ = R._game(d, pm, f.stem)
            except Exception:
                continue
            r0 = next((r for r in got if r[0] == 1), None)
            if not r0:
                continue
            tms = [t for t in d["teamTricode"].dropna().unique() if t]
            other = next((t for t in tms if t != r0[1]), None)
            for t, five in ((r0[1], r0[3]), (other, r0[4])):
                if not t:
                    continue
                played = sorted({int(p) for p, tt in zip(d["personId"], d["teamTricode"]) if tt == t and 1000 < int(p) < 10**9})
                rows.append({"game": f.stem, "team": t, "five": [int(x) for x in five], "played": played})
    if rows:
        old = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
        cache.parent.mkdir(parents=True, exist_ok=True)
        old.to_parquet(cache, index=False)
    return old.sort_values("game").reset_index(drop=True)
