"""Market inefficiencies: what NBA teams pay for vs what wins, for Ask ("are defenders underpaid", "does defense get
paid", "most underpaid defenders") and the cards. Writes ask/f/market.json from the Contracts and Players facts.

    python3 pipeline/market.py          # from the site's ask/f/contracts.json + players.json (no requests)

First entry (Jan 1, 2027, user: "are defenders underpaid?"): offense vs defense. Veterans (no rookie-scale deals) with
15+ minutes a game. Salary this season regressed on our offense and defense ratings (points per 100 possessions over an
average player): the market's price for a point of each. Our contract values (worth vs owed, the Contracts page) count a
point of defense like a point of offense, so "underpaid" is by our model; the salary split stands on its own.
Also called from site/ask_data.build each night, after the facts it reads are written.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / "nothing-but-numbers" / "ask" / "f"
MIN_MPG = 15.0
TOP_D = 30            # "strong defenders": the top 30 of the sample by our defense rating
GAP = 1.0             # defense-first: defense rating at least 1 point above offense (offense-first the reverse)


def _frame(contracts, players):
    c = pd.DataFrame(contracts)
    p = pd.DataFrame(players)
    keep = ["Player", "SALARY_NOW_M", "ROOKIE", "VALUE_M", "WORTH_M", "OWED_M", "THROUGH"]
    d = p.merge(c[[k for k in keep if k in c.columns]], on="Player")
    rookie = d["ROOKIE"].fillna(False).astype(bool) if "ROOKIE" in d else False
    d = d[~rookie & d["SALARY_NOW_M"].notna() & (d["MIN"] >= MIN_MPG) & d["O_RATING"].notna() & d["D_RATING"].notna()]
    return d.copy()


def offense_defense(contracts, players):
    d = _frame(contracts, players)
    if len(d) < 50:
        return None
    X = np.c_[np.ones(len(d)), d["O_RATING"], d["D_RATING"]]
    b = np.linalg.lstsq(X, d["SALARY_NOW_M"], rcond=None)[0]
    d["TYPE"] = np.where(d["D_RATING"] - d["O_RATING"] >= GAP, "defense-first",
                         np.where(d["O_RATING"] - d["D_RATING"] >= GAP, "offense-first", "balanced"))
    v = d.dropna(subset=["VALUE_M"])
    groups = {t: {"n": int(len(g)), "median_value_m": round(float(g["VALUE_M"].median()), 1),
                  "mean_salary_m": round(float(g["SALARY_NOW_M"].mean()), 1)} for t, g in v.groupby("TYPE")}
    d["D_RANK"] = d["D_RATING"].rank(ascending=False, method="min").astype(int)
    top = v.assign(D_RANK=d["D_RANK"]).sort_values("D_RATING", ascending=False).head(TOP_D)
    rows = [[r.Player, r.TEAM, round(float(r.D_RATING), 2), int(r.D_RANK), round(float(r.O_RATING), 2), round(float(r.SALARY_NOW_M), 2),
             round(float(r.VALUE_M), 1), r.THROUGH, r.TYPE] for r in top.sort_values("VALUE_M", ascending=False).itertuples()]
    return {"n": int(len(d)), "min_mpg": MIN_MPG, "top_d": TOP_D, "gap": GAP,
            "top_underpaid": int((top["VALUE_M"] > 0).sum()),       # "25 of the 30 best defenders are worth more than they're paid"
            "per_point_m": {"offense": round(float(b[1]), 1), "defense": round(float(b[2]), 1)},
            "corr": {"offense": round(float(d["SALARY_NOW_M"].corr(d["O_RATING"])), 2),
                     "defense": round(float(d["SALARY_NOW_M"].corr(d["D_RATING"])), 2)},
            "groups": groups,
            "cols": ["name", "team", "d_rating", "d_rank", "o_rating", "salary_m", "value_m", "through", "type"],
            "defenders": rows}


def build(contracts, players, out=OUT, season=None, through=None):
    od = offense_defense(contracts, players)
    if od is None:
        return None
    data = {"season": season, "through": through, "offense_defense": od}
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "market.json").write_text(json.dumps(data, separators=(",", ":")))
    return data


if __name__ == "__main__":
    c = json.loads((OUT / "contracts.json").read_text())
    p = json.loads((OUT / "players.json").read_text())
    man = json.loads((OUT.parent / "manifest.json").read_text())
    r = build(c, p, season=man.get("season"), through=man.get("through"))
    od = r["offense_defense"]
    print(f"{od['n']} players; per point: offense ${od['per_point_m']['offense']}M, defense ${od['per_point_m']['defense']}M;"
          f" corr O {od['corr']['offense']} D {od['corr']['defense']}")
    print(od["groups"])
    for x in od["defenders"][:10]:
        print(x)
