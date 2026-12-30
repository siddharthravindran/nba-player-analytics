"""Does our rating get better if it learns from our own RAPM instead of LEBRON?

    python3 ratings/rapm_test.py

Two copies of the rating model (same stats, same ridge, same seasons) differ only in what they
learn to imitate: LEBRON, or our RAPM (ratings/rapm.py). Neither target is the judge. The judge
is games neither model learned from: every possession of 2025-26 (and 2026-27 so far), predicted
as  league average + offense ratings of the five on offense - defense ratings of the five on D.
Lower error than the other model = better at saying who helps a team score and stop scoring.

Tests
  same season   2025-26 stats -> 2025-26 possessions (no 2025-26 labels were used in training)
  next season   2024-25 stats -> 2025-26 possessions;  2025-26 stats -> 2026-27 possessions
Differences are checked by resampling games (bootstrap), so "better" means more than noise.
Plug-in: any other rating with per-player O and D (e.g. DARKO, if its maker says yes) can be
added to RATERS the same way.
"""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / x) for x in ("", "pipeline", "ratings")]
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import player_ranking as PR  # noqa: E402
from nba_viz_utils import DATA_DIR, load_lebron_seasons  # noqa: E402

RAPM_DIR = ROOT / "data" / "rapm"
ALPHAS = (3000, 10000, 30000, 100000, 300000, 1000000, 3000000)
TRAIN = ["2022-23", "2023-24", "2024-25"]          # the seasons both targets exist for
# Dec 30, 2026: play-by-play now goes back to 2015-16, so RAPM labels exist for 2015-16 .. 2024-25 too.
# RAPM_TRAIN="2015-16,...,2024-25" overrides the list (default kept so older results stay reproducible).
import os  # noqa: E402
TRAIN = os.environ.get("RAPM_TRAIN", "").split(",") if os.environ.get("RAPM_TRAIN") else TRAIN
OFF = [f"off{i}" for i in range(5)]
DEF = [f"def{i}" for i in range(5)]


def rapm_labels():
    out = []
    for s in TRAIN + ["2025-26"]:
        r = pd.read_parquet(RAPM_DIR / f"rapm_{s}.parquet")
        r = r[r.id > 0].assign(SEASON=s, PLAYER_ID=lambda x: x.id.astype(str))[["PLAYER_ID", "SEASON", "ORAPM", "DRAPM"]]
        fb = RAPM_DIR / f"rapm_box_{s}.parquet"
        if fb.exists():                      # box-score-prior RAPM (ratings/rapm_box.py)
            b = pd.read_parquet(fb).rename(columns={"ORAPM": "ORAPM_B", "DRAPM": "DRAPM_B"})
            r = r.merge(b.assign(PLAYER_ID=b.id.astype(str))[["PLAYER_ID", "ORAPM_B", "DRAPM_B"]], on="PLAYER_ID", how="left")
        out.append(r)
    return pd.concat(out)


def models(df_master, train_seasons, alpha=None):
    """Fit the rating model on train_seasons for each target. Returns {name: (coef, icpt)}, Z, pool."""
    df = PR._regular_season(df_master)
    lb = PR._quiet(load_lebron_seasons, str(DATA_DIR))
    lb["PLAYER_ID"] = lb["PLAYER_ID"].astype(str)
    df = df.merge(lb, on=["PLAYER_ID", "SEASON"], how="left").merge(rapm_labels(), on=["PLAYER_ID", "SEASON"], how="left")
    pool = PR._pool(df)
    drop = [c for c in pool.columns if c.startswith("LBR_") or c in ("ORAPM", "DRAPM", "BL_O", "BL_D", "ORAPM_B", "DRAPM_B", "BB_O", "BB_D")]
    features, counts = PR._feature_names(pool.drop(columns=drop))
    Z = PR._standardize(pool, features, counts)
    w = (pool["MIN"] * pool["GP"]).to_numpy()
    inn = pool["SEASON"].isin(train_seasons).to_numpy()
    fits = {}
    pool["BL_O"] = (pool["LBR_O_LEBRON"] + pool["ORAPM"]) / 2
    pool["BL_D"] = (pool["LBR_D_LEBRON"] + pool["DRAPM"]) / 2
    targets = {"LEBRON-trained": ("LBR_O_LEBRON", "LBR_D_LEBRON"), "RAPM-trained": ("ORAPM", "DRAPM"),
               "50/50 blend-trained": ("BL_O", "BL_D")}
    if "ORAPM_B" in pool.columns:
        pool["BB_O"] = (pool["LBR_O_LEBRON"] + pool["ORAPM_B"]) / 2
        pool["BB_D"] = (pool["LBR_D_LEBRON"] + pool["DRAPM_B"]) / 2
        targets.update({"BoxRAPM-trained": ("ORAPM_B", "DRAPM_B"), "LEBRON+BoxRAPM-trained": ("BB_O", "BB_D")})
    for name, (o, d) in targets.items():
        y = pd.DataFrame({"_T_O": pool[o].astype(float), "_T_D": pool[d].astype(float)})
        y["_T"] = y._T_O + y._T_D
        ok = inn & y["_T"].notna().to_numpy()
        a = alpha or _alpha(Z, y, w, ok, pool)
        fits[name] = PR._fit(Z[ok], y[ok], w[ok], a) + (a, int(ok.sum()))
    return fits, Z, pool


def _alpha(Z, y, w, ok, pool):
    seasons = sorted(pool.loc[ok, "SEASON"].unique())
    best, err_best = None, np.inf
    for a in ALPHAS:
        err = []
        for s in seasons:
            held = ok & (pool["SEASON"] == s).to_numpy()
            rest = ok & ~held
            c, i = PR._fit(Z[rest], y[rest], w[rest], a)
            p = PR._predict(Z[held], c, i)
            err.append(np.average((p["RATING"] - y.loc[held, "_T"]) ** 2, weights=w[held]))
        if np.mean(err) < err_best:
            best, err_best = a, np.mean(err)
    return best


def ratings(fit, Z, pool, season):
    coef, icpt = fit[0], fit[1]
    m = (pool["SEASON"] == season).to_numpy()
    p = PR._predict(Z[m], coef, icpt)
    return {int(i): (o, d) for i, o, d in zip(pool.loc[m, "PLAYER_ID"], p["O_RATING"], p["D_RATING"])}


def score(rate, poss, mu):
    """Per-possession predicted points x100 for a {id: (o, d)} rating; unknown players count as 0."""
    o = {k: v[0] for k, v in rate.items()}
    d = {k: v[1] for k, v in rate.items()}
    po = sum(poss[c].map(o).fillna(0).to_numpy() for c in OFF)
    pdf = sum(poss[c].map(d).fillna(0).to_numpy() for c in DEF)
    return mu + po - pdf


def compare(name, preds, poss, mu, n_boot=500, seed=0):
    y = poss.pts.to_numpy() * 100
    base = (y - mu) ** 2
    se = {k: (y - p) ** 2 for k, p in preds.items()}
    games = poss.game.to_numpy()
    ug, inv = np.unique(games, return_inverse=True)
    sums = {k: np.bincount(inv, weights=v - base) for k, v in se.items()}
    cnt = np.bincount(inv)
    print(f"\n{name}: {len(poss):,} possessions, {len(ug)} games")
    print("  error reduction vs. 'every possession scores the league average' (higher is better):")
    for k in se:
        print(f"    {k:22s} {-(sums[k].sum() / cnt.sum()):8.2f}")
    keys = list(se)
    for b in keys[1:]:
        a = keys[0]
        rng = np.random.default_rng(seed)
        diffs = []
        for _ in range(n_boot):
            ix = rng.integers(0, len(ug), len(ug))
            diffs.append((sums[a][ix].sum() - sums[b][ix].sum()) / cnt[ix].sum())
        diffs = np.array(diffs)
        print(f"  {b:24s} beats {a} in {np.mean(diffs > 0):.0%} of {n_boot} resamples "
              f"(gap {np.mean(diffs):+.2f}, 90% range {np.percentile(diffs, 5):+.2f} to {np.percentile(diffs, 95):+.2f})")


if __name__ == "__main__":
    df_master = pd.read_parquet(ROOT / "data" / "df_master_current.parquet")
    fits, Z, pool = models(df_master, TRAIN)
    for k, f in fits.items():
        print(f"{k}: trained on {f[3]} player-seasons ({', '.join(TRAIN)}), ridge penalty {f[2]:g}")
    p25 = pd.read_parquet(RAPM_DIR / "possessions_2025-26.parquet")
    p26 = pd.read_parquet(RAPM_DIR / "possessions_2026-27.parquet")
    mu25, mu26 = p25.pts.mean() * 100, p26.pts.mean() * 100   # each season's own average, the same for every rater

    r = {k: ratings(f, Z, pool, "2025-26") for k, f in fits.items()}
    compare("Same season: 2025-26 stats -> 2025-26 possessions",
            {k: score(v, p25, mu25) for k, v in r.items()}, p25, mu25)

    r = {k: ratings(f, Z, pool, "2024-25") for k, f in fits.items()}
    lb = PR._quiet(load_lebron_seasons, str(DATA_DIR))
    pub = lb[lb.SEASON == "2024-25"]
    r["published LEBRON 24-25"] = {int(i): (o, d) for i, o, d in zip(pub.PLAYER_ID, pub.LBR_O_LEBRON, pub.LBR_D_LEBRON)}
    for tag, f in (("our RAPM 24-25", "rapm_2024-25"), ("our box-prior RAPM 24-25", "rapm_box_2024-25")):
        if (RAPM_DIR / f"{f}.parquet").exists():
            rp = pd.read_parquet(RAPM_DIR / f"{f}.parquet")
            r[tag] = {int(i): (o, d) for i, o, d in zip(rp.id, rp.ORAPM, rp.DRAPM) if i > 0}
    compare("Next season: 2024-25 ratings -> 2025-26 possessions",
            {k: score(v, p25, mu25) for k, v in r.items()}, p25, mu25)

    # the models' own view of the season in progress (trained without 2025-26 labels too)
    r = {k: ratings(f, Z, pool, "2025-26") for k, f in fits.items()}
    pub = lb[lb.SEASON == "2025-26"]
    r["published LEBRON 25-26"] = {int(i): (o, d) for i, o, d in zip(pub.PLAYER_ID, pub.LBR_O_LEBRON, pub.LBR_D_LEBRON)}
    for tag, f in (("our RAPM 25-26", "rapm_2025-26"), ("our box-prior RAPM 25-26", "rapm_box_2025-26")):
        if (RAPM_DIR / f"{f}.parquet").exists():
            rp = pd.read_parquet(RAPM_DIR / f"{f}.parquet")
            r[tag] = {int(i): (o, d) for i, o, d in zip(rp.id, rp.ORAPM, rp.DRAPM) if i > 0}
    compare("Next season: 2025-26 ratings -> 2026-27 possessions so far",
            {k: score(v, p26, mu26) for k, v in r.items()}, p26, mu26)
