"""Rim points saved: how many points per 100 opponent shots a defender saves at the rim while he's on the floor.

Two parts, each from every opponent field-goal attempt with the five defenders on the floor (saved play-by-play,
data/pbp; lineups walked by rapm_stints):
  from_share  fewer shots at the rim (4 ft or closer) while he's on: each shot moved out is worth the gap between a rim
              shot and the average other shot
  from_fg     a lower FG% on the rim shots taken while he's on
Ridge regression, the offense (team-season) as a control. 2022-23 to 2025-26 are fit once into a prior
(data/rim/prior_<rim|made>.parquet); this season is fit on top of it nightly, so a player with few minutes stays near
his past. Tested Dec 29, 2026: the shot-share part repeats year to year (r 0.42-0.50) and the prior predicts the next
season better than the last season alone; the FG% part is noisier (r 0.24-0.35). Threes are taken as 22.5 ft and out
(the shot files keep distance, not shot value).

    python3 pipeline/rim_saved.py            # this season (and the prior, the first time)
    rim_saved.build()                        # the nightly step; writes data/rim/rim_saved_<season>.parquet
    rim_saved.load()                         # what pages and Ask read: name-keyed frame, or None

Makes no requests.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "data" / "rim"
RIM = 4
PRIOR_SEASONS = ["2022-23", "2023-24", "2024-25", "2025-26"]
SEASON = "2026-27"
ALPHA = {"rim": 2000, "made": 2000}
MIN_SHOTS = 300          # opponent shots with him on before a number is shown
sys.path.insert(0, str(HERE))


def _shots(season):
    """Every field-goal attempt in a season with the five defenders: (game, off, def, dist, made, d0..d4)."""
    src = (HERE / "rapm_stints.py").read_text()
    hook = "            if t not in on:\n                continue\n"
    add = hook + ('            if a in ("Made Shot", "Missed Shot"):\n'
                  '                _de = [x for x in teams if x != t][0]\n'
                  '                if len(on[_de]) == 5:\n'
                  '                    SHOTS.append((gid, t, _de, float(r.shotDistance or 0), r.shotResult == "Made", tuple(sorted(on[_de]))))\n')
    if src.count(hook) != 1:
        raise RuntimeError("rapm_stints changed: the shot hook no longer matches")
    src = src.replace(hook, add).replace('if __name__ == "__main__":', "if False:")
    # never let this copy write the possession files
    src = src.replace('    df.to_parquet(OUT / f"possessions_{season}.parquet", index=False)\n', "").replace(
        '    pd.DataFrame(SKIPS, columns=["game", "period", "why"]).to_parquet(OUT / f"skipped_{season}.parquet", index=False)\n', "")
    if "to_parquet(OUT / f\"possessions_" in src:
        raise RuntimeError("rapm_stints changed: couldn't take out its possession write")
    shots = []
    ns = {"__file__": str(HERE / "rapm_stints.py"), "__name__": "rim_stints", "SHOTS": shots}
    exec(compile(src, "rim_stints", "exec"), ns)
    ns["build"](season)
    s = pd.DataFrame(shots, columns=["game", "off", "def", "dist", "made", "d_ids"])
    ids = pd.DataFrame(s.pop("d_ids").tolist(), columns=[f"d{i}" for i in range(5)])
    return pd.concat([s, ids], axis=1)


def _load_shots(season, refresh=False):
    f = OUT / f"shots_{season}.parquet"
    if refresh or not f.exists():
        OUT.mkdir(parents=True, exist_ok=True)
        _shots(season).to_parquet(f, index=False)
    s = pd.read_parquet(f)
    s["rim"] = (s.dist <= RIM).astype(float)
    s["off"] = s["off"] + "_" + season
    s["pts"] = s.made * np.where(s.dist >= 22.5, 3, 2)
    return s


def _fit(s, target, alpha, prior=None):
    from scipy import sparse
    from sklearn.linear_model import Ridge
    if target == "made":
        s = s[s.rim == 1]
    pids = sorted(set(pd.unique(s[[f"d{i}" for i in range(5)]].values.ravel())))
    ix = {p: i for i, p in enumerate(pids)}
    offs = sorted(s.off.unique())
    oix = {t: len(pids) + i for i, t in enumerate(offs)}
    rows = np.repeat(np.arange(len(s)), 6)
    cols = np.column_stack([s[f"d{i}"].map(ix).values for i in range(5)] + [s.off.map(oix).values]).ravel()
    X = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(s), len(pids) + len(offs)))
    y = s[target].values - s[target].mean()
    base = np.zeros(len(pids))
    if prior is not None:
        base = np.array([prior.get(p, 0.0) for p in pids])
        y = y - X[:, :len(pids)] @ base
    m = Ridge(alpha=alpha, fit_intercept=False, solver="sparse_cg", max_iter=3000).fit(X, y)
    n = np.asarray(X[:, :len(pids)].sum(axis=0)).ravel()
    return pd.DataFrame({"coef": m.coef_[:len(pids)] + base, "n": n}, index=pids)


def _prior():
    """The 2022-23 to 2025-26 fit and the league's points per shot, made once."""
    fr, fm, fl = OUT / "prior_rim.parquet", OUT / "prior_made.parquet", OUT / "prior_league.parquet"
    if not (fr.exists() and fm.exists() and fl.exists()):
        s = pd.concat([_load_shots(x) for x in PRIOR_SEASONS])
        _fit(s, "rim", ALPHA["rim"]).to_parquet(fr)
        _fit(s, "made", ALPHA["made"]).to_parquet(fm)
        pd.DataFrame([{"v_rim": s[s.rim == 1].pts.mean(), "v_out": s[s.rim == 0].pts.mean(), "share": s.rim.mean()}]).to_parquet(fl)
    return pd.read_parquet(fr), pd.read_parquet(fm), pd.read_parquet(fl).iloc[0]


def _names(season):
    out = {}
    try:
        from nba_api.stats.static import players          # bundled with the package: no request
        out.update({p["id"]: p["full_name"] for p in players.get_players()})
    except Exception:
        pass
    for f in sorted((ROOT / "cache").glob(f"player_game_minutes_{season}_*.parquet"))[-1:]:
        m = pd.read_parquet(f, columns=["PLAYER_ID", "PLAYER_NAME"])
        out.update(dict(zip(m.PLAYER_ID, m.PLAYER_NAME)))
    return out


def build(season=SEASON):
    started = time.time()
    pr, pm, lg = _prior()
    s = _load_shots(season, refresh=True)
    now_r = _fit(s, "rim", ALPHA["rim"] * 1.5, prior=pr.coef.to_dict())
    now_m = _fit(s, "made", ALPHA["made"] * 1.5, prior=pm.coef.to_dict())
    t = now_r.rename(columns={"coef": "share", "n": "shots"}).join(now_m.rename(columns={"coef": "fg", "n": "rim_shots"}), how="left")
    t = t.fillna({"fg": 0.0, "rim_shots": 0})
    t["from_share"] = -t.share * (lg.v_rim - lg.v_out) * 100
    t["from_fg"] = -t.fg * 2 * lg.share * 100
    t["saved"] = t.from_share + t.from_fg
    nm = _names(season)
    t["name"] = t.index.map(nm)
    t = t[t.name.notna()].copy()
    t.index.name = "PLAYER_ID"
    t["through"] = s.game.max()
    OUT.mkdir(parents=True, exist_ok=True)
    t.reset_index().to_parquet(OUT / f"rim_saved_{season}.parquet", index=False)
    print(f"🛡️ rim points saved: {len(t)} players, {len(s):,} shots ({time.time() - started:.0f}s)")
    return t


def load(season=SEASON, min_shots=MIN_SHOTS):
    """name -> row (saved, from_share, from_fg, shots), players with min_shots; None if the file isn't there."""
    f = OUT / f"rim_saved_{season}.parquet"
    if not f.exists():
        return None
    t = pd.read_parquet(f)
    t = t[t.shots >= min_shots].drop_duplicates("name").set_index("name")
    return t


if __name__ == "__main__":
    t = build()
    print(t[t.shots >= 800].sort_values("saved", ascending=False).head(10)[["name", "saved", "from_share", "from_fg", "shots"]].round(2).to_string())
