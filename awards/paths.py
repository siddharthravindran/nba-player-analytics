"""What would it take: simulated rest-of-seasons for the MVP race, and what the ones a player wins look like.

    from paths import mvp_paths
    p = mvp_paths(voters, df_master, rating_model)        # {player: {...}} for the season in progress

Each simulated season varies three things from today:
  - form: how each player plays the rest of the way. One shift per player that moves all of his production stats
    together (points, PIE, BPM, usage, impact rating...). Its size comes from this season's game logs: a rotation
    player's scoring over the rest of a season lands about FORM_PTS_SD points from his current average (game-to-game
    noise plus real change; measured Dec 23 from half-season splits: 3.0 points half to half vs 2.5 from noise alone).
  - team record: each team's remaining games, won at its current rate pulled a third of the way toward .500.
  - games: whether he reaches the 65-game rule, at the chance the awards model already gives him.
The vote itself is the MVP model's softmax on the new numbers. Its sharpness is set so the simulated chances match
the published ones as closely as possible: the simulation explains the odds, it doesn't change them.
Then, for each player, the seasons are weighted by his chance of winning in each one, which gives the average path
in the seasons where he wins: his form, his team's record, and what happened to the favorite.
"""
import numpy as np
import pandas as pd

import awards as A

FORM_PTS_SD = 2.3          # rest-of-season scoring vs his current average, points per game (see above)
REGRESS = 1 / 3            # team win rate pulled this far toward .500 for the games left
SIMS = 40_000
PRODUCTION = ["PIE", "BBR_BPM", "USG_PCT", "PTS", "RATING", "WINS_PACE", "BLK", "REB", "TS_PCT", "STL", "AST", "MIN"]


def _scale(raw, z):
    """Raw units per one standard deviation of a column, from the season's own z-scores."""
    ok = np.isfinite(raw) & np.isfinite(z) & (np.abs(z) > 1e-9)
    if ok.sum() < 5:
        return np.nan
    return float(np.polyfit(z[ok], raw[ok], 1)[0])


def mvp_paths(voters, df_master, rating_model, season="2026-27", sims=SIMS, top=12, seed=0, team_proj=None):
    """team_proj: the standings projection (TEAM, W, L, PROJ_W). With it, each team wins its remaining games at the rate
    that projection expects, so the paths agree with the standings page; without it, REGRESS toward .500."""
    pool, Z = A._mvp_frame(df_master, rating_model)
    here = (pool["SEASON"] == season).to_numpy() & pool["ELIGIBLE"].to_numpy()
    pool, Z = pool[here].reset_index(drop=True), Z[here].reset_index(drop=True)
    if pool["DECIDED"].any() or len(pool) < 3:
        return {}
    w = voters.weights.reindex(Z.columns).fillna(0.0)
    X = Z.to_numpy(float)
    base = X @ w.to_numpy()
    reach = np.nan_to_num(pool["REACH_65"].to_numpy(float))
    published = A._win_chances(A._sharpness(voters, pool) * base, reach)

    n = len(pool)
    rng = np.random.default_rng(seed)
    games = pool["TEAM_GAMES"].to_numpy(float)
    left = np.clip(A.SEASON_GAMES - games, 0, None)
    share_left = left / A.SEASON_GAMES                         # how much of the final average is still to be played

    # form: one shift per player, in standard deviations of points, applied to every production stat
    pts_sd = _scale(pool["PTS"].to_numpy(float), Z["PTS"].to_numpy(float)) if "PTS" in Z else 5.6
    form_z = FORM_PTS_SD / pts_sd
    prod = np.array([c in PRODUCTION for c in Z.columns])
    form = rng.standard_normal((sims, n))                      # rest-of-season form, in units of FORM_PTS_SD
    delta = (form * form_z * share_left)[:, :, None] * prod[None, None, :]

    # team records: one draw per team, shared by teammates
    teams = pool["TEAM_ABBREVIATION"].to_numpy()
    wpct = pool["W_PCT"].to_numpy(float)
    ut, ti = np.unique(teams, return_inverse=True)
    t_games = np.array([games[ti == k].max() for k in range(len(ut))])
    t_wpct = np.array([wpct[ti == k][np.argmax(games[ti == k])] for k in range(len(ut))])
    t_left = np.clip(A.SEASON_GAMES - t_games, 0, None).astype(int)
    p_rest = 0.5 + (1 - REGRESS) * (t_wpct - 0.5)
    t_wins_now = np.round(t_wpct * t_games)
    if team_proj is not None and len(team_proj):
        tp = team_proj.set_index("TEAM")
        for k, t in enumerate(ut):
            if t in tp.index:
                w_, l_, pw = float(tp.at[t, "W"]), float(tp.at[t, "L"]), float(tp.at[t, "PROJ_W"])
                t_wins_now[k], t_games[k] = w_, w_ + l_
                t_left[k] = int(max(A.SEASON_GAMES - w_ - l_, 0))
                p_rest[k] = np.clip((pw - w_) / t_left[k], 0.02, 0.98) if t_left[k] else 0.5
    t_wins = t_wins_now + rng.binomial(t_left[None, :], p_rest[None, :], size=(sims, len(ut)))
    final_wpct = t_wins / A.SEASON_GAMES
    if "W_PCT" in Z:
        w_sd = _scale(wpct, Z["W_PCT"].to_numpy(float))
        j = list(Z.columns).index("W_PCT")
        delta[:, :, j] += (final_wpct[:, ti] - wpct[None, :]) / w_sd

    # games: reaching 65, at the model's own chance
    made = rng.random((sims, n)) < reach[None, :]

    score = base[None, :] + delta @ w.to_numpy()

    def chances(t):
        s = t * score
        s = s - s.max(axis=1, keepdims=True)
        e = np.exp(s) * made
        tot = e.sum(axis=1, keepdims=True)
        return np.divide(e, tot, out=np.zeros_like(e), where=tot > 0)

    # sharpness: the one that makes the simulated chances closest to the published ones
    t0 = A._sharpness(voters, pool)
    best, best_t, P = np.inf, t0, None
    for t in t0 * np.array([0.8, 1.0, 1.2, 1.4, 1.7, 2.0, 2.5, 3.0]):
        Pt = chances(t)
        m = Pt.mean(axis=0)
        kl = float(np.sum(published * np.log((published + 1e-9) / (m + 1e-9))))
        if kl < best:
            best, best_t, P = kl, t, Pt
    sim_chance = P.mean(axis=0)

    names = pool["PLAYER_NAME"].tolist()
    fav = int(np.argmax(published))
    team_proj = (t_wins.mean(axis=0))
    out = {}
    for i in np.argsort(-published)[:top]:
        wgt = P[:, i]
        if wgt.sum() <= 0:
            continue
        wn = wgt / wgt.sum()
        k = ti[i]
        row = {
            "team": teams[i],
            "chance": round(float(published[i]), 4),
            "sim_chance": round(float(sim_chance[i]), 4),
            # his scoring the rest of the way, vs his current average, in the seasons he wins (unconditional mean is 0)
            "form_pts": round(float(wn @ form[:, i]) * FORM_PTS_SD, 1),
            "pts_now": round(float(pool["PTS"].iloc[i]), 1),
            "team_wins": round(float(wn @ t_wins[:, k]), 1),
            "team_wins_proj": round(float(team_proj[k]), 1),
            "team_now": f"{int(t_wins_now[k])}-{int(t_games[k] - t_wins_now[k])}",
            "reach_65": round(float(reach[i]), 3),
        }
        if i == fav:                      # the favorite: how he loses. When he reaches 65 games, who beats him and how often
            m65 = made[:, fav]
            if m65.any():
                row["win_if_65"] = round(float(P[m65, fav].mean()), 3)
                lose = P[m65].mean(axis=0)
                lose[fav] = 0
                row["threats_if_65"] = [{"name": names[j], "chance": round(float(lose[j]), 3)} for j in np.argsort(-lose)[:3] if lose[j] >= 0.005]
                row["threats"] = [{"name": names[j], "chance": round(float(published[j]), 4)} for j in np.argsort(-published)[1:4]]
        if i != fav:
            row["favorite"] = names[fav]
            row["fav_misses_65"] = round(float(wn @ (~made[:, fav])), 3)          # in the seasons he wins
            row["fav_misses_65_base"] = round(float(1 - reach[fav]), 3)          # in all seasons
            row["fav_form_pts"] = round(float(wn @ form[:, fav]) * FORM_PTS_SD, 1)
            fk = ti[fav]
            if fk != k:
                row["fav_team_wins"] = round(float(wn @ t_wins[:, fk]), 1)
                row["fav_team_wins_proj"] = round(float(team_proj[fk]), 1)
        out[names[i]] = row
    out = {"season": season, "sims": int(sims), "sharpness": round(float(best_t / t0), 2), "fit_kl": round(best, 4),
           "players": out}
    return out
