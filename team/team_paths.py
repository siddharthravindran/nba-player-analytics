"""What it would take for a team to reach a goal: the simulated seasons where it does, described.

Ask's "what would it take for the Grizzlies to finish top 4". project_season keeps every simulated season
(_LAST["season_sims"]): final wins, conference seed, playoffs, title, and the team strength each season was played
at. For each team and goal (top 4, top 6, playoffs, the 1 seed, the title) this takes the seasons where it happens
and says what they look like: the final record, the record over the games left, how much better than our rating the
team played, and which conference rivals fell back. Same numbers as the standings page: the chance here is its chance.
"""
import numpy as np

GOALS = {                      # key: (label, test on a seed/playoffs/title row)
    "SEED_1": "finish 1st in the conference",
    "TOP_4": "finish top 4 in the conference (home court in the first round)",
    "TOP_6": "finish top 6 (no play-in)",
    "PLAYOFFS": "make the playoffs",
    "TOP_10": "make the play-in or better",
    "TITLE": "win the title",
}
SEASON_GAMES = 82


def _hit(S, goal, k):
    if goal == "SEED_1":
        return S["seed"][:, k] == 1
    if goal == "TOP_4":
        return S["seed"][:, k] <= 4
    if goal == "TOP_6":
        return S["seed"][:, k] <= 6
    if goal == "TOP_10":
        return S["seed"][:, k] <= 10
    if goal == "PLAYOFFS":
        return S["playoffs"][:, k]
    return S["title"][:, k]


def team_paths(S=None, min_seasons=40):
    """{sims, teams: {TEAM: {W, L, left, proj_w, goals: {GOAL: {...}}}}}. A goal is described when at least
    `min_seasons` simulated seasons reach it and it isn't already near-certain (then only its chance)."""
    if S is None:
        import team_projection as TP
        S = TP._LAST.get("season_sims")
    if not S:
        return None
    teams, conf, wins = S["teams"], np.asarray(S["conf"]), np.asarray(S["wins"], float)
    n = len(wins)
    over = np.asarray(S["strength"], float) - np.asarray(S["rating"], float)[None, :]     # played above our rating
    base_w = wins.mean(axis=0)
    out = {}
    for k, t in enumerate(teams):
        w_now, gp = float(S["wins_now"][k]), float(S["gp"][k])
        left = max(SEASON_GAMES - gp, 0)
        rec = {"W": int(w_now), "L": int(gp - w_now), "left": int(left), "proj_w": round(float(base_w[k]), 1), "goals": {}}
        rivals = [j for j in range(len(teams)) if conf[j] == conf[k] and j != k]
        for g in GOALS:
            hit = _hit(S, g, k)
            c = float(hit.mean())
            row = {"chance": round(c, 4), "seasons": int(hit.sum())}
            if hit.sum() >= min_seasons and c < 0.97:
                fw = wins[hit, k]
                row.update(
                    wins=round(float(fw.mean()), 1),
                    wins_low=int(np.percentile(fw, 10)),                 # 9 in 10 of those seasons had at least this many
                    rest_pct=round(float((fw.mean() - w_now) / left), 3) if left else None,
                    rest_pct_proj=round(float((base_w[k] - w_now) / left), 3) if left else None,
                    over=round(float(over[hit, k].mean() - over[:, k].mean()), 1),
                )
                # rivals that fell back most in those seasons (conference teams projected within reach)
                drops = sorted(((float(base_w[j] - wins[hit, j].mean()), j) for j in rivals
                                if base_w[j] >= base_w[k] - 3), reverse=True)
                row["rivals"] = [{"team": teams[j], "proj_w": round(float(base_w[j]), 1), "wins": round(float(wins[hit, j].mean()), 1)}
                                 for d, j in drops[:3] if d >= 1.5]
            rec["goals"][g] = row
        out[t] = rec
    return {"sims": int(n), "teams": out}
