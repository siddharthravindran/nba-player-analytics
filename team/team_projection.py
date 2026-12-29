"""Where will every team finish? Final records from point margins and the schedule still to play.

    from team_projection import *
    proj = load_or_fit_projection(df_master, model)   # the saved fit, refitted when a week old (a fit takes ~6 minutes)
    proj = fit_projection(df_master, model)       # fits on past seasons, prints how it would have done
    project_season(proj, df_master, absences=KNOWN_ABSENCES)   # this season, with known injuries
    proj.check                                    # every past season frozen at the same point, vs what happened

    fit_projection() with no arguments leaves the players out: margins and schedule only.

How it works
  - Each team's rating is points per game better than average, after adjusting
    for opponents and home court: a least-squares fit of every game's margin.
  - Early on that is pulled toward a prior built from the roster: each
    player's rating from player_ranking (last season's, so it is known before
    the games), weighted by his share of the team's minutes so far. Rookies'
    ratings come from this season once they have games (ROOKIE_GAMES), and
    second-year players' blend this season into their rookie year's
    (Projection.sophomore_games, fitted: past seasons use a box-score stand-in
    for the rating at the freeze point). Trades and
    signings count from day one. Some of last season's team rating can be kept
    too. How hard to pull (the prior counts like PRIOR_GAMES games), the weight
    on the roster and the carry-over are fitted on past seasons, frozen at the
    same point, by how well each would have predicted the final records.
  - Going forward each player is expected to play his usual minutes x his
    availability (his last three seasons' share of games, pulled toward the
    usual 82%): an iron man counts more than a player who misses a third of
    every season. Known absences (project_season's `absences`, e.g.
    KNOWN_ABSENCES from awards.py: games still to miss) take him out for that
    stretch. Minutes go to teammates, and the change in roster strength is
    applied at the weight fitted above. This part can't be tested on past
    seasons (there are no old injury reports), so treat it as a reasoned
    adjustment, not a measured one.
  - Every remaining game gets a home win chance from the two ratings, home
    court and the spread of real game margins. The season is played out 10,000
    times, each time with ratings drawn around the estimates (they are only
    estimates), so the ranges stay honest.

What it can't see: injuries nobody has reported, future trades, rest days,
and players who haven't played this season at all (they aren't on any roster
in the data).
"""
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import norm

from nba_viz_utils import cached_fetch

__all__ = ["fit_projection", "load_or_fit_projection", "project_season", "vote_standings", "RETURNING", "KNOWN_MOVES", "load_games", "player_ratings"]

SEASONS = [f"{y}-{str(y + 1)[2:]}" for y in range(2015, 2027)]
CURRENT = SEASONS[-1]
CUTOFFS = (10, 15, 20, 30, 41)                 # games per team at which past seasons are frozen for fitting
PRIOR_GAMES = (2, 4, 6, 8, 10, 14, 20, 30)
CARRY = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
SIMS = 10_000
LUCK_WEIGHTS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)  # share of wins-above-rating (close games) carried into the rating, fitted
SEASON_GAMES = 82
SD_SCALES = (1.0, 1.25, 1.5, 1.75, 2.0, 2.5)   # widen the rating uncertainty: injuries and trades are still to come
ROSTER_WEIGHT = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25)
CARRY_WITH_ROSTER = (0.0, 0.2, 0.4, 0.6)
ROOKIE_RATING = -1.5                           # a player with no reliable past season: below average, a judgment
RELIABLE_MIN = 500                             # minutes in a season before his rating there is used
SETTLED_GP = 5                                 # games this season before his minutes per game are trusted
ROOKIE_GAMES = 10                              # a new player's own rating this season counts like this many games against ROOKIE_RATING
# Second-year players: this season's rating is blended into last season's (his rookie year), last season counting like
# Projection.sophomore_games games. Fitted from these (None = off). Past seasons use a box-score stand-in for the rating
# at the freeze point (_box_rating: per-36 box stats fitted to the model's rating on full seasons, r = 0.96 held out).
SOPHOMORE_GAMES = (None, 5, 10, 20, 40, 80)
# A player changing teams (KNOWN_MOVES, moves=, the trade machine): this season's rating is blended into last season's, which
# counts like this many games. Nine past seasons, 20 games in: 20 was best at predicting how veterans played from there (miss
# 1.03 rating points, 1.19 on last season alone; picked every time a season was left out). Only for players who move: for
# everyone else it made final wins slightly worse (4.8 wins off, not 4.7), as a team's margins already have his season in them.
MOVED_GAMES = 20
BOX_STATS = ["PTS", "FGA", "FTA", "FG3M", "OREB", "DREB", "AST", "TOV", "STL", "BLK", "PF", "PLUS_MINUS"]
BOX_MIN = 50                                   # minutes so far before the box-score stand-in is used
USUAL_AVAILABILITY = 0.82                      # share of games the typical rotation player plays
AVAILABILITY_SEASONS = (0.5, 0.3, 0.2)         # weights on the last three seasons' share of games played
AVAILABILITY_PRIOR = 0.5                       # the usual rate counts like half a season against his own history
ROTATION_MPG = 20                              # rotation players' minutes going forward: minutes per game x availability
TEAM_MINUTES = 240
STARTERS = 5                                   # minutes freed up go to the bench (players 6 and down) first
MAX_MPG = 36                                   # nobody is pushed past this to fill minutes
POSITIONS = True                               # minutes freed up go first to the same position group (guards, forwards, centers),
                                               # and a player added takes them from his own group: each team keeps its usual mix
# Minutes a player plays when his team's rotation is healthy, where this season's are inflated by teammates' injuries
# (or he'd lose minutes when someone returns). Those above it are given back first once the rotation is full. Without an
# entry, nobody's minutes are treated as a fill-in (AUTO_ROLES). From game logs: his minutes in games the injured players all played.
AUTO_ROLES = False   # True: without an entry, last season's minutes are his role. Off: it also cuts young players who earned more
ROLES = {"Anthony Black": 27.5}     # 2025-26 games with Suggs and Banchero both playing (33, BBRef); 32.4 with one out
POSITION_WEIGHT = 0.5                          # share of a group's missing minutes kept in the group (the rest: anyone). A judgment
POSITION_GROUP = {"PG": "G", "SG": "G", "SF": "F", "PF": "F", "C": "C"}
# Players who haven't played this season but are expected to: {name as in the master: (team, date back)}. A line in the injury
# cell (add_absences) wins over the date. From that date on he plays his last season's minutes, times his usual availability, at his
# past rating: nothing is taken off for the injury. A third entry overrides the minutes, a fourth the rating: (team, date, 26, 1.5).
# An entry is ignored once he has played. Dates are judgments; delete or change one with RETURNING["..."] = ... in the notebook.
RETURNING = {"Jimmy Butler III": ("GSW", "2027-01-15")}     # torn ACL; reported as January or February (Nov 22, 2026)
# Traded players who haven't played for their new team yet: the master keeps them on the old one until they do, so
# every projection moves them here (a moves= argument overrides). An entry is harmless once he has played there.
KNOWN_MOVES = {"Jalen Green": "NOP", "Dejounte Murray": "PHX",
               # Dec 10, 2026 (ESPN): MPJ, Mann, 2027 NYK 1st (top-16), 2029 worst of DAL/PHX/HOU 1st, two 2nds for Murphy, Poole
               "Michael Porter Jr.": "NOP", "Terance Mann": "NOP", "Trey Murphy III": "BKN", "Jordan Poole": "BKN",
               # Dec 16, 2026 (ESPN; agreed, not official yet): Gordon, Nnaji, CLE's unprotected 2031 1st, SAC's 2032 2nd for these three
               "Aaron Gordon": "LAC", "Zeke Nnaji": "LAC", "Rui Hachimura": "DEN", "Derrick Jones Jr.": "DEN", "Kris Dunn": "DEN",
               # Dec 29, 2026 (ESPN; reported, not official yet): Green, Porzingis, Moody and GSW's unprotected 2032 1st for Davis
               "Anthony Davis": "GSW", "Draymond Green": "WAS", "Kristaps Porzingis": "WAS", "Moses Moody": "WAS"}
EAST = {"ATL", "BOS", "BKN", "CHA", "CHI", "CLE", "DET", "IND", "MIA", "MIL", "NYK", "ORL", "PHI", "TOR", "WAS"}


def _fetch_games(season):
    from nba_api.stats.endpoints import LeagueGameFinder
    return cached_fetch(f"team_games_{season}_regular",
                        lambda: LeagueGameFinder(player_or_team_abbreviation="T", season_nullable=season,
                                                 season_type_nullable="Regular Season", league_id_nullable="00",
                                                 timeout=60).get_data_frames()[0],
                        force_refresh=(season == CURRENT))


def load_games(season):
    """One row per game played: GAME_ID, DATE, HOME, AWAY (abbreviations), HOME_PTS, AWAY_PTS, MARGIN (home minus away)."""
    g = _fetch_games(season)
    # neutral-site games can list both teams under the same "AWAY @ HOME", so read the home team from the text
    is_home = g["TEAM_ABBREVIATION"] == np.where(g["MATCHUP"].str.contains(" @ "), g["MATCHUP"].str.split(" @ ").str[-1],
                                                 g["MATCHUP"].str.split(" vs. ", regex=False).str[0])
    home = g[is_home].set_index("GAME_ID")
    away = g[~is_home].set_index("GAME_ID")
    both = home.join(away, lsuffix="_H", rsuffix="_A", how="inner")
    out = pd.DataFrame({"DATE": pd.to_datetime(both["GAME_DATE_H"]), "HOME": both["TEAM_ABBREVIATION_H"],
                        "AWAY": both["TEAM_ABBREVIATION_A"], "HOME_PTS": both["PTS_H"], "AWAY_PTS": both["PTS_A"]})
    out["MARGIN"] = out["HOME_PTS"] - out["AWAY_PTS"]
    out = out.sort_values("DATE").reset_index().rename(columns={"index": "GAME_ID"})
    if season == CURRENT:
        # the game log lists games still being played, with their scores so far: keep only finished ones
        try:
            sch = _schedule(season)
            final = set(sch.loc[sch["gameStatus"] == 3, "gameId"].astype(str))
            out = out[out["GAME_ID"].astype(str).isin(final)]
        except Exception as e:
            today = pd.Timestamp.today().normalize()
            print(f"⚠️ schedule not available ({type(e).__name__}); leaving out games dated {today.date()} or later")
            out = out[out["DATE"] < today]
    return out.reset_index(drop=True)


_SCHEDULE_MEMO = {}


def _schedule(season):
    """The league schedule with each game's status (3 = final); refetched at most every 10 minutes."""
    hit = _SCHEDULE_MEMO.get(season)
    if hit is not None and time.time() - hit[0] < 600:
        return hit[1]
    from nba_api.stats.endpoints import ScheduleLeagueV2
    sch = cached_fetch(f"schedule_{season}", lambda: ScheduleLeagueV2(season=season, timeout=60).get_data_frames()[0],
                       force_refresh=(season == CURRENT))
    _SCHEDULE_MEMO[season] = (time.time(), sch)
    return sch


def _remaining_schedule(season=CURRENT):
    """Regular-season games not yet played (both teams known): HOME, AWAY, DATE."""
    sch = _schedule(season)
    sch = sch[sch["gameId"].astype(str).str.startswith("002") & (sch["gameStatus"] != 3)]
    sch = sch[sch["homeTeam_teamTricode"].notna() & sch["awayTeam_teamTricode"].notna()
              & (sch["homeTeam_teamTricode"] != "") & (sch["awayTeam_teamTricode"] != "")]
    return pd.DataFrame({"HOME": sch["homeTeam_teamTricode"].to_numpy(), "AWAY": sch["awayTeam_teamTricode"].to_numpy(),
                         "DATE": pd.to_datetime(sch["gameDate"]).to_numpy()})


def _ratings(games, teams, prior=None, prior_games=0.0):
    """Ratings (points better than average) and home court, by least squares pulled toward `prior`."""
    idx = {t: i for i, t in enumerate(teams)}
    n, k = len(games), len(teams)
    X = np.zeros((n, k + 1))
    X[:, 0] = 1.0
    X[np.arange(n), 1 + games["HOME"].map(idx).to_numpy()] = 1.0
    X[np.arange(n), 1 + games["AWAY"].map(idx).to_numpy()] = -1.0
    y = games["MARGIN"].to_numpy(float)
    prior = np.zeros(k) if prior is None else prior
    lam = np.sqrt(max(prior_games, 1e-6))                                # each team's prior counts like `prior_games` games
    P = np.hstack([np.zeros((k, 1)), np.eye(k) * lam])
    sumzero = np.hstack([[0.0], np.ones(k)]) * 10.0                      # ratings average zero
    A = np.vstack([X, P, sumzero])
    b = np.concatenate([y, prior * lam, [0.0]])
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    played = np.bincount(np.concatenate([games["HOME"].map(idx), games["AWAY"].map(idx)]), minlength=k)
    return pd.Series(sol[1:], index=teams), float(sol[0]), played


def _cut(games, per_team):
    """Games played up to the date when the median team had played `per_team` games."""
    counts = pd.concat([games[["DATE", "HOME"]].rename(columns={"HOME": "T"}), games[["DATE", "AWAY"]].rename(columns={"AWAY": "T"})])
    counts = counts.sort_values("DATE")
    counts["N"] = counts.groupby("T").cumcount() + 1
    day = counts[counts["N"] == per_team].groupby("T")["DATE"].first().median()
    return games[games["DATE"] <= day], games[games["DATE"] > day], day


def _record(games, teams):
    w = pd.Series(0, index=teams, dtype=float)
    hw = games["MARGIN"] > 0
    w = w.add(games.loc[hw, "HOME"].value_counts(), fill_value=0).add(games.loc[~hw, "AWAY"].value_counts(), fill_value=0)
    gp = games["HOME"].value_counts().add(games["AWAY"].value_counts(), fill_value=0).reindex(teams).fillna(0)
    return w.reindex(teams).fillna(0), gp


def _luck(played, r, home, sigma, teams):
    """Each team's wins so far above what its rating says it should have won in those same games, per game, in points of
    rating (win share x sigma x sqrt(2 pi), the slope of the win chance at even). Close-game luck, mostly; LUCK_WEIGHTS
    fits how much of it carries forward."""
    wins_now, gp = _record(played, teams)
    over = (wins_now - _expected_wins(played, r, home, sigma, teams)) / gp.replace(0, np.nan)
    return over.fillna(0) * sigma * np.sqrt(2 * np.pi)


def _expected_wins(rest, r, home, sigma, teams):
    p = norm.cdf((home + rest["HOME"].map(r).to_numpy() - rest["AWAY"].map(r).to_numpy()) / sigma)
    return (pd.Series(p, index=rest["HOME"].to_numpy()).groupby(level=0).sum().reindex(teams).fillna(0)
            + pd.Series(1 - p, index=rest["AWAY"].to_numpy()).groupby(level=0).sum().reindex(teams).fillna(0))


def _season_ratings(df_master, rating_model, season):
    """One season's player ratings: DataFrame by PLAYER_ID with RATING, MINUTES, GP, MPG (raises ValueError with no rows)."""
    import contextlib, io
    from player_ranking import rank_players
    with contextlib.redirect_stdout(io.StringIO()):
        r = rank_players(rating_model, df_master, season, min_min=0, min_gp=0)
    r = r.assign(PLAYER_ID=r["PLAYER_ID"].astype(int), MINUTES=r["MIN"] * r["GP"])
    g = r.groupby("PLAYER_ID")
    out = pd.DataFrame({"RATING": g.apply(lambda t: np.average(t["RATING"], weights=t["MINUTES"].clip(lower=1e-6))),
                        "MINUTES": g["MINUTES"].sum(), "GP": g["GP"].sum()})
    out["MPG"] = out["MINUTES"] / out["GP"].clip(lower=1)
    return out


def player_ratings(df_master, rating_model):
    """Every season's player ratings from player_ranking: {season: DataFrame PLAYER_ID, RATING, MINUTES, MPG}."""
    out = {}
    for s in SEASONS:
        try:
            out[s] = _season_ratings(df_master, rating_model, s)
        except ValueError:
            continue
    return out


def _refresh_current(proj, df_master, season):
    """Replace the fit's snapshot of this season's player ratings with ones from df_master as it is now.

    The fit stores every season's ratings when it is made (up to a week ago), and
    this season's feed the rookie and second-year blends. Needs proj.rating_model
    (load_or_fit_projection attaches it); redone only when this season's minutes change.
    """
    model = getattr(proj, "rating_model", None)
    if model is None or df_master is None or season != CURRENT or proj.ratings is None:
        return
    from player_ranking import _regular_season
    cur = _regular_season(df_master)
    cur = cur[cur["SEASON"] == season]
    key = (len(cur), float((cur["MIN"] * cur["GP"]).sum()), id(model))
    if getattr(proj, "_fresh_key", None) == key:
        return
    try:
        proj.ratings[season] = _season_ratings(df_master, model, season)
    except ValueError:
        return
    proj._fresh_key = key


def _known_rating(pids, season, ratings, current=False, now=None, sophomore_games=None):
    """Each player's rating going into `season`: last season, else the one before, else ROOKIE_RATING.

    With this season's ratings so far (`now`: RATING and GP by PLAYER_ID; with
    current=True, the model's own for this season), a player with no reliable
    past season gets his own rating this season, weighed against ROOKIE_RATING
    by games: after 10 games it is half his own. With sophomore_games, a
    second-year player's (first minutes last season) is blended the same way
    into last season's, which counts like that many games. The backtest passes
    `now` from the box-score stand-in at the freeze point.
    """
    vals = pd.Series(ROOKIE_RATING, index=pd.Index(pids, dtype=int), dtype=float)
    known = pd.Series(False, index=vals.index)
    i = SEASONS.index(season)
    for back in (2, 1):                                   # the nearer season wins
        if i - back >= 0 and SEASONS[i - back] in ratings:
            r = ratings[SEASONS[i - back]]
            r = r[r["MINUTES"] >= RELIABLE_MIN]["RATING"].reindex(vals.index).dropna()
            vals.update(r)
            known[r.index] = True
    if now is None and current:
        now = ratings.get(season)
    if now is None:
        return vals
    now = now.reindex(vals.index)
    has = now["RATING"].notna()
    gp = now["GP"].fillna(0)
    new = ~known & has
    vals[new] = (gp[new] * now.loc[new, "RATING"] + ROOKIE_GAMES * ROOKIE_RATING) / (gp[new] + ROOKIE_GAMES)
    if sophomore_games and i >= 2 and SEASONS[i - 1] in ratings:
        earlier = set().union(*(ratings[s].index[ratings[s]["MINUTES"] > 0] for s in SEASONS[:i - 1] if s in ratings))
        last = ratings[SEASONS[i - 1]]
        rookie_year = vals.index.isin(last.index[last["MINUTES"] > 0]) & ~vals.index.isin(list(earlier))
        soph = known & has & rookie_year
        k = float(sophomore_games)
        vals[soph] = (gp[soph] * now.loc[soph, "RATING"] + k * vals[soph]) / (gp[soph] + k)
    return vals


def _moved_rating(pids, season, ratings, current=False, now=None, sophomore_games=None):
    """_known_rating with veterans' ratings this season blended in too (MOVED_GAMES): for players changing teams."""
    vals = _known_rating(pids, season, ratings, current, now, sophomore_games)
    now = ratings.get(season) if now is None and current else now
    i = SEASONS.index(season)
    if now is None or i < 2:
        return vals
    earlier = set().union(*(ratings[s].index[ratings[s]["MINUTES"] > 0] for s in SEASONS[:i - 1] if s in ratings))
    reliable = set().union(*(ratings[s].index[ratings[s]["MINUTES"] >= RELIABLE_MIN] for s in SEASONS[i - 2:i] if s in ratings))
    now = now.reindex(vals.index)
    vet = vals.index.isin(list(earlier & reliable)) & now["RATING"].notna().to_numpy()
    gp = now["GP"].fillna(0)
    vals[vet] = (gp[vet] * now.loc[vet, "RATING"] + MOVED_GAMES * vals[vet]) / (gp[vet] + MOVED_GAMES)
    return vals


_BOX = {}


def _box_coefs(ratings):
    """Per-36 box stats -> the model's rating, fitted on past full seasons (players with RELIABLE_MIN+), minutes-weighted."""
    from nba_api.stats.endpoints import LeagueDashPlayerStats
    key = tuple(sorted(ratings))
    if key in _BOX:
        return _BOX[key]
    rows = []
    for s in SEASONS[:-1]:
        if s not in ratings:
            continue
        b = cached_fetch(f"player_box_totals_{s}",
                         lambda s=s: LeagueDashPlayerStats(season=s, season_type_all_star="Regular Season",
                                                           per_mode_detailed="Totals", timeout=60).get_data_frames()[0])
        b = b[b["MIN"] >= RELIABLE_MIN]
        x = b[BOX_STATS].div(b["MIN"], axis=0) * 36
        x["Y"] = b["PLAYER_ID"].astype(int).map(ratings[s]["RATING"]).to_numpy()
        x["W"] = np.sqrt(b["MIN"].to_numpy(float))
        rows.append(x.dropna())
    a = pd.concat(rows)
    X = np.c_[np.ones(len(a)), a[BOX_STATS]] * a[["W"]].to_numpy()
    _BOX[key] = np.linalg.lstsq(X, a["Y"] * a["W"], rcond=None)[0]
    return _BOX[key]


def _box_rating(stats, coefs):
    """The box-score stand-in for each player's rating from season totals so far: RATING and GP by PLAYER_ID."""
    s = stats[stats["MIN"] >= BOX_MIN]
    x = s[BOX_STATS].div(s["MIN"], axis=0) * 36
    r = np.c_[np.ones(len(x)), x] @ coefs
    return pd.DataFrame({"RATING": r, "GP": s["GP"].to_numpy(float)}, index=pd.Index(s["PLAYER_ID"].astype(int), name="PLAYER_ID"))


def _availability(pids, season, ratings):
    """Share of games each player is expected to play: his last three seasons, pulled toward the usual rate."""
    i = SEASONS.index(season)
    num = pd.Series(AVAILABILITY_PRIOR * USUAL_AVAILABILITY, index=pd.Index(pids, dtype=int))
    den = pd.Series(AVAILABILITY_PRIOR, index=num.index)
    for back, w in zip((1, 2, 3), AVAILABILITY_SEASONS):
        if i - back < 0 or SEASONS[i - back] not in ratings:
            continue
        r = ratings[SEASONS[i - back]]
        share = (r["GP"] / r["GP"].max()).clip(upper=1).reindex(num.index)
        seen = share.notna()
        num[seen] += w * share[seen]
        den[seen] += w
    return (num / den).clip(0.05, 1.0)


def _asof_minutes(season, day):
    """Each player's minutes for each team up to `day`: PLAYER_ID, TEAM, GP, MINUTES."""
    from nba_api.stats.endpoints import LeagueDashPlayerStats
    df = cached_fetch(f"player_minutes_{season}_to_{day:%Y%m%d}",
                      lambda: LeagueDashPlayerStats(season=season, season_type_all_star="Regular Season", per_mode_detailed="Totals",
                                                    date_to_nullable=day.strftime("%m/%d/%Y"), timeout=60).get_data_frames()[0])
    time.sleep(0.5)
    out = pd.DataFrame({"PLAYER_ID": df["PLAYER_ID"].astype(int), "TEAM": df["TEAM_ABBREVIATION"],
                        "GP": df["GP"], "MINUTES": df["MIN"].astype(float)})
    out.attrs["stats"] = df                                          # the box score so far, for _box_rating
    return out


def _roster_raw(minutes, season, ratings, teams, current=False, now=None, sophomore_games=None, over=None):
    """Minutes-weighted player rating x 5 per team: roughly points per game better than average. over: {player id: rating} to use instead."""
    m = minutes[minutes["MINUTES"] > 0].copy()
    m["R"] = _known_rating(m["PLAYER_ID"].to_numpy(), season, ratings, current, now, sophomore_games).to_numpy()
    if over:
        m["R"] = m["PLAYER_ID"].map(over).fillna(m["R"])
    s = (m["R"] * m["MINUTES"]).groupby(m["TEAM"]).sum() / m.groupby("TEAM")["MINUTES"].sum() * 5
    return s.reindex(teams)


def _centered(s):
    return (s - s.mean()).fillna(0.0)


def _simulate(rest, r, home, sigma, sd, teams, wins_now, sims=SIMS, seed=0, unscheduled=None, adj=None, return_draws=False):
    """Final wins for every team in every simulated season: a sims x teams array.

    unscheduled: games per team not on the schedule yet (the NBA Cup's last two
    are set in December), played against an average opponent on a neutral floor.
    adj: (home_adj, away_adj, end_adj) lineup changes in points, per remaining
    game for each side, and per team for the unscheduled games.
    """
    rng = np.random.default_rng(seed)
    idx = {t: i for i, t in enumerate(teams)}
    h, a = rest["HOME"].map(idx).to_numpy(), rest["AWAY"].map(idx).to_numpy()
    draws = r.to_numpy()[None, :] + rng.standard_normal((sims, len(teams))) * sd.to_numpy()[None, :]
    ha, aa, end = (np.zeros(len(rest)), np.zeros(len(rest)), np.zeros(len(teams))) if adj is None else adj
    p = norm.cdf((home + draws[:, h] + ha[None, :] - draws[:, a] - aa[None, :]) / sigma)
    home_won = rng.random(p.shape) < p
    wins = np.tile(wins_now.to_numpy(float), (sims, 1))
    np.add.at(wins.T, h, home_won.T)
    np.add.at(wins.T, a, ~home_won.T)
    if unscheduled is not None and np.any(unscheduled > 0):
        wins += rng.binomial(np.asarray(unscheduled, int)[None, :].repeat(sims, 0), norm.cdf((draws + end[None, :]) / sigma))
    return (wins, draws) if return_draws else wins


@dataclass
class Projection:
    prior_games: float
    carry: float
    sigma: float                   # spread of real game margins around the rating difference
    sd_scale: float                # how much wider than sampling error the ratings' uncertainty is, fitted for 80% ranges
    final: dict = field(repr=False)            # each past season's full-season ratings, for priors
    check: pd.DataFrame = field(default=None, repr=False)
    roster_weight: float = 0.0     # points of team margin per point of roster strength; 0 when players are left out
    ratings: dict = field(default=None, repr=False)   # player_ratings(), when players are used
    sophomore_games: float = None  # second-year players' blend (see SOPHOMORE_GAMES); None = off
    blend_errors: dict = field(default=None, repr=False)   # the fit's error with each blend setting
    luck_weight: float = 0.0       # share of wins above rating so far kept going forward (_luck), fitted; 0 = margins only
    luck_errors: dict = field(default=None, repr=False)    # the fit's error with each LUCK_WEIGHTS setting


def fit_projection(df_master=None, rating_model=None, verbose=True, cutoff_now=None):
    """Fit the prior (roster and/or last season) and how hard to pull toward it on past seasons; test at today's point.

    With df_master and rating_model the prior uses the roster (player_ratings);
    without them it is last season's team rating only. check has both, so the
    roster's value is measured, not assumed.
    """
    ratings = player_ratings(df_master, rating_model) if df_master is not None else None
    games = {s: load_games(s) for s in SEASONS[:-1]}
    final, resid = {}, []
    for s, g in games.items():
        teams = sorted(set(g["HOME"]) | set(g["AWAY"]))
        r, h, _ = _ratings(g, teams, prior_games=0.5)
        final[s] = r
        resid.append(g["MARGIN"] - (h + g["HOME"].map(r) - g["AWAY"].map(r)))
    sigma = float(pd.concat(resid).std())

    roster = {}
    coefs = _box_coefs(ratings) if ratings is not None else None

    def strength(s, per_team, teams, soph="old"):
        """soph: "old" = last season's ratings only (rookies at ROOKIE_RATING); None = rookies blended
        with their box-score rating so far; a number = second-year players blended too, at that many games."""
        if ratings is None:
            return np.zeros(len(teams))
        if (s, per_team, soph) not in roster:
            day = _cut(games[s], per_team)[2]
            mins = _asof_minutes(s, day)
            now = None if soph == "old" else _box_rating(mins.attrs["stats"], coefs)
            k = None if soph == "old" else soph
            roster[(s, per_team, soph)] = _centered(_roster_raw(mins, s, ratings, teams, now=now, sophomore_games=k)).to_numpy()
        return roster[(s, per_team, soph)]

    def frozen(s, per_team, prior_games, carry, weight=0.0, soph="old", luck=0.0):
        g = games[s]
        teams = sorted(final[s].index)
        prior = final[SEASONS[SEASONS.index(s) - 1]].reindex(teams).fillna(0).to_numpy() * carry
        if weight:
            prior = prior + weight * strength(s, per_team, teams, soph)
        played, rest, _ = _cut(g, per_team)
        r, h, n = _ratings(played, teams, prior, prior_games)
        if luck:
            r = r + luck * _luck(played, r, h, sigma, teams)
        wins_now, gp = _record(played, teams)
        exp = wins_now + _expected_wins(rest, r, h, sigma, teams)
        actual, total = _record(g, teams)
        return played, rest, r, h, n, wins_now, gp, exp, actual, total, teams, prior

    test_seasons = SEASONS[1:-1]

    def error(pg, c, w, soph="old", luck=0.0):
        e = []
        for s in test_seasons:
            for cut in CUTOFFS:
                *_, exp, actual, total, teams, _ = frozen(s, cut, pg, c, w, soph, luck)
                e.append((((exp - actual) / total * 82) ** 2).mean())
        return float(np.mean(e))

    def search(carries, weights, soph="old"):
        best, err = None, np.inf
        for pg in PRIOR_GAMES:
            for c in carries:
                for w in weights:
                    e = error(pg, c, w, soph)
                    if e < err:
                        err, best = e, (pg, c, w)
        return best, err

    plain, _ = search(CARRY, (0.0,))
    soph, blends = "old", {}
    if ratings is not None:
        old, old_err = search(CARRY_WITH_ROSTER, ROSTER_WEIGHT)
        blends = {k: error(*old, k) for k in SOPHOMORE_GAMES}           # at the old fit's settings, then refit at the best
        k = min(blends, key=blends.get)
        (pg, c, w), new_err = search(CARRY_WITH_ROSTER, ROSTER_WEIGHT, k)
        if new_err < old_err:
            soph = k
        else:
            pg, c, w = old
    else:
        pg, c, w = plain

    # close-game luck: how much of a team's record above its rating to keep, at the settings above
    lucks = {k: error(pg, c, w, soph, k) for k in LUCK_WEIGHTS}
    luck = min(lucks, key=lucks.get)

    now = cutoff_now or int(np.median(_record(load_games(CURRENT), sorted(final[SEASONS[-2]].index))[1]))
    frozen_now = {s: frozen(s, now, pg, c, w, soph, luck) for s in test_seasons}
    noluck_now = {s: frozen(s, now, pg, c, w, soph) for s in test_seasons} if luck else None
    plain_now = {s: frozen(s, now, *plain) for s in test_seasons} if ratings is not None else None
    old_now = {s: frozen(s, now, *old) for s in test_seasons} if ratings is not None else None

    def coverage(scale):
        inside = []
        for s, (played, rest, r, h, n, wins_now, gp, exp, actual, total, teams, prior) in frozen_now.items():
            sd = pd.Series(scale * sigma / np.sqrt(n + pg), index=teams)
            sim = _simulate(rest, r, h, sigma, sd, teams, wins_now, sims=2000, seed=1)
            inside.append(((actual >= np.percentile(sim, 10, axis=0)) & (actual <= np.percentile(sim, 90, axis=0))).to_numpy())
        return float(np.concatenate(inside).mean())
    cover = {k: coverage(k) for k in SD_SCALES}
    scale = min(cover, key=lambda k: abs(cover[k] - 0.8))

    rows = []
    for s in test_seasons:
        played, rest, r, h, n, wins_now, gp, exp, actual, total, teams, prior = frozen_now[s]
        sd = scale * sigma / np.sqrt(n + pg)
        sim = _simulate(rest, r, h, sigma, pd.Series(sd, index=teams), teams, wins_now, sims=2000, seed=1)
        lo, hi = np.percentile(sim, 10, axis=0), np.percentile(sim, 90, axis=0)
        pace = wins_now / gp.replace(0, np.nan) * total
        diff = played.groupby("HOME")["MARGIN"].sum().add(-played.groupby("AWAY")["MARGIN"].sum(), fill_value=0).reindex(teams) / gp
        pyth = wins_now + norm.cdf(diff / sigma) * (total - gp)                  # point differential, no schedule
        last = final[SEASONS[SEASONS.index(s) - 1]].reindex(teams).fillna(0)
        last_wins = norm.cdf(last / sigma) * total                               # last season's level
        per82 = SEASON_GAMES / total
        methods = [("MODEL", exp), ("PACE", pace), ("POINT_DIFF", pyth), ("LAST_SEASON", last_wins)]
        if noluck_now is not None:
            methods.append(("MODEL_NO_LUCK", noluck_now[s][7]))
        if plain_now is not None:
            methods.append(("MODEL_NO_PLAYERS", plain_now[s][7]))
            methods.append(("MODEL_LAST_SEASON_RATINGS", old_now[s][7]))     # no in-season blend for rookies or second-years
        for name, guess in methods:
            rows.append({"SEASON": s, "METHOD": name, "MAE_WINS": float(((guess - actual).abs() * per82).mean())})
        rows.append({"SEASON": s, "METHOD": "IN_80_RANGE", "MAE_WINS": float(((actual >= lo) & (actual <= hi)).mean())})
    check = pd.DataFrame(rows).pivot(index="SEASON", columns="METHOD", values="MAE_WINS")
    if verbose:
        print(f"\nSeason projection: prior counts like {pg} games, carry-over {c:.1f} of last season, "
              f"roster weight {w:g}, game spread {sigma:.1f} pts")
        print(f"Past seasons frozen {now} games in, average miss on final wins (per 82 games):")
        m = check.drop(columns="IN_80_RANGE").mean()
        print("  " + ", ".join(f"{k.lower().replace('_', ' ')} {v:.1f}" for k, v in m.sort_values().items()))
        print(f"  share of teams finishing inside the 80% range: {check['IN_80_RANGE'].mean():.0%} "
              f"(rating uncertainty widened {scale:g}x; at 1x it was {cover[1.0]:.0%})")
        if blends:
            print("  in-season blend, error at all freeze points (RMSE wins per 82): last season's ratings only "
                  f"{np.sqrt(old_err):.2f}; rookies blended {np.sqrt(blends[None]):.2f}; second-years too, last season counting as "
                  + ", ".join(f"{k} games {np.sqrt(v):.2f}" for k, v in blends.items() if k) +
                  f" -> using {'second-years at ' + str(soph) + ' games' if soph not in ('old', None) else 'rookies only' if soph is None else 'neither'}")
        print("  close-game luck kept (RMSE wins per 82, all freeze points): "
              + ", ".join(f"{k:g} {np.sqrt(v):.2f}" for k, v in lucks.items()) + f" -> keeping {luck:g}")
    return Projection(pg, c, sigma, scale, final, check, w, ratings,
                      sophomore_games=soph if soph != "old" else None, blend_errors=blends, luck_weight=luck, luck_errors=lucks)


def _allocate(wanted, bump=None, rank=None):
    """Minutes per game for each player, summing to TEAM_MINUTES, from the minutes each would normally play.

    Bench first, as coaches do: with too many minutes (someone added or back), the minutes a player has been getting
    above his usual role (`bump`: more than last season, filling in for someone) go first, then the deepest bench's; with too few (someone out), the bench
    (players STARTERS+1 and down, most-used first) picks them up, up to MAX_MPG,
    then anyone left with room.
    """
    m = np.asarray(wanted, float).copy()
    order = np.argsort(-(m if rank is None else np.asarray(rank, float)))   # biggest role first (rank: when he plays)
    excess = m.sum() - TEAM_MINUTES
    if excess > 0 and bump is not None:
        b = np.minimum(np.asarray(bump, float).clip(min=0), m)
        if b.sum() > 0:
            cut = b * min(excess / b.sum(), 1.0)
            m -= cut
            excess -= cut.sum()
    if excess > 0:
        for i in order[::-1]:                                   # deepest bench gives up minutes first
            cut = min(m[i], excess)
            m[i] -= cut
            excess -= cut
            if excess <= 1e-9:
                break
    elif excess < 0:
        need = -excess
        for group in (order[STARTERS:], order[:STARTERS]):      # the bench picks them up, then the starters
            for i in group:
                add = min(MAX_MPG - m[i], need) if m[i] < MAX_MPG else 0.0
                m[i] += add
                need -= add
                if need <= 1e-9:
                    return m
        if need > 1e-9:                                         # not enough players under the cap: spread the rest
            m += need * m / m.sum()
    return m


def _position_groups(df_master, names):
    """G, F or C for each name: Basketball-Reference's position, else the NBA's (first listed), else F."""
    d = df_master.reset_index() if "PLAYER_NAME" not in df_master.columns else df_master
    d = d.sort_values("SEASON").drop_duplicates("PLAYER_NAME", keep="last").set_index("PLAYER_NAME")
    bbr = d["BBR_POS"].astype(str).str.split("-").str[0].map(POSITION_GROUP) if "BBR_POS" in d else pd.Series(dtype=object)
    nba = d["PLAYER_POSITION"].astype(str).str[0].where(lambda x: x.isin(["G", "F", "C"])) if "PLAYER_POSITION" in d else pd.Series(dtype=object)
    pos = bbr.fillna(nba) if len(bbr) else nba
    return pd.Series(names).map(pos).fillna("F").to_numpy()


def _by_position(m, wanted, pos, target, rank=None):
    """Move minutes between position groups so each gets POSITION_WEIGHT of the way back to its usual total (`target`). A
    group short of minutes takes them, spread over its players in proportion to their minutes (up to MAX_MPG); they come from the
    groups with too many: first whatever was handed out above what a player would play, then the deepest bench. The total
    is unchanged."""
    m = m.copy()
    wanted = np.asarray(wanted, float)
    rank = wanted if rank is None else np.asarray(rank, float)
    top = set(np.argsort(-rank)[:STARTERS])
    gap = {g: POSITION_WEIGHT * (target.get(g, 0.0) - m[pos == g].sum()) for g in ("G", "F", "C")}
    added = 0.0
    for g in ("G", "F", "C"):
        need = gap[g]
        for tier in ([i for i in range(len(m)) if pos[i] == g],):
            while need > 1e-9:
                room = [i for i in tier if m[i] < MAX_MPG - 1e-9]
                if not room:
                    break
                w = np.array([max(m[i], 1.0) for i in room])
                give = need * w / w.sum()
                for i, x in zip(room, give):
                    x = min(x, MAX_MPG - m[i])
                    m[i] += x
                    need -= x
                    added += x
    for g in ("G", "F", "C"):
        spare = min(-gap[g], added) if gap[g] < 0 else 0.0
        idx = [i for i in np.argsort(-rank) if pos[i] == g]
        for i in sorted([i for i in idx if m[i] > wanted[i] + 1e-9], key=lambda i: -(m[i] - wanted[i])):
            cut = min(m[i] - wanted[i], spare)
            m[i] -= cut
            spare -= cut
            added -= cut
        for i in idx[::-1]:                                     # then the deepest bench
            if spare <= 1e-9:
                break
            cut = min(m[i], spare)
            m[i] -= cut
            spare -= cut
            added -= cut
    return m


def _returning(df_master, proj, season, rest, absences=None):
    """RETURNING as roster rows: TEAM, NAME, R, MPG (per team game), AVAIL and OUT (his team's games before the date, or `absences`)."""
    from player_ranking import _regular_season
    cols = ["TEAM", "NAME", "R", "MPG", "AVAIL", "OUT"]
    if season != CURRENT or not RETURNING:
        return pd.DataFrame(columns=cols)
    d = _regular_season(df_master)
    played = set(d.loc[d["SEASON"] == season, "PLAYER_NAME"])
    rows = []
    for name, (team, date, *more) in RETURNING.items():
        past = d[(d["PLAYER_NAME"] == name) & (d["SEASON"] < season)]
        if name in played:
            continue
        if past.empty:
            print(f"⚠️ RETURNING: no past season for {name!r}; left out")
            continue
        pid = [int(past["PLAYER_ID"].iloc[0])]
        avail = float(_availability(pid, season, proj.ratings).iloc[0])
        last = past.sort_values(["SEASON", "GP"]).iloc[-1]
        mpg = more[0] if more and more[0] else float(last["MIN"])
        rating = more[1] if len(more) > 1 and more[1] is not None else float(_known_rating(pid, season, proj.ratings, current=True, sophomore_games=proj.sophomore_games).iloc[0])
        out = int((((rest["HOME"] == team) | (rest["AWAY"] == team)) & (rest["DATE"] < pd.Timestamp(date))).sum())
        out = (absences or {}).get(name, out)
        rows.append((team, name, rating, mpg * avail, avail, out))
    return pd.DataFrame(rows, columns=cols)


def _lineup_adjustments(rest, teams, df_master, proj, season, absences, now_raw, team_gp, moves=None):
    """Per remaining game, each side's change in strength from who is available, against the lineup so far.

    Minutes are then fitted to TEAM_MINUTES bench first (_allocate): a player
    who is out hands his minutes to the bench, a player added takes them from
    the deepest bench, rather than everyone's minutes moving in proportion.
    With POSITIONS, minutes are then moved between guards, forwards and centers
    so each group plays what it usually does for that team (_by_position).
    A rotation player's share going forward (ROTATION_MPG+ when he plays) is
    his minutes per game x his expected availability (_availability: his last
    three seasons' games played, pulled toward the usual rate), so a player who
    often misses games counts for less and his minutes go to teammates. Bench
    players keep the minutes per team game they have actually been getting
    (their games missed are mostly the coach's choice). Players in `absences` are
    out for that many of their team's next games.
    """
    from player_ranking import _regular_season
    cur = _regular_season(df_master)
    cur = cur[cur["SEASON"] == season].sort_values("GP").drop_duplicates("PLAYER_ID", keep="last")   # his main team
    pids = cur["PLAYER_ID"].astype(int).to_numpy()
    rating = _known_rating(pids, season, proj.ratings, current=True, sophomore_games=proj.sophomore_games).to_numpy()
    moved = _moved_rating(pids, season, proj.ratings, current=True, sophomore_games=proj.sophomore_games).to_numpy()
    rating = np.where(cur["PLAYER_NAME"].isin(list(moves or {})), moved, rating)     # changing teams: this season counts too
    last = proj.ratings.get(SEASONS[SEASONS.index(season) - 1], pd.DataFrame(columns=["MPG"]))["MPG"]
    mpg = np.where(cur["GP"].to_numpy() >= SETTLED_GP, cur["MIN"].to_numpy(float),
                   pd.Series(pids).map(last).fillna(pd.Series(cur["MIN"].to_numpy(float))).to_numpy())
    avail = _availability(pids, season, proj.ratings).to_numpy()
    tgp = cur["TEAM_ABBREVIATION"].map(team_gp).clip(lower=1).to_numpy(float)
    so_far = cur["MIN"].to_numpy(float) * cur["GP"].to_numpy(float) / tgp           # minutes per team game so far
    share = np.where(mpg >= ROTATION_MPG, mpg * avail, so_far)
    # minutes above last season's role: filling in for someone hurt, given back first when the rotation is full again
    before = pd.Series(pids).map(last).to_numpy(float)
    role = cur["PLAYER_NAME"].map(ROLES).to_numpy(float)
    if not AUTO_ROLES:
        before = role
    before = np.where(np.isnan(role), before, role)
    bump = np.where((cur["GP"].to_numpy() >= SETTLED_GP) & ~np.isnan(before), np.clip(mpg - before, 0, None) * avail, 0.0)
    team_now = cur["PLAYER_NAME"].map(moves or {}).fillna(cur["TEAM_ABBREVIATION"]).to_numpy()   # trades: who plays where from now on
    roster = pd.DataFrame({"TEAM": team_now, "NAME": cur["PLAYER_NAME"].to_numpy(),
                           "R": rating, "R_MOVED": moved, "MPG": share, "BUMP": np.minimum(bump, share), "AVAIL": avail, "OUT": cur["PLAYER_NAME"].map(absences or {}).fillna(0).to_numpy()})
    roster["HOME_TEAM"] = cur["TEAM_ABBREVIATION"].to_numpy()          # before any trade: whose usual mix he is part of
    back = _returning(df_master, proj, season, rest, absences)
    if len(back):
        back["HOME_TEAM"] = back["TEAM"]
        back["BUMP"] = 0.0
        back["R_MOVED"] = back["R"]
        back["TEAM"] = back["NAME"].map(moves or {}).fillna(back["TEAM"])
        roster = pd.concat([roster, back], ignore_index=True)
    roster["POS"] = _position_groups(df_master, roster["NAME"])
    target = {}                                                        # each team's usual minutes by group, everyone healthy
    if POSITIONS:
        for team, t in roster.groupby("HOME_TEAM"):
            rk = (t["MPG"] / t["AVAIL"].clip(lower=0.05)).to_numpy(float)
            m0 = _allocate(t["MPG"].to_numpy(float), t["BUMP"].to_numpy(float), rk)
            target[team] = {g: float(m0[t["POS"].to_numpy() == g].sum()) for g in ("G", "F", "C")}
    long = pd.concat([pd.DataFrame({"G": np.arange(len(rest)), "T": rest["HOME"].to_numpy(), "SIDE": "H", "DATE": rest["DATE"].to_numpy()}),
                      pd.DataFrame({"G": np.arange(len(rest)), "T": rest["AWAY"].to_numpy(), "SIDE": "A", "DATE": rest["DATE"].to_numpy()})])
    long = long.sort_values(["DATE", "G"])
    long["J"] = long.groupby("T").cumcount()                       # 0 = his team's next game

    _LAST.update(roster=roster, target=target)

    def strength(team, j):
        t = roster[(roster["TEAM"] == team) & (roster["OUT"] <= j)]
        if not len(t):
            return np.nan
        rk = (t["MPG"] / t["AVAIL"].clip(lower=0.05)).to_numpy(float)
        m = _allocate(t["MPG"].to_numpy(float), t["BUMP"].to_numpy(float), rk)
        if POSITIONS and team in target:
            m = _by_position(m, t["MPG"].to_numpy(float), t["POS"].to_numpy(), target[team], rk)
        return float((t["R"].to_numpy() * m).sum() / m.sum() * 5)

    cache = {}
    vals = []
    for t, j in zip(long["T"], long["J"]):
        k = (t, min(j, int(roster.loc[roster["TEAM"] == t, "OUT"].max() or 0)))
        if k not in cache:
            cache[k] = strength(*k)
        vals.append(cache[k])
    long["ADJ"] = proj.roster_weight * (np.array(vals) - long["T"].map(now_raw).to_numpy())
    long["ADJ"] = long["ADJ"].fillna(0.0)
    ha = long[long["SIDE"] == "H"].set_index("G")["ADJ"].reindex(range(len(rest))).fillna(0).to_numpy()
    aa = long[long["SIDE"] == "A"].set_index("G")["ADJ"].reindex(range(len(rest))).fillna(0).to_numpy()
    healthy = pd.Series({t: strength(t, 10**6) for t in teams})
    end = (proj.roster_weight * (healthy - now_raw.reindex(teams))).fillna(0.0).to_numpy()
    avg = long.groupby("T")["ADJ"].mean().reindex(teams).fillna(0.0)
    return (ha, aa, end), avg


_LAST = {}


def rotation(proj, df_master, team, absences=None, moves=None, healthy=True, season=CURRENT):
    """The minutes per game the projection gives a team's players: everyone healthy (healthy=True) or as of its next game.
    WANTED is his usual share going in (minutes x availability), BUMP the part of it above last season's role, AVAIL
    the share of games he's expected to play (WANTED / AVAIL: his minutes on nights he plays)."""
    _outlook(proj, df_master, season, absences, moves)
    roster, target = _LAST["roster"], _LAST["target"]
    t = roster[(roster["TEAM"] == team) & ((roster["OUT"] <= 0) | healthy)].copy()
    rk = (t["MPG"] / t["AVAIL"].clip(lower=0.05)).to_numpy(float)
    m = _allocate(t["MPG"].to_numpy(float), t["BUMP"].to_numpy(float), rk)
    if POSITIONS and team in target:
        m = _by_position(m, t["MPG"].to_numpy(float), t["POS"].to_numpy(), target[team], rk)
    t["PROJ_MPG"] = m
    return t[["NAME", "POS", "R", "MPG", "BUMP", "PROJ_MPG", "AVAIL"]].rename(columns={"MPG": "WANTED"}).sort_values("PROJ_MPG", ascending=False).round(
        {"R": 1, "WANTED": 1, "BUMP": 1, "PROJ_MPG": 1, "AVAIL": 3})


def rotations(proj, df_master, absences=None, season=CURRENT):
    """Every team's healthy rotation at once (as rotation(), healthy=True): TEAM, NAME, POS, R, WANTED, BUMP, PROJ_MPG,
    AVAIL."""
    _outlook(proj, df_master, season, absences, None)
    roster, target = _LAST["roster"], _LAST["target"]
    out = []
    for team in roster["TEAM"].unique():
        t = roster[roster["TEAM"] == team].copy()
        rk = (t["MPG"] / t["AVAIL"].clip(lower=0.05)).to_numpy(float)
        m = _allocate(t["MPG"].to_numpy(float), t["BUMP"].to_numpy(float), rk)
        if POSITIONS and team in target:
            m = _by_position(m, t["MPG"].to_numpy(float), t["POS"].to_numpy(), target[team], rk)
        t["PROJ_MPG"] = m
        out.append(t[["TEAM", "NAME", "POS", "R", "MPG", "BUMP", "PROJ_MPG", "AVAIL"]].rename(columns={"MPG": "WANTED"}))
    return pd.concat(out, ignore_index=True)


def _outlook(proj, df_master, season, absences, moves=None):
    """Games played, games left, teams, ratings, home court, games behind each rating, and lineup adjustments per game left."""
    moves = {**KNOWN_MOVES, **(moves or {})} if season == CURRENT else moves
    played = load_games(season)
    teams = sorted(proj.final[SEASONS[-2]].index)
    prior = proj.final[SEASONS[-2]].reindex(teams).fillna(0).to_numpy() * proj.carry
    use_players = proj.roster_weight > 0 and df_master is not None
    if use_players:
        _refresh_current(proj, df_master, season)
    if use_players:
        from player_ranking import _regular_season
        cur = _regular_season(df_master)
        cur = cur[cur["SEASON"] == season]
        minutes = pd.DataFrame({"PLAYER_ID": cur["PLAYER_ID"].astype(int).to_numpy(), "TEAM": cur["TEAM_ABBREVIATION"].to_numpy(),
                                "GP": cur["GP"].to_numpy(), "MINUTES": (cur["MIN"] * cur["GP"]).astype(float).to_numpy()})
        now_raw = _roster_raw(minutes, season, proj.ratings, teams, current=True, sophomore_games=proj.sophomore_games)
        prior = prior + proj.roster_weight * _centered(now_raw).to_numpy()
    r, h, n = _ratings(played, teams, prior, proj.prior_games)
    if getattr(proj, "luck_weight", 0.0):
        r = r + proj.luck_weight * _luck(played, r, h, proj.sigma, teams)
    _, gp = _record(played, teams)
    rest = _remaining_schedule(season)
    adj, lineup = (None, pd.Series(0.0, index=teams))
    if use_players:
        # what a player who moves took with him is measured at the same rating he arrives with (the prior above keeps last season's)
        gone = cur.loc[cur["PLAYER_NAME"].isin(list(moves or {})), "PLAYER_ID"].astype(int).unique()
        over = _moved_rating(gone, season, proj.ratings, current=True, sophomore_games=proj.sophomore_games).to_dict() if len(gone) else None
        base = _roster_raw(minutes, season, proj.ratings, teams, current=True, sophomore_games=proj.sophomore_games, over=over)
        adj, lineup = _lineup_adjustments(rest, teams, df_master, proj, season, absences, base, gp, moves)
    return played, rest, teams, r, h, n, adj, lineup


def _series(hi, lo, strength, home, sigma, rng, games=7):
    """Best-of-`games` series, `hi` (the better seed) at home in games 1, 2, 5, 7: True where hi wins. Arrays of team indexes."""
    pattern = [1, 1, 0, 0, 1, 0, 1][:games]
    need = games // 2 + 1
    gap = (strength[np.arange(len(hi)), hi] - strength[np.arange(len(hi)), lo]) if strength.ndim == 2 else strength[hi] - strength[lo]
    p_home, p_away = norm.cdf((home + gap) / sigma), norm.cdf((gap - home) / sigma)
    w = np.zeros(len(hi)); l = np.zeros(len(hi))
    for at_home in pattern:
        live = (w < need) & (l < need)
        win = rng.random(len(hi)) < (p_home if at_home else p_away)
        w += live & win
        l += live & ~win
    return w >= need


def project_season(proj, df_master=None, season=CURRENT, sims=SIMS, absences=None, return_sims=False, moves=None):
    """This season: wins so far, expected final wins, an 80% range, and the chance of the top 6 / top 10 in the conference.

    PLAYOFFS adds the play-in: seeds 7-10 play it out (7 hosts 8, 9 hosts 10, the
    7/8 loser hosts the 9/10 winner), each game won by rating and home court.
    WIN_R1: the chance of winning a first-round series, best of seven with the better seed at home in games 1, 2, 5
    and 7, every game won by the end-of-season ratings (injured players back) and home court; each simulated season
    plays its playoffs at the strengths its regular season was drawn with, so a rating's uncertainty carries into the
    playoffs (without it the favorites' title odds came out far too high). Untested against past
    playoffs, and regular-season ratings: stars' heavier playoff minutes aren't in it, which undersells top-heavy teams.
    WIN_R2 / WIN_CONF / TITLE: the rest of the bracket played the same way (reach the conference finals, win the
    conference, win the title; the Finals' home court goes to the better record). SEED_1: the conference's 1 seed.
    WORST: the league's worst record (ties broken at random). Same caveats, more so with each round.

    With df_master (and a proj fitted with players), the prior uses the roster
    and `absences` ({player name: games still to miss}, e.g. KNOWN_ABSENCES)
    adjusts each remaining game. LINEUP_ADJ is the average adjustment over the
    remaining games, in points: negative for a team with players out or prone
    to missing games, positive for one getting players back.
    moves: {player name: new team} to try a trade: he plays for the new team in
    every remaining game (the games already played stay where they were), at a
    rating with this season blended in (MOVED_GAMES).
    """
    played, rest, teams, r, h, n, adj, lineup = _outlook(proj, df_master, season, absences, moves)
    wins_now, gp = _record(played, teams)
    sd = pd.Series(proj.sd_scale * proj.sigma / np.sqrt(n + proj.prior_games), index=teams)
    scheduled = gp + rest["HOME"].value_counts().add(rest["AWAY"].value_counts(), fill_value=0).reindex(teams).fillna(0)
    unscheduled = (SEASON_GAMES - scheduled).clip(lower=0)
    sim, draws = _simulate(rest, r, h, proj.sigma, sd, teams, wins_now, sims=sims, unscheduled=unscheduled.to_numpy(), adj=adj,
                           return_draws=True)
    conf = np.array(["East" if t in EAST else "West" for t in teams])
    seed = np.zeros_like(sim)
    playoffs = np.zeros_like(sim, dtype=bool)
    round1 = np.zeros_like(sim, dtype=bool)
    round2, conf_win, title = (np.zeros_like(sim, dtype=bool) for _ in range(3))
    rng = np.random.default_rng(3)
    series_rng = np.random.default_rng(5)          # its own stream: adding the series leaves PLAYOFFS as it was
    later_rng = np.random.default_rng(7)           # and the later rounds' own, so WIN_R1 stays as it was
    noise = rng.random(sim.shape) * 1e-3                                       # random tie-breaks
    # each simulated season's own team strengths (the ones its regular season was played with), at the end-of-season
    # lineup: a team that was better than its rating in that season is better in its playoffs too
    strength = draws + (adj[2] if adj is not None else 0.0)[None, :] if adj is not None else draws
    rows = np.arange(len(sim))
    champs = {}
    for cf in ("East", "West"):
        cols = np.flatnonzero(conf == cf)
        order = np.argsort(-(sim[:, cols] + noise[:, cols]), axis=1)
        ranks = np.empty_like(order)
        np.put_along_axis(ranks, order, np.arange(1, len(cols) + 1)[None, :].repeat(len(sim), 0), axis=1)
        seed[:, cols] = ranks
        # play-in: 7 hosts 8 (winner is the 7 seed); 9 hosts 10; 7/8 loser hosts 9/10 winner for the 8 seed
        s7, s8, s9, s10 = (cols[order[:, k]] for k in (6, 7, 8, 9))
        game = lambda home, away: rng.random(len(sim)) < norm.cdf((h + strength[rows, home] - strength[rows, away]) / proj.sigma)
        w1 = game(s7, s8)
        win1, lose1 = np.where(w1, s7, s8), np.where(w1, s8, s7)
        w2 = np.where(game(s9, s10), s9, s10)
        win3 = np.where(game(lose1, w2), lose1, w2)
        playoffs[:, cols] = seed[:, cols] <= 6
        playoffs[rows, win1] = True
        playoffs[rows, win3] = True
        # first round: 1 v 8, 2 v 7, 3 v 6, 4 v 5, the play-in winners as 7 and 8
        bracket = cols[order[:, :8]].copy()
        bracket[:, 6], bracket[:, 7] = win1, win3
        slots = []
        for k in range(4):
            hi, lo = bracket[:, k], bracket[:, 7 - k]
            won = _series(hi, lo, strength, h, proj.sigma, series_rng)
            round1[rows, np.where(won, hi, lo)] = True
            slots.append((np.where(won, hi, lo), np.where(won, k + 1, 8 - k)))
        # then 1/8 v 4/5 and 2/7 v 3/6, and the conference final, the better seed at home
        def play(a, b):
            (ta, sa), (tb, sb) = a, b
            a_hi = sa < sb
            hi, lo = np.where(a_hi, ta, tb), np.where(a_hi, tb, ta)
            won = _series(hi, lo, strength, h, proj.sigma, later_rng)
            return np.where(won, hi, lo), np.where(won, np.minimum(sa, sb), np.maximum(sa, sb))
        semis = [play(slots[0], slots[3]), play(slots[1], slots[2])]
        for t_, _ in semis:
            round2[rows, t_] = True
        champs[cf] = play(*semis)[0]
        conf_win[rows, champs[cf]] = True
    # the Finals: the better record at home
    e, w = champs["East"], champs["West"]
    e_home = (sim[rows, e] + noise[rows, e]) >= (sim[rows, w] + noise[rows, w])
    hi, lo = np.where(e_home, e, w), np.where(e_home, w, e)
    won = _series(hi, lo, strength, h, proj.sigma, later_rng)
    title[rows, np.where(won, hi, lo)] = True
    worst = np.argmin(sim + noise, axis=1)
    out = pd.DataFrame({
        "TEAM": teams, "CONF": conf, "W": wins_now.astype(int).to_numpy(), "L": (gp - wins_now).astype(int).to_numpy(),
        "RATING": r.round(1).to_numpy(), "LINEUP_ADJ": lineup.round(1).to_numpy(), "PROJ_W": sim.mean(axis=0).round(1),
        "LOW_80": np.percentile(sim, 10, axis=0).round(0).astype(int), "HIGH_80": np.percentile(sim, 90, axis=0).round(0).astype(int),
        "UNSCHEDULED": unscheduled.astype(int).to_numpy(), "TOP_6": (seed <= 6).mean(axis=0).round(2), "TOP_10": (seed <= 10).mean(axis=0).round(2),
        "PLAYOFFS": playoffs.mean(axis=0).round(2), "WIN_R1": round1.mean(axis=0).round(2),
        "WIN_R2": round2.mean(axis=0).round(3), "WIN_CONF": conf_win.mean(axis=0).round(3), "TITLE": title.mean(axis=0).round(3),
        "SEED_1": (seed == 1).mean(axis=0).round(3), "WORST": np.bincount(worst, minlength=len(teams)) / len(sim),
    })
    out = out.sort_values(["CONF", "PROJ_W"], ascending=[True, False]).reset_index(drop=True)
    out.attrs.update(season=season, home_court=round(h, 2), remaining=len(rest))
    if moves is None:                   # every simulated season, for Ask's "what would it take" (team/team_paths.py)
        _LAST["season_sims"] = {"teams": list(teams), "conf": conf, "wins": sim, "seed": seed, "playoffs": playoffs,
                                "title": title, "strength": strength, "rating": r.to_numpy(), "wins_now": wins_now.to_numpy(),
                                "gp": gp.to_numpy()}
    if return_sims:                     # every simulated season, for draft-pick odds: final wins and who made the playoffs
        return out, {"teams": list(teams), "wins": sim, "playoffs": playoffs}
    return out


ALLSTAR_VOTE_GAMES = {"2020-21": 30}           # games per team when coaches picked reserves; 47 (late January) otherwise


def vote_standings(season=CURRENT, proj=None, df_master=None, absences=None, sims=4000):
    """Conference rank at the All-Star vote: every simulated season's ranks (sims x teams) and the teams.

    The standings that count are the ones on the day the coaches vote, when the
    median team has played about 47 games. After that day they are the real
    ones (one row). Before it, today's record plus the games up to then, simulated
    like project_season; games not on the schedule yet are left out. Ranked by
    win percentage; ties are shared (the better rank) once real, split at random before.
    """
    at = ALLSTAR_VOTE_GAMES.get(season, 47)
    played = load_games(season)
    gp = pd.concat([played["HOME"], played["AWAY"]]).value_counts()
    conf_of = lambda teams: np.array(["East" if t in EAST else "West" for t in teams])
    if season != CURRENT or (len(gp) == 30 and gp.median() > at):
        then, _, _ = _cut(played, at)
        teams = sorted(set(played["HOME"]) | set(played["AWAY"]))
        w, n = _record(then, teams)
        return (w / n).groupby(conf_of(teams)).rank(ascending=False, method="min").to_numpy()[None, :], teams
    if proj is None:
        raise ValueError("before the vote, vote_standings needs a projection (load_or_fit_projection)")
    played, rest, teams, r, h, n, adj, _ = _outlook(proj, df_master, season, absences)
    wins_now, gp = _record(played, teams)
    long = pd.concat([rest[["DATE", "HOME"]].rename(columns={"HOME": "T"}), rest[["DATE", "AWAY"]].rename(columns={"AWAY": "T"})]).sort_values("DATE")
    long["N"] = long.groupby("T").cumcount() + 1 + long["T"].map(gp)
    day = long[long["N"] == at].groupby("T")["DATE"].first().median()
    keep = (rest["DATE"] <= day).to_numpy()
    if adj is not None:
        adj = (adj[0][keep], adj[1][keep], adj[2])
    rest = rest[keep]
    total = gp + rest["HOME"].value_counts().add(rest["AWAY"].value_counts(), fill_value=0).reindex(teams).fillna(0)
    sd = pd.Series(proj.sd_scale * proj.sigma / np.sqrt(n + proj.prior_games), index=teams)
    sim = _simulate(rest, r, h, proj.sigma, sd, teams, wins_now, sims=sims, adj=adj) / total.to_numpy()[None, :]
    sim = sim + np.random.default_rng(3).random(sim.shape) * 1e-6
    ranks = np.empty(sim.shape)
    conf = conf_of(teams)
    for cf in ("East", "West"):
        cols = np.flatnonzero(conf == cf)
        ranks[:, cols] = (-sim[:, cols]).argsort(axis=1).argsort(axis=1) + 1
    return ranks, teams


def load_or_fit_projection(df_master, rating_model, max_age_days=7, refit=False):
    """The saved fit (data/team_projection_fit.pkl), refitted when older than `max_age_days` or with refit=True.

    The fit only learns from past seasons, so it barely changes week to week;
    project_season always uses today's games, schedule and absences.
    """
    import pickle
    from nba_viz_utils import DATA_DIR
    path = DATA_DIR / "team_projection_fit.pkl"
    if path.exists() and not refit and (time.time() - path.stat().st_mtime) < max_age_days * 86400:
        with open(path, "rb") as f:
            proj = pickle.load(f)
        print(f"📂 Season projection fit from {time.strftime('%b %d', time.localtime(path.stat().st_mtime))} "
              f"(refit=True to redo); past-season check: {proj.check.drop(columns='IN_80_RANGE').mean().round(1).to_dict()}")
    else:
        proj = fit_projection(df_master, rating_model)
        with open(path, "wb") as f:
            pickle.dump(proj, f)
    proj.rating_model = rating_model          # not saved: lets project_season rate this season's players from today's data
    proj._fresh_key = None
    return proj
