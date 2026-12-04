"""Did trade_deadline's rules match what teams really did at past deadlines (2021-2026)?

    from deadline_backtest import *
    dirs = past_directions(proj)                      # every team at every past deadline: record, odds, DIRECTION
    moves = actual_moves(sides, price_assets, dirs)   # what each team really did in the weeks before (SOLD / BOUGHT / ...)
    direction_table(moves)                            # predicted direction against what they did (talent this season)
    direction_table(moves, actual="ACTUAL_PICKS")     # ... and by which way the picks went
    traded = traded_players(price_assets, dirs)       # every player moved in those weeks, with the availability rules
    availability_table(traded)
    price_table(sides, dirs)                          # did the pick premium hold at the deadline?

    sides, price_assets = trade_calibration.price_trades(df_master, curve)

What is tested, with what was known at each deadline
  - Direction (team_direction's rules): record and conference rank on the morning of the deadline, and the odds of
    the top 10 / playoffs (play-in included) from the games played so far, pulled toward last season's rating as the
    projection does. The deadline is the busiest trade day of January-March in the trade log.
  - What teams did: every trade from WINDOW_DAYS before the deadline to the deadline, priced by trade_calibration
    (point-in-time contract values, pick values from the slot curve). SOLD: sent out NOW_M+ more of this season's
    talent (rest-of-season worth) than came back; BOUGHT: took it in; TRADED: about even; QUIET: no trade.
  - Availability: every player sent out in the window, with the rules available() applies: his team's direction,
    age (VETERAN_AGE, YOUNG_CORE), years left (SHORT_YEARS) and whether his contract was worth less than nothing.
  - Prices: the median net value by side, deadline trades against all trades, for the pick premium.

Findings (Dec 2026; 6 deadlines, 180 team-deadlines, 45-day windows)
  - Direction is a weak forecast. By picks it points the right way: BUYERs paid net picks 45% of the time and got
    them 22%; SELLERs got them 46% and paid 29%. By this season's talent it doesn't separate at all (BUYER sold 20% /
    bought 19%, SELLER 35% / 31%), and counting only veterans and short contracts doesn't change that: bad teams buy
    established players about as often as they sell them (Washington 2026, Utah 2026, San Antonio 2025, Charlotte
    2025). What does separate: SELLERs are almost never QUIET (4%, BUYERs 18%), and near-locks (95%+ playoffs) sell
    least (18%).
  - MIDDLE teams moved picks like SELLERs (got 44%, paid 30%), not like buyers (so available() takes players from
    them too, all but their MIDDLE_KEEP best, within MIDDLE_SELL_DAYS of the deadline: the window tested here). They were 8th-13th at the deadline
    with 12-59% playoff odds (median 34%).
  - The play-in rule (no SELLER inside the top 10 today) changed no past deadline: by February no team in the top 10
    had a TOP_10 chance of 35% or less. It matters early in the season (Dallas, December 2026), which this can't test.
  - Availability: of the real assets sellers moved (salary or worth 4%+ of the cap), 84% passed the player rules;
    most misses were 24 or younger (16 of 106). 36% of the real assets moved came from BUYERs: outgoing salary in
    their packages, which the model has as package filler, not as available players.
  - Prices: at the deadline the side getting picks came out +$15.5M at the median (90% interval 9.5-19.4, 47 sides),
    against +$9.5M over all trades: teams pay even less for picks, relative to players, at the deadline than the rest
    of the year, so trade_deadline's PICK_PREMIUM_M went from 9.5 to 15.5.

Not tested (no point-in-time data): the tax position (TAX_MOTIVE; payrolls rebuilt from salaries are too rough, see
trade_calibration), the roster part of the projection's prior, a MIDDLE team's MIDDLE_KEEP best players, the star
floor, positional need, and which package a buyer sends.
"""
import contextlib
import io

import numpy as np
import pandas as pd
from scipy.stats import norm

from nba_viz_utils import norm_name
from team_projection import EAST, _ratings, _record, _simulate, load_games
from trade_deadline import BUY_PLAYOFFS, SELL_TOP_10, SHORT_YEARS, VETERAN_AGE, YOUNG_CORE, PICK_PREMIUM_M
from trade_value import BBR_TEAM

SEASONS_END = range(2021, 2027)
WINDOW_DAYS = 45                 # trades this many days before the deadline count as deadline moves
NOW_M = 2.0                      # net rest-of-season talent ($M, model) that makes a team a seller or a buyer
PICKS_M = 3.0                    # the same by net pick value (ACTUAL_PICKS): about one 2nd
MEANINGFUL = 0.04                # this season's salary or worth (share of the cap) for a player to count as a real asset


def _season(end):
    return f"{end - 1}-{str(end)[2:]}"


def deadlines(trades=None):
    """{season end: deadline date}: the day with the most trades in January-March of each season."""
    from trade_history import load_trades
    t = load_trades() if trades is None else trades
    t = t[pd.to_datetime(t["DATE"]).dt.month.isin([1, 2, 3])]
    n = t.groupby(["SEASON_END", pd.to_datetime(t["DATE"]).dt.normalize()])["TRADE_ID"].nunique()
    return {int(y): g.droplevel(0).idxmax() for y, g in n.groupby(level=0) if int(y) in SEASONS_END}


def direction_at(proj, end, deadline, sims=4000, seed=0):
    """Every team on the morning of `deadline`: W, L, CONF_RANK, TOP_10, PLAYOFFS, DIRECTION (and OLD_DIRECTION, the
    rule before the play-in check: sellers on TOP_10 alone)."""
    season = _season(end)
    with contextlib.redirect_stdout(io.StringIO()):
        g = load_games(season)
    played, rest = g[g["DATE"] < deadline], g[g["DATE"] >= deadline]
    teams = sorted(set(g["HOME"]) | set(g["AWAY"]))
    last = proj.final.get(_season(end - 1))
    prior = (last.reindex(teams).fillna(0.0) * proj.carry).to_numpy() if last is not None else None
    r, h, n = _ratings(played, teams, prior=prior, prior_games=proj.prior_games)
    sd = pd.Series(proj.sd_scale * proj.sigma / np.sqrt(n + proj.prior_games), index=teams)
    wins_now, gp = _record(played, teams)
    sim, draws = _simulate(rest, r, h, proj.sigma, sd, teams, wins_now, sims=sims, seed=seed, return_draws=True)
    rng = np.random.default_rng(seed + 1)
    conf = np.array(["East" if t in EAST else "West" for t in teams])
    top10, playoffs = np.zeros_like(sim, bool), np.zeros_like(sim, bool)
    rows = np.arange(sims)
    noise = rng.random(sim.shape) * 1e-3
    game = lambda a, b: rng.random(sims) < norm.cdf((h + draws[rows, a] - draws[rows, b]) / proj.sigma)
    for cf in ("East", "West"):
        cols = np.flatnonzero(conf == cf)
        order = np.argsort(-(sim[:, cols] + noise[:, cols]), axis=1)
        for k in range(10):
            top10[rows, cols[order[:, k]]] = True
        for k in range(6):
            playoffs[rows, cols[order[:, k]]] = True
        s7, s8, s9, s10 = (cols[order[:, k]] for k in (6, 7, 8, 9))
        w1 = game(s7, s8)
        win1, lose1 = np.where(w1, s7, s8), np.where(w1, s8, s7)
        w2 = np.where(game(s9, s10), s9, s10)
        playoffs[rows, win1] = True
        playoffs[rows, np.where(game(lose1, w2), lose1, w2)] = True
    d = pd.DataFrame({"SEASON_END": end, "DEADLINE": deadline, "TEAM": teams, "CONF": conf,
                      "W": wins_now.to_numpy(int), "L": (gp - wins_now).to_numpy(int), "RATING": r.to_numpy(),
                      "TOP_10": top10.mean(0), "PLAYOFFS": playoffs.mean(0)})
    d["CONF_RANK"] = d.assign(P=d["W"] / (d["W"] + d["L"])).groupby("CONF")["P"].rank(ascending=False, method="min")
    seller = (d["TOP_10"] <= SELL_TOP_10) & (d["CONF_RANK"] > 10)
    d["DIRECTION"] = np.select([d["PLAYOFFS"] >= BUY_PLAYOFFS, seller], ["BUYER", "SELLER"], "MIDDLE")
    d["OLD_DIRECTION"] = np.select([d["PLAYOFFS"] >= BUY_PLAYOFFS, d["TOP_10"] <= SELL_TOP_10], ["BUYER", "SELLER"], "MIDDLE")
    return d


def past_directions(proj, ends=SEASONS_END, sims=4000):
    dl = deadlines()
    return pd.concat([direction_at(proj, e, dl[e], sims=sims) for e in ends if e in dl], ignore_index=True)


def _window(df, dirs):
    df = df.copy()
    df["DATE"] = pd.to_datetime(df["DATE"])
    dl = dirs.drop_duplicates("SEASON_END").set_index("SEASON_END")["DEADLINE"]
    d = df["SEASON_END"].map(dl)
    return df[(df["DATE"] <= d) & (df["DATE"] > d - pd.Timedelta(days=WINDOW_DAYS))]


def _now_worth(assets, dirs):
    """Each player asset in the window with NOW_M: what he was worth for the rest of that season ($M, model): his
    point-in-time WORTH this season (production priced in wins, before salary) times the share of the season left."""
    from trade_calibration import SNAPSHOTS, _left_of_season
    a = _window(assets[assets["KIND"] == "player"], dirs)
    snap = pd.read_parquet(SNAPSHOTS)
    snap = snap[(snap["AHEAD"] == 1) & ~snap["RESIGN"]].set_index(["START", "name_key"])["WORTH"]
    keys = zip([_season(y - 1) for y in a["SEASON_END"]], a["NAME"].map(norm_name))
    worth = np.array([snap.get(k, 0.0) for k in keys], float)
    left = np.array([_left_of_season(d, y - 1) for d, y in zip(a["DATE"], a["SEASON_END"])], float)
    a["NOW_M"] = worth * left * a["CAP_M"].to_numpy(float)
    a["FROM"], a["TO"] = a["FROM"].replace(BBR_TEAM), a["TO"].replace(BBR_TEAM)
    return a


def actual_moves(sides, assets, dirs):
    """dirs with what each team did in the window: NOW_NET_M (this season's talent in minus out, $M of rest-of-season
    worth), PICKS_NET_M, FIRSTS_NET, TRADES, and ACTUAL:
      SOLD    gave up NOW_M+ of this season's talent      BOUGHT  added NOW_M+ of it
      TRADED  traded, but this season's talent about even  QUIET   no trade
    ACTUAL_PICKS: the same by picks instead (SOLD: got PICKS_M+ of net pick value or a net 1st; BOUGHT: paid it).
    Talent this season, not picks: a rebuilder taking on a salary dump with picks attached isn't buying, and a team
    sending picks to dump salary isn't either."""
    s = _window(sides, dirs)
    s["TEAM"] = s["TEAM"].replace(BBR_TEAM)
    agg = s.groupby(["SEASON_END", "TEAM"]).agg(PICKS_NET_M=("PICKS_NET_M", "sum"), FIRSTS_NET=("FIRSTS_NET", "sum"),
                                                 TRADES=("TRADE_ID", "nunique"))
    a = _now_worth(assets, dirs)
    got = a.groupby(["SEASON_END", "TO"])["NOW_M"].sum().rename_axis(["SEASON_END", "TEAM"])
    gave = a.groupby(["SEASON_END", "FROM"])["NOW_M"].sum().rename_axis(["SEASON_END", "TEAM"])
    agg = agg.join(got.sub(gave, fill_value=0).rename("NOW_NET_M"), how="outer")
    m = dirs.merge(agg.reset_index(), on=["SEASON_END", "TEAM"], how="left")
    cols = ["NOW_NET_M", "PICKS_NET_M", "FIRSTS_NET", "TRADES"]
    m[cols] = m[cols].fillna(0)
    m["ACTUAL"] = np.select([m["NOW_NET_M"] <= -NOW_M, m["NOW_NET_M"] >= NOW_M, m["TRADES"] > 0],
                            ["SOLD", "BOUGHT", "TRADED"], "QUIET")
    sold = (m["PICKS_NET_M"] >= PICKS_M) | ((m["FIRSTS_NET"] > 0) & (m["PICKS_NET_M"] > -PICKS_M))
    bought = (m["PICKS_NET_M"] <= -PICKS_M) | ((m["FIRSTS_NET"] < 0) & (m["PICKS_NET_M"] < PICKS_M))
    m["ACTUAL_PICKS"] = np.select([sold, bought, m["TRADES"] > 0], ["SOLD", "BOUGHT", "TRADED"], "QUIET")
    return m


def direction_table(moves, col="DIRECTION", actual="ACTUAL"):
    """Share of each predicted direction that sold / bought / traded / stayed quiet, and the counts."""
    share = pd.crosstab(moves[col], moves[actual], normalize="index").reindex(
        columns=["SOLD", "BOUGHT", "TRADED", "QUIET"], fill_value=0).round(2)
    share["TEAMS"] = moves[col].value_counts()
    return share.reindex(["BUYER", "MIDDLE", "SELLER"])


def traded_players(assets, dirs):
    """Every player sent out in the window, with the availability rules at the time: AGE (that season), YEARS_LEFT
    (this season included, from the point-in-time contract), VALUE (his contract's surplus, share of the cap),
    the sending team's DIRECTION, and AVAILABLE_SELLER (on a SELLER team and passing the player rules)."""
    from trade_calibration import SNAPSHOTS
    a = _window(assets[assets["KIND"] == "player"], dirs).drop(columns=["VALUE", "AGE"], errors="ignore")
    a["FROM"], a["TO"] = a["FROM"].replace(BBR_TEAM), a["TO"].replace(BBR_TEAM)
    a["name_key"] = a["NAME"].map(norm_name)
    snap = pd.read_parquet(SNAPSHOTS)
    snap = snap[~snap["RESIGN"]]
    a["START"] = [_season(y - 1) for y in a["SEASON_END"]]
    info = snap.groupby(["START", "name_key"]).agg(YEARS_LEFT=("AHEAD", "max"), AGE=("AGE", "first"),
                                                     VALUE=("SURPLUS", "sum"))
    now = snap[snap["AHEAD"] == 1].set_index(["START", "name_key"])[["SALARY", "WORTH"]]
    a = a.join(info, on=["START", "name_key"]).join(now, on=["START", "name_key"])
    a["AGE"] = a["AGE"] + 1                                           # snapshots give his age the season before
    a = a.merge(dirs[["SEASON_END", "TEAM", "DIRECTION", "CONF_RANK", "TOP_10", "PLAYOFFS"]],
                left_on=["SEASON_END", "FROM"], right_on=["SEASON_END", "TEAM"], how="left")
    a["PRICED"] = a["YEARS_LEFT"].notna()
    a["MEANINGFUL"] = a["PRICED"] & ((a["SALARY"].fillna(0) >= MEANINGFUL) | (a["WORTH"].fillna(0) >= MEANINGFUL))
    a["RULE_PLAYER"] = (a["AGE"] > YOUNG_CORE) & ((a["AGE"] >= VETERAN_AGE) | (a["YEARS_LEFT"] <= SHORT_YEARS) | (a["VALUE"] < 0))
    a["WHY_NOT"] = np.select(
        [~a["PRICED"], a["AGE"] <= YOUNG_CORE, ~a["RULE_PLAYER"]],
        ["unpriced", f"{YOUNG_CORE} or younger", f"under {VETERAN_AGE}, {SHORT_YEARS + 1}+ years, positive value"], "")
    a["AVAILABLE_SELLER"] = a["RULE_PLAYER"] & (a["DIRECTION"] == "SELLER")
    a["AVAILABLE_ANY"] = a["RULE_PLAYER"] & a["DIRECTION"].isin(["SELLER", "MIDDLE"])
    return a.drop(columns=["TEAM", "START"])


def availability_table(traded, meaningful=True):
    """Of the players really traded (meaningful ones by default), how many the rules had available, by the sending
    team's direction."""
    t = traded[traded["MEANINGFUL"]] if meaningful else traded
    g = t.groupby("DIRECTION").agg(PLAYERS=("NAME", "size"), PASS_PLAYER_RULES=("RULE_PLAYER", "mean"))
    g["SHARE_OF_TRADED"] = g["PLAYERS"] / g["PLAYERS"].sum()
    return g.reindex(["BUYER", "MIDDLE", "SELLER"]).round(2)


def price_table(sides, dirs, min_priced=0.75, boot=1000, seed=0):
    """Median NET_M ($M, model) for the side that got picks and the side that paid them, deadline window against
    every trade, with a bootstrap 90% interval for the deadline median of the pick-getters: whether trade_deadline's
    PICK_PREMIUM_M (a median over all trades) holds at the deadline."""
    s = sides[(sides["N_TEAMS"] == 2) & (sides["PRICED_SHARE"] >= min_priced)].copy()
    s["ROLE"] = np.select([s["PICKS_NET_M"] >= 5, s["PICKS_NET_M"] <= -5], ["got picks", "paid picks"], "no picks")
    w = _window(s, dirs)
    out = pd.DataFrame({"ALL_MEDIAN_NET_M": s.groupby("ROLE")["NET_M"].median(), "ALL_SIDES": s.groupby("ROLE").size(),
                        "DEADLINE_MEDIAN_NET_M": w.groupby("ROLE")["NET_M"].median(),
                        "DEADLINE_SIDES": w.groupby("ROLE").size()})
    rng = np.random.default_rng(seed)
    for role, g in w.groupby("ROLE"):
        x = g["NET_M"].to_numpy()
        meds = np.median(rng.choice(x, (boot, len(x))), axis=1)
        out.loc[role, "DEADLINE_LO"], out.loc[role, "DEADLINE_HI"] = np.percentile(meds, [5, 95])
    return out.round(1)
