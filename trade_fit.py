"""Which teams make sense for a player, and what each could send: the buyer's most and the seller's least, side by side.

    from trade_fit import *
    ctx = trade_context(model, df_master, proj, absences=KNOWN_ABSENCES, curve=curve, odds=odds)     # once; about a minute
    trade_fit("Tyler Herro", ctx)                              # every team, best fits first
    trade_fit("Tyler Herro", ctx, buyers=["DET"], keep=["Duncan Robinson"], packages=10)
    ctx.value("Tyler Herro", "DET"), ctx.value("Tyler Herro", "MIL")

A fit, not a forecast: it ranks trades that work for both sides. It has NOT been checked against past trades (there is no
history of trade dates and contracts here), and it can't see fit on the court, motives, or who wants out.

How it works
  - A contract is worth different amounts to different teams (value): trade_value's numbers, but this season's wins count in
    full for a team sure of the playoffs and down to MIN_WIN_WEIGHT for one out of it, and title odds are added to that team's
    own strength instead of a generic good team's. Later seasons and re-signing rights are the same for everyone.
  - For each buyer, every package of up to MAX_OUT players that matches salary for both teams. Anyone the buyer wouldn't send
    is left out: `keep`, its KEEP_TOP most productive players, anyone more productive than the player it is getting, and anyone
    whose contract is worth more than PROTECT_M to it. (Value alone isn't enough: a star on the max can have a negative one.)
    So are players out for the season, players paid by one team and playing for another (buyouts), and packages that need more than MAX_PICKS_M in picks.
  - SELLER_MIN_M  picks the seller needs on top to break even (negative: the seller would come out ahead with none)
    BUYER_MAX_M   the most the buyer could add in picks and still break even
    ROOM_M        BUYER_MAX_M - SELLER_MIN_M: what there is to split. Below 0, no price works for both on these numbers.
  - The package shown is the one with the most ROOM_M; WINS_BEFORE / WINS_AFTER simulate the buyer's season with it.

Rough spots: salary rules are the matching bands and the first-apron limit on payrolls added up from Basketball-Reference, with no cap-space
deals, exceptions, hard caps or sign-date limits (pass `untradable`). Pick ownership isn't known. A seller may hold out for more than break-even, and with several
interested teams the price is set by the second-best offer, not by SELLER_MIN_M.
"""
import contextlib
import io
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd

import trade_value as T
from nba_viz_utils import SALARY_CAP, norm_name
from team_projection import SEASON_GAMES, project_season

__all__ = ["trade_context", "trade_fit", "max_incoming"]

SEASON = max(SALARY_CAP)
TAX_M, FIRST_APRON_M, SECOND_APRON_M = 200.428, 209.015, 221.686          # 2026-27, set by the league
BAND_M = 7.5 * SALARY_CAP[SEASON] / 136_021_000                           # the matching cushion, $7.5M in 2023-24, grows with the cap
MIN_WIN_WEIGHT = 0.25        # what a win this season is worth to a team with no playoff chance, against a sure one. A judgment
MAX_OUT = 3                  # players in a package
KEEP_TOP = 3                 # a buyer's three most productive players aren't offered. A judgment; `offer` overrides
PROTECT_M = 40.0             # nor is anyone whose contract is worth more than this to it
MAX_PICKS_M = 45.0           # about two firsts: a package needing more than this to work is really a different trade
MIN_SALARY_M = 2.0           # below this he isn't used to match salary


def max_incoming(out_m, over_apron=False):
    """The most salary ($M) a team sending out_m may take back: all of it and no more above the first apron."""
    if over_apron:
        return out_m
    return max(min(2 * out_m + 0.25, out_m + BAND_M), 1.25 * out_m + 0.25)


@dataclass
class TradeContext:
    players: pd.DataFrame                    # one row per player under contract, indexed by normalised name
    years: pd.DataFrame = field(repr=False)
    teams: pd.DataFrame                      # rating, playoff chance and payroll by team
    title: tuple
    proj: object = field(repr=False)
    df_master: pd.DataFrame = field(repr=False)
    absences: dict = field(repr=False)
    picks: pd.DataFrame = field(default=None, repr=False)
    _cache: dict = field(default_factory=dict, repr=False)

    def row(self, name):
        k = norm_name(name)
        if k not in self.players.index:
            import difflib
            close = difflib.get_close_matches(k, list(self.players.index), n=3, cutoff=0.6)
            raise ValueError(f"{name!r} isn't in the table (players under contract with a rating)."
                             + (f" Did you mean {', '.join(close)}?" if close else ""))
        return self.players.loc[k]

    def value(self, name, team):
        """What his contract is worth to one team, $M in today's cap dollars."""
        key = (norm_name(name), team)
        if key not in self._cache:
            p, t = self.row(name), self.teams.loc[team]
            beta, field_, caps = self.title
            # a team that already has him is stronger because of him: measure from the team without him
            base = t["RATING"] - (p["POINTS"] * p["AVAILABILITY"] if p["TEAM"] == team else 0.0)
            title = float(T._title_gain(p["POINTS"], beta, field_, base)) * p["AVAILABILITY"] * caps * SALARY_CAP[SEASON] * p["LEFT"] / 1e6
            self._cache[key] = p["FUTURE_M"] + t["WIN_WEIGHT"] * p["WINS_NOW_M"] + title - p["SALARY_LEFT_M"]
        return self._cache[key]


def trade_context(model, df_master, proj, absences=None, curve=None, odds=None, contracts=None):
    """Everything trade_fit needs, worked out once. curve and odds (slot_values, pick_odds) add what each team's picks are worth."""
    absences = dict(absences or {})
    contracts = T.fetch_contract_years() if contracts is None else contracts
    aging, price, (beta, field_) = T.fit_aging_curve(model, df_master), T.price_of_a_win(model, df_master), T.fit_title_odds()
    title = (beta, field_, T.TITLE_VALUE)
    y, _ = T._years(model, df_master, 0.07, contracts, price, aging, title=title, market=T.market_shares(df_master))
    y = y[y["PLAYER_ID"].notna() & y["COUNTED"]]
    now = y[(y["AHEAD"] == 0) & ~y["RESIGN"]].drop_duplicates("PLAYER_ID").set_index("PLAYER_ID")
    later = y[y["AHEAD"] > 0]
    per_point, replacement = model.war
    p = pd.DataFrame({
        "Player": now["Player"], "TEAM": now["TEAM"], "AGE": now["AGE"], "LEVEL": now["LEVEL"], "AVAILABILITY": now["AVAILABILITY"],
        "SALARY_M": now["Salary"] / 1e6, "SALARY_LEFT_M": now["SALARY_M"], "WINS_NOW_M": now["WORTH_M"] - now["TITLE_M"],
        "POINTS": (now["LEVEL"] + replacement).clip(lower=0) * now["MPG_THEN"] / 48,
        "LEFT": ((SEASON_GAMES - now["TEAM_GAMES"]) / SEASON_GAMES).clip(0, 1)})
    p["FUTURE_M"] = later.groupby("PLAYER_ID")["SURPLUS_M"].sum().reindex(p.index).fillna(0.0)
    p["THROUGH"] = y[~y["RESIGN"]].groupby("PLAYER_ID")["SEASON"].max()
    # games he is already known to miss don't help whoever has him
    p["TALENT"] = p["POINTS"] * p["AVAILABILITY"]                     # before injuries: who a team thinks of as its best players
    p["ELSEWHERE"] = now["Tm"].replace(T.BBR_TEAM) != now["TEAM"]      # bought out: the salary is another team's
    out = p["Player"].map(absences).fillna(0) / (SEASON_GAMES * p["LEFT"]).clip(lower=1)
    from team_projection import RETURNING, _remaining_schedule
    rest = _remaining_schedule(SEASON)
    for name, (team, date, *_) in RETURNING.items():                  # yet to play this season: the games before he is due back
        games = rest[(rest["HOME"] == team) | (rest["AWAY"] == team)]["DATE"]
        missed = absences[name] / max(len(games), 1) if name in absences else (games < pd.Timestamp(date)).mean()
        out = out.mask(p["Player"] == name, missed)
    p["OUT_SHARE"] = out.clip(0, 1)                                    # of the games left
    for c in ("WINS_NOW_M", "POINTS"):
        p[c] = p[c] * (1 - out.clip(0, 1))
    p["name"] = p["Player"].map(norm_name)
    p = p.sort_values("SALARY_M", ascending=False).drop_duplicates("name").set_index("name")

    with contextlib.redirect_stdout(io.StringIO()):
        season = project_season(proj, df_master, absences=absences).set_index("TEAM")
    teams = season[["PROJ_W", "PLAYOFFS", "RATING"]].copy()
    teams["WIN_WEIGHT"] = MIN_WIN_WEIGHT + (1 - MIN_WIN_WEIGHT) * teams["PLAYOFFS"]
    # everyone a team pays, whether or not he has a rating, dead money included
    pay = contracts[contracts["SEASON"] == SEASON].copy()
    pay["TEAM"] = pay["Tm"].replace(T.BBR_TEAM)
    teams["PAYROLL_M"] = pay.groupby("TEAM")["Salary"].sum().reindex(teams.index).fillna(0) / 1e6
    picks = None
    if curve is not None and odds is not None:
        from draft_picks import all_picks, carry_over
        picks = all_picks(curve, odds, years=3, carry=carry_over(proj))
    return TradeContext(p, y, teams, title, proj, df_master, absences, picks)


def _legal(ctx, seller, buyer, salary, pay):
    """Do the salaries match for both teams? (`pay` goes to the seller, `salary` to the buyer)"""
    roll = ctx.teams["PAYROLL_M"]
    for team, gives, gets in ((buyer, pay, salary), (seller, salary, pay)):
        after = roll[team] - gives + gets
        if gets > max_incoming(gives, after > FIRST_APRON_M) + 1e-6:
            return False
    return True


def _packages(ctx, player, buyer, keep, offer, untradable):
    star = ctx.row(player)
    seller = star["TEAM"]
    mine = ctx.players[ctx.players["TEAM"] == buyer]
    worth = pd.Series({k: ctx.value(k, buyer) for k in mine.index}, dtype=float)
    blocked = {norm_name(k) for k in (*keep, *untradable)}
    stars = (set(mine["TALENT"].nlargest(KEEP_TOP).index) | set(mine.index[mine["TALENT"] >= star["TALENT"]])
             | set(worth[worth > PROTECT_M].index))
    stars -= {norm_name(k) for k in offer}
    pool = [k for k in mine.index if k not in blocked and k not in stars and mine.at[k, "SALARY_M"] >= MIN_SALARY_M
            and not mine.at[k, "ELSEWHERE"] and mine.at[k, "OUT_SHARE"] < 0.9]
    rows = []
    for n in range(1, MAX_OUT + 1):
        for combo in combinations(pool, n):
            pay = float(mine.loc[list(combo), "SALARY_M"].sum())
            if not _legal(ctx, seller, buyer, star["SALARY_M"], pay):
                continue
            to_buyer = ctx.value(player, buyer) - sum(worth[k] for k in combo)
            to_seller = sum(ctx.value(k, seller) for k in combo) - ctx.value(player, seller)
            if -to_seller > MAX_PICKS_M:
                continue
            rows.append({"TEAM": buyer, "SENDS": ", ".join(mine.loc[list(combo), "Player"]), "SALARY_OUT_M": pay,
                         "SELLER_MIN_M": -to_seller, "BUYER_MAX_M": to_buyer, "ROOM_M": to_buyer + to_seller, "_keys": combo})
    cols = ["TEAM", "SENDS", "SALARY_OUT_M", "SELLER_MIN_M", "BUYER_MAX_M", "ROOM_M", "_keys"]
    return pd.DataFrame(rows, columns=cols).sort_values("ROOM_M", ascending=False)


def _price(low, high):
    """SELLER_MIN_M and BUYER_MAX_M in words."""
    if high < low:
        return "no price works"
    if low >= 0:
        return f"buyer adds ${low:.0f}-{high:.0f}M in picks"
    if high <= 0:
        return f"seller adds ${-high:.0f}-{-low:.0f}M in picks"
    return f"even, or buyer adds up to ${high:.0f}M in picks"


def trade_fit(player, ctx, buyers=None, keep=(), offer=(), untradable=(), packages=1, simulate=8, sims=4000):
    """Every buyer's best package for `player` (or its `packages` best), most ROOM_M first. See the module notes for the columns.

    keep: names no buyer sends. offer: names to allow even if they'd be protected. untradable: can't be moved yet (recently signed).
    simulate: how many of the top rows to run through the season projection (about three seconds each).
    """
    star = ctx.row(player)
    if norm_name(star["Player"]) in {norm_name(k) for k in untradable}:
        raise ValueError(f"{star['Player']} is in untradable")
    seller = star["TEAM"]
    if star["ELSEWHERE"]:
        print(f"⚠️ {star['Player']} plays for {seller} but is paid by another team: his salary here is the old contract's")
    parts = []
    for b in buyers or sorted(set(ctx.teams.index) - {seller}):
        g = _packages(ctx, player, b, keep, offer, untradable)
        if g.empty and buyers:
            print(f"{b}: no package of up to {MAX_OUT} players matches ${star['SALARY_M']:.1f}M")
        parts.append(g.head(packages))
    out = pd.concat(parts, ignore_index=True)
    if out.empty:
        return out
    out = out.sort_values("ROOM_M", ascending=False).reset_index(drop=True)
    out["TAX_ROOM_M"] = TAX_M - (out["TEAM"].map(ctx.teams["PAYROLL_M"]) - out["SALARY_OUT_M"] + star["SALARY_M"])
    if ctx.picks is not None:
        first = [c for c in ctx.picks.columns if c.endswith("_1st")][0]
        out["OWN_1ST_M"] = out["TEAM"].map(ctx.picks[first])
    out["WINS_BEFORE"] = out["TEAM"].map(ctx.teams["PROJ_W"])
    out["WINS_AFTER"] = np.nan
    out["PRICE"] = [_price(a, b) for a, b in zip(out["SELLER_MIN_M"], out["BUYER_MAX_M"])]
    for i in out.index[:simulate]:
        # the projection matches players by the NBA's spelling, which is the one in `players`
        moves = {ctx.players.at[k, "Player"]: seller for k in out.at[i, "_keys"]}
        moves[star["Player"]] = out.at[i, "TEAM"]
        with contextlib.redirect_stdout(io.StringIO()):
            s = project_season(ctx.proj, ctx.df_master, absences=ctx.absences, moves=moves, sims=sims).set_index("TEAM")
        out.at[i, "WINS_AFTER"] = s.at[out.at[i, "TEAM"], "PROJ_W"]
    out = out.drop(columns="_keys").round(1)
    out.attrs.update(player=star["Player"], seller=seller, salary=float(star["SALARY_M"]))
    return out
