"""Which teams make sense for a player, and what each could send: the buyer's most and the seller's least, side by side.

    from trade_fit import *
    ctx = trade_context(model, df_master, proj, absences=KNOWN_ABSENCES, curve=curve, odds=odds)     # once; about a minute
    trade_fit("Tyler Herro", ctx)                              # every team, best fits first
    trade_fit("Tyler Herro", ctx, buyers=["DET"], keep=["Duncan Robinson"], packages=10)
    trade(ctx, {"Wendell Carter Jr.": "GSW", "Kristaps Porzingis": "ORL", "Jevon Carter": "BKN"},
          picks=[("GSW", "ORL", ctx.pick("GSW", 2027, protect=20, otherwise=[(2028, 2), (2029, 2)]))])   # any number of teams
    third_team(ctx, {"Wendell Carter Jr.": "GSW", "Kristaps Porzingis": "ORL"})   # a third team that makes it legal
    ctx.value("Tyler Herro", "DET"), ctx.value("Tyler Herro", "MIL")
    ctx.payroll("ORL"); ctx.cost("ORL", out=["Wendell Carter Jr."], into=["Kristaps Porzingis"])
    ctx.commitments["ORL"] = {"2027-28": 24}       # a deal you expect that isn't signed yet (Anthony Black's), $M that season

A fit, not a forecast: it ranks trades that work for both sides. It has NOT been checked against past trades (there is no
history of trade dates and contracts here), and it can't see fit on the court, motives, or who wants out.

How it works
  - A contract is worth different amounts to different teams (value): trade_value's numbers, but this season's wins count in
    full for a team sure of the playoffs and down to MIN_WIN_WEIGHT for one out of it, and title odds are added to that team's
    own strength instead of a generic good team's. Later seasons and re-signing rights are the same for everyone.
  - Positional need (POSITIONAL): a player coming in is worth, this season, only the share of his usual minutes he'd get
    there (ctx.roles), position by position (PG..C, Basketball-Reference's estimate of where each player plays): the
    minutes of players there rated below him or sent out, plus those freed when a better teammate slides over to a
    neighbouring position he also plays. A 4/5 going to a team deep at the 4 and 5 is worth less to it this season;
    later seasons aren't touched (rosters change over a summer). Both sides: the seller's incoming players too.
  - FLAG: a note, not part of the value, when a trade takes either team below a pick-and-roll stopper on the floor a
    quarter of the time, or gives it one (pnr_defense.stopper_flag; role_fit finds no measurable cost, so it is description only).
  - No package leaves a team without bigs: under MIN_C_MINUTES usual center minutes (ctx.center_minutes) after the
    trade, unless it was already that thin.
  - For each buyer, every package of up to MAX_OUT players that matches salary for both teams. Anyone the buyer wouldn't send
    is left out: `keep`, its KEEP_TOP most productive players, anyone more productive than the player it is getting, and anyone
    whose contract is worth more than PROTECT_M to it. (Value alone isn't enough: a star on the max can have a negative one.)
    So are players out for the season, players paid by one team and playing for another (buyouts), and packages that need more than MAX_PICKS_M in picks.
  - SELLER_MIN_M  picks the seller needs on top to break even (negative: the seller would come out ahead with none)
    BUYER_MAX_M   the most the buyer could add in picks and still break even
    ROOM_M        BUYER_MAX_M - SELLER_MIN_M: what there is to split. Below 0, no price works for both on these numbers.
  - The package shown is the one with the most ROOM_M; WINS_BEFORE / WINS_AFTER simulate the buyer's season with it.
  - Luxury tax and aprons (cost): what a trade changes in each team's tax bill, its share of the tax other teams pay (only
    teams under the line get one), and a judged cost for each season over an apron, every season of the contracts moved,
    in today's cap dollars like everything else. BUYER_TAX_M / SELLER_TAX_M are that change (negative: it saves money) and
    are already inside BUYER_MAX_M / SELLER_MIN_M. ctx.value includes it unless tax=False.
    Cap room is in the same term: this season's salary a team under the cap absorbs into its room counts at only
    (1 - ROOM_DISCOUNT) of face value (and room it frees and leaves unused saves it that much less), because past teams
    took salary dumps into room for far less than face value.
    The tax is billed on the salaries on the roster at the end of the season, in full: a player traded in now counts for his
    whole salary, one traded away not at all. Later seasons are the contracts signed so far (options as the model expects
    them to go), the roster filled to ROSTER players at about the minimum, plus ctx.commitments: deals you expect (a
    restricted free agent, a pending extension). Without those a team's later seasons look cheaper than they will be.

Hard caps: HARD_CAPS (who triggered one this season, by hand) and the ones a trade itself triggers are enforced.
Cap space: a team under the cap after a trade needs no matching, so a buyer with room can send nobody back ("(cap room)").
Rough spots: the apron costs, TAX_SHARE_M and REPEATERS are judgments or partly known (check them). The tax isn't
probability-weighted: a team $1M under the line is treated as sure to stay there. Salary rules are the matching bands,
the apron limits and cap room on payrolls added up from Basketball-Reference, with no trade exceptions or sign-date
limits (pass `untradable`). Picks in trade() can be Pick objects (trade_machine): then they're valued with their
swap terms and checked against pick_ownership (held by the sender, not frozen, the Stepien rule). A seller may hold out for more than break-even, and with several
interested teams the price is set by the second-best offer, not by SELLER_MIN_M.
"""
import contextlib
import io
import zlib
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd

import trade_value as T
from nba_viz_utils import SALARY_CAP, norm_name
from team_projection import SEASON_GAMES, project_season

__all__ = ["trade_context", "trade_fit", "trade", "third_team", "max_incoming", "tax_bill", "HARD_CAPS"]

SEASON = max(SALARY_CAP)
TAX_M, FIRST_APRON_M, SECOND_APRON_M = 200.428, 209.015, 221.686          # 2026-27, set by the league
CAP_M = SALARY_CAP[SEASON] / 1e6
BAND_M = 7.5 * SALARY_CAP[SEASON] / 136_021_000                           # the matching cushion, $7.5M in 2023-24, grows with the cap
MIN_WIN_WEIGHT = 0.25        # what a win this season is worth to a team with no playoff chance, against a sure one. A judgment
MAX_OUT = 3                  # players in a package
POSITIONAL = True            # a player coming in is worth this season only the minutes he'd get there (ctx.role)
SLIDE_MIN = 0.10             # positions a player plays at least this share of his minutes at (BBR's estimate)
POS_FULL_MP = 300            # minutes this season before his position shares are his own; until then blended with last season's
ROLE_NIGHTS = 32             # game nights roles() simulates: who's in is drawn from each player's availability
NIGHT_MAX_MIN = 40           # the most minutes anyone plays on a night he's in (minutes when playing = WANTED / AVAIL)
POS_FALLBACK = {"G": [.5, .5, 0, 0, 0], "F": [0, 0, .5, .5, 0], "C": [0, 0, 0, 0, 1]}   # no BBR minutes at all
MIN_C_MINUTES = 36           # a trade can't leave a team fewer usual center minutes than this (ctx.center_minutes);
                             # the thinnest teams in Dec 2026 had 39 (LAL, ATL), Golden State sending Horford and
                             # Draymond for MPJ would have had 26. A guardrail, not a finding: role_fit found
                             # no measurable cost of small ball within the range real teams play
KEEP_TOP = 3                 # a buyer's three most productive players aren't offered. A judgment; `offer` overrides
PROTECT_M = 40.0             # nor is anyone whose contract is worth more than this to it
MAX_PICKS_M = 45.0           # about two firsts: a package needing more than this to work is really a different trade
MIN_SALARY_M = 2.0           # below this he isn't used to match salary

# Luxury tax, 2023 CBA: each bracket of BRACKET_M over the line is taxed at the next rate, then +0.50 a bracket after the
# fourth. A repeater (a taxpayer in 3 of the last 4 seasons) pays REPEATER_ADD more on every bracket.
TAX_RATES = (1.50, 1.75, 2.50, 3.25)
REPEATER_ADD = 1.50
BRACKET_M = 5.0 * SALARY_CAP[SEASON] / 136_021_000                         # $5M in 2023-24, grows with the cap
# Repeaters in 2026-27 if they're taxpayers, per Hoops Rumors (April 2026). Unconfirmed: CLE, NYK, HOU, MIN.
REPEATERS = {"GSW", "LAL", "LAC", "MIL", "BOS", "PHX", "DEN"}
TAX_SHARE_M = 6.0            # what a team under the tax gets of the tax paid: about half of it, split among them. Rough
FIRST_APRON_COST_M = 4.0     # a season over the first apron: the smaller exception, no taking back salary, no buyout pickups. A judgment
SECOND_APRON_COST_M = 10.0   # and over the second, on top: no exception, no aggregating, a frozen first. A judgment
# Cap room: salary a team under the cap takes into room it would otherwise leave unused costs it less than face value, so
# only (1 - ROOM_DISCOUNT) of it counts. This season only: room in later seasons usually gets spent in free agency.
# Fitted loosely on 2020-21 to 2025-26 trades (trade_calibration): 0.25 balances the 44 sides that absorbed salary into
# room, the 10 big dumps ($10M+) need about 0.6 to 1.3. A judgment between them; the payrolls there miss dead money.
ROOM_DISCOUNT = 0.5
ROSTER = 14                  # later seasons are filled to this many players
FILL_M = 2.3                 # at about this each (this season's minimum for a two-year veteran, growing with the cap)
CAP_GROWTH = 0.07

# Hard caps for 2026-27: a team that triggered one can't go above that apron at any point this season, trades included.
# Hoops Rumors' list (July 10, 2026), plus GSW and HOU at the second apron for the taxpayer MLE (Bleacher Report).
# Dec 16, 2026: checked against Hoops Rumors' list as it stands now (TOR, NOP and CLE at the first; MIN at the second) and the
# cap sheets. CLE got there with the Peyton Watson sign-and-trade and has $45K of room. Update by hand after a move.
HARD_CAPS = {**{t: "first" for t in ("ATL", "BOS", "CHA", "CHI", "CLE", "DAL", "DET", "IND", "LAC", "LAL", "MEM", "MIA", "MIL",
                                     "NOP", "PHI", "POR", "SAC", "SAS", "TOR", "UTA", "WAS")},
             **{t: "second" for t in ("PHX", "GSW", "HOU", "MIN")}}


def tax_bill(payroll_m, line_m=TAX_M, bracket_m=BRACKET_M, repeater=False):
    """The luxury tax ($M) on a payroll."""
    over, bill, i = payroll_m - line_m, 0.0, 0
    while over > 0:
        rate = (TAX_RATES[i] if i < len(TAX_RATES) else TAX_RATES[-1] + 0.5 * (i - len(TAX_RATES) + 1)) + REPEATER_ADD * repeater
        bill += rate * min(over, bracket_m)
        over, i = over - bracket_m, i + 1
    return bill


def _season_cost(payroll_m, ahead, repeater, left=1.0):
    """What a payroll costs a team beyond the salaries in one season, $M that season: tax, lost share, apron costs."""
    g = (1 + CAP_GROWTH) ** ahead
    tax = tax_bill(payroll_m, TAX_M * g, BRACKET_M * g, repeater)
    share = 0.0 if payroll_m > TAX_M * g else TAX_SHARE_M * g
    aprons = (FIRST_APRON_COST_M * (payroll_m > FIRST_APRON_M * g) + SECOND_APRON_COST_M * (payroll_m > SECOND_APRON_M * g)) * g * left
    return tax - share + aprons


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
    salaries: pd.DataFrame = field(default=None, repr=False)     # team x season: payroll $M from contracts, and players
    pay_by: dict = field(default_factory=dict, repr=False)        # name -> {season: salary $M}
    commitments: dict = field(default_factory=dict)              # {team: {season: $M}}: deals expected but not signed
    curve: pd.DataFrame = field(default=None, repr=False)         # slot_values and pick_odds, for ctx.pick
    odds: pd.DataFrame = field(default=None, repr=False)
    carry: float = 0.6
    # {name: $M}: what he'd take to be bought out (all he's paid this season, the rest of his deal folded in). Whoever holds
    # him buys him out when the tax and apron saved beat the cash it costs; the cap hit becomes that amount. He has to agree,
    # so it's a guess at his number. Set it any time: ctx.buyouts = {"Kristaps Porzingis": 5.0}
    buyouts: dict = field(default_factory=dict)
    _cache: dict = field(default_factory=dict, repr=False)

    def holdings(self):
        """pick_ownership.pick_holdings for this context: who holds which pick."""
        if "holdings" not in self._cache:
            from pick_ownership import pick_holdings
            self._cache["holdings"] = pick_holdings(self.curve, self.odds, carry=self.carry)
        return self._cache["holdings"]

    def pick(self, team, year, rnd=1, protect=None, otherwise=(), which=None):
        """A team's pick in $M (today's cap dollars). protect=N: top-N protected. otherwise: what it turns into if it
        doesn't convey, [(year, round), ...] of the same team's picks; that year's 2nd is valued for the slots it's
        protected in (a bad year: a better 2nd), later ones as usual.
        which=N: instead the N-th pick `team` holds that year (pick_ownership.team_picks(team, ctx.holdings())),
        with its swap or "least favorable of" terms; protect applies to it, otherwise doesn't."""
        from draft_picks import pick_value, _slot_probs, DRAFT_NOW
        if self.curve is None or self.odds is None:
            raise ValueError("trade_context was built without curve and odds")
        if which is not None:
            from pick_ownership import held_row, value_expr
            h = held_row(self.holdings(), team, year, rnd, which)
            return value_expr(h["EXPR"], year, rnd, self.curve, self.odds, carry=self.carry, protect=protect)["VALUE_M"]
        if not protect:
            return pick_value(team, year, rnd, self.curve, self.odds, carry=self.carry)
        info = pick_value(team, year, rnd, self.curve, self.odds, protect=protect, carry=self.carry, detail=True)
        value, miss = info["VALUE_M"], 1 - info["CONVEYS"]
        p = _slot_probs(team, year, rnd, self.odds, self.carry)
        kept = np.where(np.arange(1, 31) <= protect, p, 0.0)
        for y, r in otherwise:
            if y == year and r == 2 and rnd == 1:
                v = self.curve.loc[np.arange(31, 61), "VALUE"].to_numpy() * SALARY_CAP[SEASON] * (1 + CAP_GROWTH) ** -(year - DRAFT_NOW + 1) / 1e6
                value += float(kept @ v)
            else:
                value += miss * pick_value(team, y, r, self.curve, self.odds, carry=self.carry)
        return value

    def row(self, name):
        k = norm_name(name)
        if k not in self.players.index:
            import difflib
            close = difflib.get_close_matches(k, list(self.players.index), n=3, cutoff=0.6)
            raise ValueError(f"{name!r} isn't in the table (players under contract with a rating)."
                             + (f" Did you mean {', '.join(close)}?" if close else ""))
        return self.players.loc[k]

    def _seasons(self, team, out=(), into=(), cut=()):
        """[(season, years ahead, payroll $M that season)] with `out` sent and `into` taken, later seasons filled out."""
        key = ("base", team)
        if key not in self._cache:
            seasons = sorted(self.salaries.index.get_level_values("SEASON").unique())
            sal = self.salaries.to_dict("index")
            self._cache[key] = [(s, int(s[:4]) - int(SEASON[:4]), *(lambda r: (r["PAY"], r["N"]))(sal.get((team, s), {"PAY": 0.0, "N": 0})))
                                for s in seasons]
        moved, dn = {}, len(into) - len(out)
        for sign, names in ((-1, out), (1, into)):
            for n in names:
                for season, m in self.pay_by.get(norm_name(n), {}).items():
                    moved[season] = moved.get(season, 0.0) + sign * m
        for n in cut:                                  # bought out: this season's hit is the buyout, later seasons are gone
            for season, m in self.pay_by.get(norm_name(n), {}).items():
                moved[season] = moved.get(season, 0.0) - m + (self.buyouts[n] if season == SEASON else 0.0)
        extra = self.commitments.get(team, {})
        rows = []
        for season, ahead, pay, n in self._cache[key]:
            pay += extra.get(season, 0.0) + moved.get(season, 0.0)
            if ahead:
                n += dn + (season in extra)
                pay += max(ROSTER - n, 0) * FILL_M * (1 + CAP_GROWTH) ** ahead
            rows.append((season, ahead, pay))
        return rows

    def payroll(self, team, out=(), into=()):
        """A team's payroll by season ($M that season; later seasons filled to ROSTER players) and what it costs beyond the
        salaries: TAX_BILL_M, and COST_M (tax, less any tax share, plus apron costs), REAL_COST_M in today's cap dollars."""
        rep, left, rows = team in REPEATERS, float(self.players["LEFT"].max()), []
        for season, ahead, pay in self._seasons(team, out, into):
            g = (1 + CAP_GROWTH) ** ahead
            cost = _season_cost(pay, ahead, rep, left if not ahead else 1.0)
            rows.append({"SEASON": season, "PAYROLL_M": pay, "ROOM_M": max(CAP_M * g - pay, 0.0), "TAX_LINE_M": TAX_M * g, "FIRST_APRON_M": FIRST_APRON_M * g,
                         "SECOND_APRON_M": SECOND_APRON_M * g, "TAX_BILL_M": tax_bill(pay, TAX_M * g, BRACKET_M * g, rep),
                         "COST_M": cost, "REAL_COST_M": cost / g})
        return pd.DataFrame(rows).set_index("SEASON").round(1)

    def _held(self, team, out=(), into=()):
        """Players in ctx.buyouts the team has after sending `out` and taking `into`."""
        outn, inn = {norm_name(n) for n in out}, {norm_name(n) for n in into}
        return [n for n in self.buyouts if norm_name(n) in inn
                or (norm_name(n) in self.players.index and self.players.at[norm_name(n), "TEAM"] == team and norm_name(n) not in outn)]

    def _tax_cost(self, team, out=(), into=(), cut=()):
        rep, left = team in REPEATERS, float(self.players["LEFT"].max())
        rows = self._seasons(team, out, into, cut)
        # this season's salary inside the cap is discounted by ROOM_DISCOUNT: it cancels out of any trade except for
        # salary moved below the cap line (absorbed into room, or room freed and left unused)
        room = sum(ROOM_DISCOUNT * min(pay, CAP_M) * left for _, ahead, pay in rows if not ahead)
        return sum(_season_cost(pay, ahead, rep, 1.0 if ahead else left) / (1 + CAP_GROWTH) ** ahead
                   for _, ahead, pay in rows) - room

    def _real_cost(self, team, out=(), into=()):
        cost = self._tax_cost(team, out, into)
        for n in self._held(team, out, into):          # buy him out if the tax saved beats the cash
            cash = self.buyouts[n] - float(self.row(n)["SALARY_LEFT_M"])
            cost = min(cost, self._tax_cost(team, out, into, cut=[n]) + cash)
        return cost

    def buyout(self, name, team=None):
        """What buying him out at ctx.buyouts[name] does for the team holding him (or `team`, if he were traded there):
        the tax and apron saved, the cash it costs, and the net ($M, today's cap dollars)."""
        team = team or self.row(name)["TEAM"]
        into = [] if self.row(name)["TEAM"] == team else [name]
        keep, cut = self._tax_cost(team, into=into), self._tax_cost(team, into=into, cut=[name])
        cash = self.buyouts[name] - float(self.row(name)["SALARY_LEFT_M"])
        return pd.Series({"TEAM": team, "BUYOUT_M": self.buyouts[name], "TAX_SAVED_M": round(keep - cut, 1),
                          "CASH_M": round(cash, 1), "NET_M": round(keep - cut - cash, 1)})

    def cost(self, team, out=(), into=()):
        """What sending `out` and taking `into` changes in a team's tax, tax share and apron costs, $M in today's cap dollars
        (negative: it saves). Every season of the contracts; a team's repeater status is taken as fixed. A player in
        ctx.buyouts is bought out when that's cheaper, and then his buyout cash counts here too."""
        return self._real_cost(team, out, into) - self._real_cost(team)

    def value(self, name, team, tax=True):
        """What his contract is worth to one team, $M in today's cap dollars. tax: less what he adds to its tax and apron
        costs (to a team that has him, what moving him would save)."""
        base = self._value(name, team)
        if not tax:
            return base
        mine = self.row(name)["TEAM"] == team
        return base - (-self.cost(team, out=[name]) if mine else self.cost(team, into=[name]))

    def _value(self, name, team):
        key = (norm_name(name), team)
        if key not in self._cache:
            p, t = self.row(name), self.teams.loc[team]
            beta, field_, caps = self.title
            # a team that already has him is stronger because of him: measure from the team without him
            base = t["RATING"] - (p["POINTS"] * p["AVAILABILITY"] if p["TEAM"] == team else 0.0)
            title = float(T._title_gain(p["PLAYOFF_POINTS"], beta, field_, base)) * p["AVAILABILITY"] * caps * SALARY_CAP[SEASON] * p["LEFT"] / 1e6
            self._cache[key] = p["FUTURE_M"] + t["WIN_WEIGHT"] * p["WINS_NOW_M"] + title - p["SALARY_LEFT_M"]
            self._cache[("now",) + key] = t["WIN_WEIGHT"] * p["WINS_NOW_M"] + title          # this season's part
        return self._cache[key]

    def _rotations(self):
        """Every team's healthy rotation (team_projection.rotations) with each player's share of minutes at PG..C
        (Basketball-Reference's play-by-play estimate: this season's, blended with last season's while he has under
        POS_FULL_MP minutes; with neither, his position group's (POS_FALLBACK))."""
        if "rotations" not in self._cache:
            from team_projection import rotations
            import bbref_stats as B
            with contextlib.redirect_stdout(io.StringIO()):
                r = rotations(self.proj, self.df_master, self.absences)
                y = B.current_end_year()
                now, last = (B.fetch_positions(y), B.fetch_positions(y - 1))
            r = r.assign(name=r["NAME"].map(norm_name))
            cols = B.POSITION_COLS
            shares = np.array([POS_FALLBACK.get(p_, POS_FALLBACK["F"]) for p_ in r["POS"]], float)
            for is_now, pos in ((False, last), (True, now)):         # this season's goes on top of last season's
                pos = pos.assign(name=pos["PLAYER"].map(norm_name)).drop_duplicates("name").set_index("name")
                m = r["name"].map(pos["BBR_MP"]).fillna(0).to_numpy(float)
                w = (np.clip(m / POS_FULL_MP, 0, 1) if is_now else (m > 0).astype(float))[:, None]
                s_ = pos.reindex(r["name"])[cols].fillna(0).to_numpy(float)
                shares = np.where(w > 0, w * s_ + (1 - w) * shares, shares)
            r[cols] = shares
            self._cache["rotations"] = r
        return self._cache["rotations"]

    def roles(self, names, team, out=()):
        """The share of his usual minutes each player in `names` would get on `team` this season after it sends `out`
        (positional need): {normalised name: share}, 1.0 a full role.

        Minutes are split across PG, SG, SF, PF and C by where each player actually plays (Basketball-Reference's
        position estimate). The players coming in go in order, the best (projection's R) first, each only at positions
        where he plays at least SLIDE_MIN of his minutes, his main one first. There he takes, worst-rated first:
          1. minutes left open by players who are out that night, the minutes of players rated below him, and of
             players sent out;
          2. the slide-over: minutes of a player (any rating) who moves to a neighbouring position he also plays
             (SLIDE_MIN), taking them from someone there rated below the newcomer or sent out.
        So a 4/5 joining a team deep at the 4 and 5 gets little, however weak its guards.

        It's averaged over ROLE_NIGHTS simulated games. Each night every player is in with his availability (AVAIL)
        and then plays his minutes-when-playing (WANTED / AVAIL, at most NIGHT_MAX_MIN), the shortest-minute players
        trimmed until the team is at 240 (the coach's depth chart, not the rating). So a player who misses half the season crowds the newcomer fully on the nights he
        plays and leaves room on the nights he doesn't, rather than sitting at half his minutes every night.
        On his own team, or with no rotation entry: 1.0."""
        key = ("roles", frozenset(norm_name(n) for n in names), team, frozenset(norm_name(o) for o in out))
        if key in self._cache:
            return self._cache[key]
        import bbref_stats as B
        rot, cols = self._rotations(), B.POSITION_COLS
        ks = {norm_name(n) for n in names}
        res = {k: 1.0 for k in ks}
        inc = rot[rot["name"].isin(ks) & (rot["TEAM"] != team)].drop_duplicates("name")
        inc = inc[np.array([self.row(k)["TEAM"] != team for k in inc["name"]], dtype=bool)]
        if inc.empty:
            self._cache[key] = res
            return res
        inc = inc.sort_values("R", ascending=False)
        t = rot[(rot["TEAM"] == team) & ~rot["name"].isin(ks)]
        r, sh = t["R"].to_numpy(float), t[cols].to_numpy(float)
        avail = t["AVAIL"].to_numpy(float).clip(0.05, 1) if "AVAIL" in t else np.ones(len(t))
        avg = t["PROJ_MPG"].to_numpy(float)
        on = np.minimum(avg / avail, NIGHT_MAX_MIN)                  # minutes on a night he plays
        need = (avg[:, None] * sh).sum(0)                            # the team's usual minutes at each position
        gone = t["name"].isin({norm_name(o) for o in out}).to_numpy()
        order = np.argsort(r)                                        # the worst-rated give up minutes first
        rng = np.random.default_rng(zlib.crc32(team.encode()))       # the same nights every run
        got_sum = {k: 0.0 for k in inc["name"]}
        for night in range(ROLE_NIGHTS + 1):
            # night 0: everyone in. If that already gives every newcomer a full role, a night with fewer players
            # can only leave more room, so there's nothing to simulate.
            m = on.copy() if night == 0 else np.where(rng.random(len(t)) < avail, on, 0.0)
            over = m.sum() - 240.0
            for j in np.argsort(on):                                 # a full roster: the end of the bench sits
                if over <= 0:
                    break
                x = min(m[j], over)
                m[j] -= x
                over -= x
            mins = m[:, None] * sh
            # minutes nobody's there for tonight, as a sent-out player rated below everyone
            open_ = np.clip(need - mins.sum(0), 0, None)
            got = self._fill(np.vstack([open_[None, :], mins]), np.vstack([np.zeros((1, len(cols))), sh]),
                             np.concatenate([[-np.inf], r]), np.concatenate([[True], gone]), inc, cols)
            if night == 0:
                if min(got.values()) >= 1 - 1e-9:
                    res.update(got)
                    break
                continue
            for k, v in got.items():
                got_sum[k] += v
        else:
            res.update({k: v / ROLE_NIGHTS for k, v in got_sum.items()})
        self._cache[key] = res
        return res

    @staticmethod
    def _fill(mins, sh, r, gone, inc, cols):
        """One night of roles(): the incoming players (best first) take minutes from `mins` (player x position, changed
        in place). {name: share of his minutes-when-playing he gets}."""
        order = np.argsort(r)
        out = {}
        for _, me in inc.iterrows():
            a = float(me["AVAIL"]) if "AVAIL" in me and pd.notna(me["AVAIL"]) else 1.0
            want, got = max(min(float(me["PROJ_MPG"]) / max(a, 0.05), NIGHT_MAX_MIN), 1.0), 0.0
            mine = np.asarray(me[cols], float)
            slots = [k for k in np.argsort(-mine) if mine[k] >= SLIDE_MIN]
            below = gone | (r < me["R"])
            for k in slots:                                          # 1. open minutes and straight swaps
                for j in order:
                    if got >= want:
                        break
                    if below[j]:
                        x = min(mins[j, k], want - got)
                        mins[j, k] -= x
                        got += x
            for k in slots:                                          # 2. someone slides over to make room
                for j in order[::-1]:                                # the best are the likeliest to move
                    for k2 in (k - 1, k + 1):
                        if not 0 <= k2 < len(cols) or below[j] or sh[j, k2] < SLIDE_MIN:
                            continue
                        for m in order:
                            if got >= want or mins[j, k] <= 0:
                                break
                            if below[m] and m != j:
                                x = min(mins[m, k2], mins[j, k], want - got)
                                mins[m, k2] -= x
                                mins[j, k] -= x
                                mins[j, k2] += x
                                got += x
            out[me["name"]] = got / want
        return out

    def stopper_flags(self, buyer, seller, player, sent):
        """pnr_defense.stopper_flag for both sides of `player` going to `buyer` for `sent`, joined: '' if neither."""
        from pnr_defense import current_stoppers, stopper_flag
        if "stoppers" not in self._cache:
            with contextlib.redirect_stdout(io.StringIO()):
                self._cache["stoppers"] = current_stoppers(self.df_master)
        rot, st = self._rotations(), self._cache["stoppers"]
        flags = [stopper_flag(rot, st, buyer, out=sent, into=[player]),
                 stopper_flag(rot, st, seller, out=[player], into=sent)]
        return "; ".join(f for f in flags if f)

    def center_minutes(self, team, out=(), into=()):
        """A team's usual center minutes after sending `out` and taking `into`: each healthy rotation player's minutes
        (WANTED) times his share at C, counting players who play at least SLIDE_MIN of their minutes there."""
        rot = self._rotations()
        if ("c_minutes",) not in self._cache:
            c = rot["WANTED"] * rot["C_PCT"] * (rot["C_PCT"] >= SLIDE_MIN)
            self._cache[("c_minutes",)] = pd.Series(c.to_numpy(), index=rot["name"]).groupby(level=0).sum(), \
                c.groupby(rot["TEAM"]).sum()
        by_player, by_team = self._cache[("c_minutes",)]
        g = lambda ks: sum(float(by_player.get(norm_name(k), 0.0)) for k in ks)
        return float(by_team.get(team, 0.0)) - g(out) + g(into)

    def role(self, name, team, out=()):
        """ctx.roles for one player."""
        return self.roles([name], team, out)[norm_name(name)]

    def values_in(self, names, team, out=()):
        """ctx.value (no tax) for players coming in together, this season's part scaled by the roles they'd share."""
        rl = self.roles(names, team, out) if POSITIONAL else {}
        total = 0.0
        for n in names:
            v = self.value(n, team, tax=False)
            if POSITIONAL:
                v -= (1 - rl[norm_name(n)]) * self._cache[("now", norm_name(n), team)]
            total += v
        return total

    def value_in(self, name, team, out=(), tax=False):
        """ctx.value for a player coming in, with this season's part scaled by the role he'd get (ctx.role, POSITIONAL)."""
        v = self.value(name, team, tax=tax)
        if not POSITIONAL:
            return v
        return v - (1 - self.role(name, team, out)) * self._cache[("now", norm_name(name), team)]


def trade_context(model, df_master, proj, absences=None, curve=None, odds=None, contracts=None, commitments=None):
    """Everything trade_fit needs, worked out once. curve and odds (slot_values, pick_odds) add what each team's picks are worth.
    commitments: {team: {season: $M}}, deals expected but not signed (also settable later: ctx.commitments)."""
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
        "SALARY_M": now["Salary"] / 1e6, "SALARY_LEFT_M": now["SALARY_M"].where(~now["Player"].isin(T.UNPAID), 0.0),   # cash; SALARY_M stays the cap hit
        "WINS_NOW_M": now["WORTH_M"] - now["TITLE_M"],
        "POINTS": (now["LEVEL"] + replacement).clip(lower=0) * now["MPG_THEN"] / 48,
        "PLAYOFF_POINTS": (now["LEVEL"] + replacement).clip(lower=0) * T.playoff_mpg(now["MPG_THEN"], df_master) / 48,
        "LEFT": ((SEASON_GAMES - now["TEAM_GAMES"]) / SEASON_GAMES).clip(0, 1)})
    p["FUTURE_M"] = later.groupby("PLAYER_ID")["SURPLUS_M"].sum().reindex(p.index).fillna(0.0)
    p["THROUGH"] = y[~y["RESIGN"]].groupby("PLAYER_ID")["SEASON"].max()
    # games he is already known to miss don't help whoever has him
    p["TALENT"] = p["POINTS"] * p["AVAILABILITY"]                     # before injuries: who a team thinks of as its best players
    p["ELSEWHERE"] = now["Tm"].replace(T.BBR_TEAM) != now["TEAM"]      # bought out: the salary is another team's
    out = pd.Series(T.absent_share(p["Player"], p["LEFT"], absences).to_numpy(), index=p.index)
    p["OUT_SHARE"] = out.clip(0, 1)                                    # of the games left
    for c in ("WINS_NOW_M", "POINTS", "PLAYOFF_POINTS"):
        p[c] = p[c] * (1 - out.clip(0, 1))
    p["name"] = p["Player"].map(norm_name)
    p = p.sort_values("SALARY_M", ascending=False).drop_duplicates("name").set_index("name")

    with contextlib.redirect_stdout(io.StringIO()):
        season = project_season(proj, df_master, absences=absences).set_index("TEAM")
    teams = season[["PROJ_W", "PLAYOFFS", "RATING", "TOP_10", "W", "L", "CONF"]].copy()
    teams["CONF_RANK"] = (teams["W"] / (teams["W"] + teams["L"]).clip(lower=1)).groupby(teams["CONF"]).rank(ascending=False, method="min")
    teams["WIN_WEIGHT"] = MIN_WIN_WEIGHT + (1 - MIN_WIN_WEIGHT) * teams["PLAYOFFS"]
    # everyone a team pays, whether or not he has a rating, dead money included
    pay = contracts[contracts["SEASON"] == SEASON].copy()
    pay["TEAM"] = pay["Tm"].replace(T.BBR_TEAM)
    teams["PAYROLL_M"] = pay.groupby("TEAM")["Salary"].sum().reindex(teams.index).fillna(0) / 1e6
    from cap_fixes import APRON_EXTRA                                     # minimum-contract charges: team salary for everything
    teams["PAYROLL_M"] += pd.Series(APRON_EXTRA).reindex(teams.index).fillna(0) / 1e6
    # every season's payroll, option years as the model expects them to go
    counted = y[~y["RESIGN"]].set_index(["BBR_ID", "SEASON"])["COUNTED"]
    allc = contracts.copy()
    allc["TEAM"] = allc["Tm"].replace(T.BBR_TEAM)
    allc = allc[allc["SEASON"] >= SEASON]
    keep = pd.Series(list(zip(allc["BBR_ID"], allc["SEASON"]))).map(counted.to_dict()).fillna(True).astype(bool).values
    allc = allc[keep]
    salaries = allc.groupby(["TEAM", "SEASON"]).agg(PAY=("Salary", "sum"), N=("Salary", "size"))
    salaries["PAY"] = salaries["PAY"] / 1e6
    mine = y[~y["RESIGN"]].copy()
    mine["name"] = mine["Player"].map(norm_name)
    pay_by = {k: dict(zip(g["SEASON"], g["Salary"] / 1e6)) for k, g in mine.groupby("name")}
    picks = None
    if curve is not None and odds is not None:
        from draft_picks import all_picks, carry_over
        picks = all_picks(curve, odds, years=3, carry=carry_over(proj))
    carry = None
    if curve is not None and odds is not None:
        from draft_picks import carry_over
        carry = carry_over(proj)
    return TradeContext(p, y, teams, title, proj, df_master, absences, picks, salaries, pay_by, dict(commitments or {}),
                        curve, odds, 0.6 if carry is None else carry)


def _legal(ctx, seller, buyer, salary, pay, sent=1):
    """Do the salaries match for both teams? (`pay`, `sent` players, goes to the seller, `salary` to the buyer)

    Above the first apron after the trade, no more than 100% back (taking more would hard-cap it there). A team that's
    hard-capped can't end above its apron, and sending two or more players (aggregating) hard-caps a team at the second."""
    roll = ctx.teams["PAYROLL_M"]
    for team, gives, gets, n in ((buyer, pay, salary, sent), (seller, salary, pay, 1)):
        after = roll[team] - gives + gets
        if after <= CAP_M + 1e-6:                     # under the cap after it: room absorbs it, no matching needed
            continue
        if gets > max_incoming(gives, after > FIRST_APRON_M) + 1e-6:
            return False
        caps = [FIRST_APRON_M] * (HARD_CAPS.get(team) == "first") + [SECOND_APRON_M] * (HARD_CAPS.get(team) == "second" or n > 1)
        if caps and (gets > gives or n > 1) and after > min(caps) + 1e-6:
            return False
    return True


def _packages(ctx, player, buyer, keep, offer, untradable, tax=True):
    star = ctx.row(player)
    seller = star["TEAM"]
    mine = ctx.players[ctx.players["TEAM"] == buyer]
    worth = pd.Series({k: ctx.value(k, buyer, tax=False) for k in mine.index}, dtype=float)
    blocked = {norm_name(k) for k in (*keep, *untradable)}
    stars = (set(mine["TALENT"].nlargest(KEEP_TOP).index) | set(mine.index[mine["TALENT"] >= star["TALENT"]])
             | set(worth[worth > PROTECT_M].index))
    stars -= {norm_name(k) for k in offer}
    pool = [k for k in mine.index if k not in blocked and k not in stars and mine.at[k, "SALARY_M"] >= MIN_SALARY_M
            and not mine.at[k, "ELSEWHERE"] and mine.at[k, "OUT_SHARE"] < 0.9]
    rows = []
    for n in range(0, MAX_OUT + 1):                                   # 0: he goes into cap room, nobody back
        for combo in combinations(pool, n):
            pay = float(mine.loc[list(combo), "SALARY_M"].sum())
            if not _legal(ctx, seller, buyer, star["SALARY_M"], pay, len(combo)):
                continue
            tax_b = ctx.cost(buyer, out=combo, into=[player]) if tax else 0.0
            tax_s = ctx.cost(seller, out=[player], into=combo) if tax else 0.0
            to_buyer = ctx.value_in(player, buyer, out=combo) - sum(worth[k] for k in combo) - tax_b
            to_seller = ctx.values_in(combo, seller, out=[player]) - ctx.value(player, seller, tax=False) - tax_s
            if -to_seller > MAX_PICKS_M:
                continue
            if _too_thin(ctx, buyer, combo, [player]) or _too_thin(ctx, seller, [player], combo):
                continue
            rows.append({"TEAM": buyer, "SENDS": ", ".join(mine.loc[list(combo), "Player"]) or "(cap room)", "SALARY_OUT_M": pay,
                         "SELLER_MIN_M": -to_seller, "BUYER_MAX_M": to_buyer, "ROOM_M": to_buyer + to_seller,
                         "BUYER_TAX_M": tax_b, "SELLER_TAX_M": tax_s, "_keys": combo})
    cols = ["TEAM", "SENDS", "SALARY_OUT_M", "SELLER_MIN_M", "BUYER_MAX_M", "ROOM_M", "BUYER_TAX_M", "SELLER_TAX_M", "_keys"]
    return pd.DataFrame(rows, columns=cols).sort_values("ROOM_M", ascending=False)


def _too_thin(ctx, team, out, into):
    """The trade leaves `team` under MIN_C_MINUTES of center minutes (and it wasn't already)."""
    if not any(ctx.center_minutes(team, out=[k]) < ctx.center_minutes(team) for k in out):
        return False                                                     # sends no one who plays center
    after = ctx.center_minutes(team, out=out, into=into)
    return after < MIN_C_MINUTES and after < ctx.center_minutes(team)


def _price(low, high):
    """SELLER_MIN_M and BUYER_MAX_M in words."""
    if high < low:
        return "no price works"
    if low >= 0:
        return f"buyer adds ${low:.0f}-{high:.0f}M in picks"
    if high <= 0:
        return f"seller adds ${-high:.0f}-{-low:.0f}M in picks"
    return f"even, or buyer adds up to ${high:.0f}M in picks"


def trade_fit(player, ctx, buyers=None, keep=(), offer=(), untradable=(), packages=1, simulate=8, sims=4000, tax=True):
    """Every buyer's best package for `player` (or its `packages` best), most ROOM_M first. See the module notes for the columns.

    keep: names no buyer sends. offer: names to allow even if they'd be protected. untradable: can't be moved yet (recently signed).
    simulate: how many of the top rows to run through the season projection (about three seconds each).
    tax: count each side's change in luxury tax and apron costs (BUYER_TAX_M / SELLER_TAX_M).
    """
    star = ctx.row(player)
    if norm_name(star["Player"]) in {norm_name(k) for k in untradable}:
        raise ValueError(f"{star['Player']} is in untradable")
    seller = star["TEAM"]
    if star["ELSEWHERE"]:
        print(f"⚠️ {star['Player']} plays for {seller} but is paid by another team: his salary here is the old contract's")
    parts = []
    for b in buyers or sorted(set(ctx.teams.index) - {seller}):
        g = _packages(ctx, player, b, keep, offer, untradable, tax)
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
    out["FLAG"] = [ctx.stopper_flags(t, seller, player, list(k)) for t, k in zip(out["TEAM"], out["_keys"])]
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


def _team_check(ctx, team, out_m, in_m, n_out):
    """'' if a team's side of a trade is legal, else why not."""
    after = ctx.teams.at[team, "PAYROLL_M"] - out_m + in_m
    if after <= CAP_M + 1e-6:
        return ""
    over = after > FIRST_APRON_M
    if in_m > max_incoming(out_m, over) + 1e-6:
        return (f"takes back ${in_m:.1f}M for ${out_m:.1f}M" + (" (over the first apron after: 100% at most)" if over else "")
                + f", at ${after:.1f}M")
    hard = HARD_CAPS.get(team)
    if hard and in_m > out_m and after > (FIRST_APRON_M if hard == "first" else SECOND_APRON_M) + 1e-6:
        return f"hard-capped at the {hard} apron, ${after:.1f}M after"
    if n_out > 1 and after > SECOND_APRON_M + 1e-6:
        return f"sends {n_out} players (aggregating) and ends over the second apron, ${after:.1f}M"
    return ""


def _sides(ctx, moves):
    """Per team: players out, players in, salary out and in ($M this season)."""
    sides = {}
    for name, to in moves.items():
        p = ctx.row(name)
        frm = p["TEAM"]
        if frm == to:
            raise ValueError(f"{p['Player']} is already on {to}")
        for t in (frm, to):
            sides.setdefault(t, {"out": [], "in": [], "out_m": 0.0, "in_m": 0.0})
        sides[frm]["out"].append(name)
        sides[frm]["out_m"] += float(p["SALARY_M"])
        sides[to]["in"].append(name)
        sides[to]["in_m"] += float(p["SALARY_M"])
    return sides


def trade(ctx, moves, picks=(), simulate=True, sims=4000, tax=True):
    """Any trade, between two teams or more: is each side legal, and what is it worth to each team ($M, today's cap dollars).

    moves: {player: the team he goes to}. picks: [(from team, to team, $M or Pick)]: a Pick (trade_machine) is valued
    with ctx.pick and checked against pick_ownership (sender holds it, not frozen, Stepien rule).
    Per team: PLAYERS_M (what it gets less what it sends, ctx.value without tax), TAX_M (what the trade saves it in tax,
    tax share and apron costs; negative: costs it), PICKS_M, NET_M (all three), and LEGAL ('' = fine, else why not).
    simulate: this season's projected wins and playoff odds with and without it.
    """
    sides = _sides(ctx, moves)
    from trade_machine import Pick
    checks, priced = [], []
    for frm, to, p in picks:
        if isinstance(p, Pick):
            checks.append((frm, to, p.team, p.year, p.rnd, p.which))
            p = ctx.pick(p.team, p.year, p.rnd, protect=p.protect, which=p.which)
        priced.append((frm, to, p))
    picks = priced
    if checks:
        from pick_ownership import check_picks
        for w in check_picks(checks, ctx.holdings()):
            print(f"⚠️ {w}")
    for frm, to, _ in picks:
        for t in (frm, to):
            sides.setdefault(t, {"out": [], "in": [], "out_m": 0.0, "in_m": 0.0})
    rows = []
    for team, s in sides.items():
        players = ctx.values_in(s["in"], team, out=s["out"]) - sum(ctx.value(n, team, tax=False) for n in s["out"])
        saves = -ctx.cost(team, out=s["out"], into=s["in"]) if tax else 0.0
        pk = sum(m for f, t, m in picks if t == team) - sum(m for f, t, m in picks if f == team)
        rows.append({"TEAM": team, "SENDS": ", ".join(ctx.row(n)["Player"] for n in s["out"]),
                     "GETS": ", ".join(ctx.row(n)["Player"] for n in s["in"]), "OUT_M": s["out_m"], "IN_M": s["in_m"],
                     "PAYROLL_AFTER_M": ctx.teams.at[team, "PAYROLL_M"] - s["out_m"] + s["in_m"],
                     "PLAYERS_M": players, "TAX_M": saves, "PICKS_M": pk, "NET_M": players + saves + pk,
                     "LEGAL": _team_check(ctx, team, s["out_m"], s["in_m"], len(s["out"]))})
    out = pd.DataFrame(rows)
    if simulate:
        with contextlib.redirect_stdout(io.StringIO()):
            before = project_season(ctx.proj, ctx.df_master, absences=ctx.absences, sims=sims).set_index("TEAM")
            after = project_season(ctx.proj, ctx.df_master, absences=ctx.absences, sims=sims,
                                   moves={ctx.row(n)["Player"]: t for n, t in moves.items()}).set_index("TEAM")
        for c, src in (("WINS_BEFORE", before["PROJ_W"]), ("WINS_AFTER", after["PROJ_W"]),
                       ("PLAYOFFS_BEFORE", before["PLAYOFFS"]), ("PLAYOFFS_AFTER", after["PLAYOFFS"])):
            out[c] = out["TEAM"].map(src).astype(float)
    bad = out[out["LEGAL"] != ""]
    if len(bad):
        print("⚠️ not legal as is: " + "; ".join(f"{t}: {w}" for t, w in zip(bad["TEAM"], bad["LEGAL"]))
              + ". third_team(ctx, moves) looks for a team to fix it")
    return out.round(2)


def third_team(ctx, moves, picks=(), teams=None, top=10, min_salary=1.0, max_add_m=10.0):
    """Ways to make a trade legal by adding a team: one more player (paid up to max_add_m) from a team in the deal goes to a
    third team, into its cap room or for one of its players (who goes to a team in the deal). The smallest fix first
    (ADDED_M: salary added to the deal), then the most total NET_M. The third team's NET_M is what it gains (negative: it
    would want that much in picks). No simulation, for speed: run trade() on the one you like."""
    sides = _sides(ctx, moves)
    deal = set(sides) | {t for f, to, _ in picks for t in (f, to)}
    moved = {norm_name(n) for n in moves}
    others = [t for t in (teams or ctx.teams.index) if t not in deal]
    pl = ctx.players[~ctx.players["ELSEWHERE"] & (ctx.players["SALARY_M"] >= min_salary) & (ctx.players["OUT_SHARE"] < 0.9)]

    def legal(sd):
        return all(_team_check(ctx, t, s["out_m"], s["in_m"], len(s["out"])) == "" for t, s in sd.items())

    rows = []
    for frm in sorted(set(sides)):
        for x in pl.index[(pl["TEAM"] == frm) & ~pl.index.isin(moved) & (pl["SALARY_M"] <= max_add_m)]:
            for third in others:
                options = [None] + [(y, to) for y in pl.index[(pl["TEAM"] == third) & (pl["SALARY_M"] <= max_add_m)]
                                    for to in sorted(set(sides))]
                for opt in options:
                    m = {**moves, x: third}
                    if opt:
                        m[opt[0]] = opt[1]
                    if not legal(_sides(ctx, m)):
                        continue
                    rows.append(m)
    if not rows:
        print("no third team found with one player each way")
        return pd.DataFrame()
    scored = []
    with contextlib.redirect_stdout(io.StringIO()):
        for m in rows:
            t = trade(ctx, m, picks, simulate=False).set_index("TEAM")
            extra = {k: v for k, v in m.items() if k not in moves}
            scored.append({"ADD": "; ".join(f"{ctx.row(k)['Player']} to {v}" for k, v in extra.items()),
                           "ADDED_M": sum(float(ctx.row(k)["SALARY_M"]) for k in extra),
                           "THIRD": [v for k, v in extra.items() if ctx.row(k)["TEAM"] in sides][0],
                           **{f"{k}_NET_M": t.at[k, "NET_M"] for k in t.index if k in deal},
                           "THIRD_NET_M": t.loc[[i for i in t.index if i not in deal], "NET_M"].sum(),
                           "TOTAL_NET_M": t["NET_M"].sum(), "_moves": m})
    out = (pd.DataFrame(scored).assign(_n=lambda d: d["ADD"].str.count(";"))
           .sort_values(["_n", "ADDED_M", "TOTAL_NET_M"], ascending=[True, True, False]).drop(columns="_n")
           .head(top).reset_index(drop=True))
    return out.round(1)
