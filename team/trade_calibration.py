"""Price every completed trade with what the model knew at the time, and see where real trades disagree with it.

    from trade_calibration import *
    build_snapshots(df_master)                      # once, ~10 minutes: point-in-time contract values -> data/trade_snapshots.parquet
    sides, assets = price_trades(df_master, curve)  # one row per team per trade: what it got, what it gave, NET
    calibration_fit(sides)                          # which kinds of assets the model under- or overprices

curve: draft_picks.slot_values(model, df_master), what each pick slot is worth over the rookie deal.

How a side is priced (all as a share of the cap, then in $M at the cap of the trade's season)
  - A player (full=True, the default): build_snapshots' value from the season-end before the trade (everything refitted
    on that season and earlier): his whole remaining contract, title value and re-signing rights, as trade_value
    prices them. full=False: backtest.py's forecast instead (three seasons, no title value or re-signing rights).
    A trade during the season counts only the share of that season left.
  - A player traded on draft night: the value of the slot he was just picked at.
  - A pick: the slot curve over the slots the original team could land, from its record the season before the
    trade, mixed toward an average team by draft_picks' carry-over once per year ahead. Protections are ignored
    unless terms=True (Wikipedia's, via pick_terms_wiki).
  - Cash, draft rights to players abroad, trade exceptions: 0.
Unpriced players (no forecast: two-way and non-guaranteed deals, players abroad) count 0 and are counted in UNPRICED.

Two teams accepted every one of these deals, so a well-calibrated model should find them roughly even. A side the
model says lost again and again, for one kind of asset, is something teams value that the model doesn't.

Findings (Dec 2026; 348 trades from July 2020 to June 2026, 444 sides of two-team deals at least 75% priced)
  - Overall the model is unbiased: the median side is about even (+$0.0M) and about half "won", whatever the team's cap
    situation. But one side's NET has a typical error of ~$20M (RMS 19.6), so one trade's verdict is a rough read.
  - Picks: the model prices picks above what teams trade them for, relative to players. Sides that got $5M+ more pick
    value come out +$9.5M at the median and "won" 86% of the time; the payers mirror it. Ruled out: a contender premium,
    time discounting (the gap doesn't grow with years ahead), recorded protections, the price of a win, cap situation
    (the gap is the same under the cap, over it and in the tax), the shape of the slot curve (a "typical outcome" curve
    shrinks pick values but the gap only closes when picks are worth ~0, which can't be right), who pick-payers bought
    (younger, better rotation players on fair contracts, no reputation lag, and they played as projected), and tax
    savings (below), and protections: with Wikipedia's terms on 139 of 161 traded firsts (price_trades(terms=True),
    Dec 19, 2026) sides with $5M+ more pick value still come out +$9.5M at the median and "win" 84% (86% without),
    83% with swap rights at 30% or 0. Nor the slot curve: refit by season of the deal on ~11 drafts a year
    (draft_picks BY_YEAR) it barely moves (#35 $14M -> $12M), and weights by kind of pick come out alike (firsts
    0.07, seconds 0.08, draftees 0.29; young players -0.08, players 30+ 0.64). Salary dumps price near even (-$2.5M
    median, n=11). So it isn't picks: teams pay heavily for prime-age players on fair contracts, which this model
    values at about zero (a team over the cap can't buy those wins in free agency at the model's price of a win).
    Tested Dec 30, 2026, and it doesn't hold: priced as surplus + k x worth (worth = the wins part of his value), the
    222 trades give k = -0.02 for players 25-29 (90% -0.15 to +0.14), -0.11 for all ages; picks stay at 0.07-0.09, and
    no premium predicts held-out seasons better (RMS $12.6M without, $12.5-13.3M with). Least-absolute-deviation fits
    put k below zero too. The 102 sides that paid $5M+ in picks got $0 net player worth at the median; only 28% got
    more prime-age worth. So pick-payers weren't buying fair-contract prime players either; the picks gap is unexplained.
    Script: the Dec 30 scratchpad pa/fit.py.
    Stars (the user asked, Dec 30): a premium on the worth of players whose first-year worth was 20%+ of the cap (27
    players in 22 trades; 17 aged 25-29) comes out -0.12 (90% -0.32 to +0.01), prime stars -0.14; at 25%+ (13 in 12)
    -0.14. No held-out gain. Not because title value covers it: that is small for these stars (median $4M of $39M
    worth), and with it taken out the premium is still about zero (-0.06, 90% -0.29 to +0.10). Script: pa/title.py.
    Older trades (Dec 30, the user's idea): Basketball-Reference's 2018-19 and 2019-20 pages (data/trades_bbref_2018_2020
    .parquet, kept apart from load_trades; 2017-18 can't be priced, the rating model needs two earlier seasons) add 72
    trades, 294 in all, incl. Kawhi Leonard to TOR, Davis to LAL, George to LAC, Westbrook to HOU. Picks alone: 0.20 (90%
    0.06 to 0.36) on all 294, but by era 0.79 (2018-20, the summer-2019 star deals), 0.00, 0.15, 0.04 (2024-26): noisy,
    and the recent market is the low one, so PICK_MARKET_WEIGHT stays 0.08. Stars: the premium is negative on every
    cut (-0.24, 90% -0.28 to -0.16, all 294; -0.22 without Durant's injured sign-and-trade; -0.15 without summer 2019;
    title value out: -0.13). Teams paid less for stars than the model's surplus, not more. But stars are mostly bought
    with picks, so the star and pick weights trade off (with a star term the pick weight goes to ~0): the data can't
    say whether stars are overpriced or picks are. Script: pa/old.py, fit_all.py, star_all.py, robust_all.py.
    Are the pick values themselves too high? (Dec 30, two checks, 2018-26 trades; slots from BBR's "X was later selected"
    text matched to draft history, 353 of 758 traded picks.) (2) Projection: for 88 conveyed future firsts the value at
    the slot they landed in is 1.00x what price_trades projected at the time (90% 0.94-1.07; 0.88 for this year's
    pick, 1.21 for 3+ drafts out, small n); 256 seconds 1.19x (1.10-1.30). Projections aren't inflated. (1) Pick-for-
    pick trades (64 two-team deals of only picks and draftees): the team getting the best pick got 1.3x our value of
    what it paid (90% 1.05-1.5), so moving up costs less than the slot curve says, mostly in deals with seconds; the
    6 all-first deals come out 1.07. Neither explains picks at 0.08 of players. Left to check: the slot curve out of
    sample (fit on early drafts, scored on later ones) and the price of a win. Scripts: pa/picks.py, check1.py, check2.py.
    (3) Out of sample (check34.py): slot values fit on the 2012-16 drafts undershot 2017-22 (firsts 1.20x; top 5 1.53x,
    seconds 1.37x); fit on 2017-22 they overshoot 2012-16 (0.86x; top 5 0.65x). Picks 6-30 hold (0.96-1.12); the top 5
    and seconds swing with the draft class. DRAFTS (2015-22) leans on the strong 2017-22 classes, so top picks may run
    ~10-30% high. (4) Counting: draft_picks charges salary only in seasons a player is rated and floors negative
    worth at 0; charging the salary every season cuts firsts ~11% (0.165 -> 0.147 of the cap) and seconds ~24%, both
    changes ~15% / ~29%. Price of a win: one scale for players and picks fits x0.62 (222 trades) / x0.72 (294), but
    picks still need ~5% of that on top (check4a.py: pick multiplier = 1 + both coefficients). So nothing here comes
    near 0.08: the pick values may be 10-30% high at most, and teams discount picks well beyond that.
    Mitchell to CLE (Sep 2022): the model's read is that Cleveland shed Sexton's contract (-$32M) and paid in picks.
    Davis to the Lakers (2019) is before this data. Few star trades, so this rules out a big premium, not a small one.
    Script: pa/star.py.
  - Likely-lottery firsts (Dec 29, 2026; the user asked whether a projected top pick is worth more than 8%): split
    by a 50%+ chance of a top-14 slot when traded (47 such picks, in 21 of the 222 trades), they come out 0.06 (90%
    -0.06 to 0.16), other picks 0.09 (-0.11 to 0.23), so one weight stays (0.08). The model's slot curve already
    prices a top pick well above a late one; teams discount both about alike. Script: the Dec 29 scratchpad pk/fit.py.
  - Salary dumps into cap room: teams under the cap took on salary for far less than face value (-$13M median for the
    absorbers). trade_fit.ROOM_DISCOUNT now counts this season's salary absorbed into room at half.
  - Tax: counting the luxury tax a side saves (in-season trades only; an offseason dump changes the roster the tax is
    billed on) takes in-season tax teams that paid picks from -$15.7M to -$8.8M, and tax teams shedding $5M+ from
    -$5.3M to +$13.0M. trade_fit already counts the tax. It doesn't touch the picks gap elsewhere.
  - Payrolls rebuilt from this data are rough: salaries are per player per season, not per team (a buyout signing
    carries his old full salary), so single-trade tax numbers can be badly off; the direction holds.
"""
import contextlib
import io

import numpy as np
import pandas as pd

from bbref_stats import DATA_DIR
from nba_viz_utils import SALARY_CAP, norm_name

__all__ = ["build_snapshots", "price_trades", "calibration_fit"]

CAP_GROWTH = 0.07
SEASON_START, SEASON_END_DAY = (10, 20), (4, 13)       # regular season, roughly: Oct 20 to Apr 13


def _season(y):
    return f"{y}-{str(y + 1)[2:]}"


def _left_of_season(date, start_year):
    """Share of the trade season still to play: 1 in the offseason, falling to 0 at the end of the regular season."""
    open_, close = pd.Timestamp(start_year, *SEASON_START), pd.Timestamp(start_year + 1, *SEASON_END_DAY)
    return float(np.clip((close - date) / (close - open_), 0.0, 1.0))


SNAPSHOTS = DATA_DIR / "trade_snapshots.parquet"


def build_snapshots(df_master, starts=None, save=True):
    """Point-in-time contract values as trade_value would have given them at each season-end in `starts`: every
    remaining paid season (from the salary data, read as one deal while raises look normal, as in backtest.py),
    title value, and re-signing rights (at the max-tier rate: the market model isn't point-in-time). Rating model,
    aging, price of a win, availability refitted on that season and earlier. In that season's cap dollars (real
    terms, cap growing CAP_GROWTH). One row per (START, player, season ahead); RESIGN marks re-signing seasons."""
    import trade_value as T
    from backtest import STARTS, _contracts, _quiet
    from bbref_stats import name_key
    from nba_viz_utils import SEASONS
    from player_ranking import fit_rating_model
    from salaries import load_salaries
    starts = STARTS if starts is None else starts
    saved = {k: getattr(T, k) for k in ("REAL_TERMS",)}
    rows = []
    try:
        T.REAL_TERMS = True
        with _quiet():
            pay = load_salaries(save=False).drop_duplicates(["name_key", "SEASON"])
            beta, field = T.fit_title_odds()
        salary = pay.set_index(["name_key", "SEASON"])["Salary"].to_dict()
        last_paid = int(max(pay["SEASON"])[:4])
        for start in starts:
            ahead = [_season(y) for y in range(int(start[:4]) + 1, last_paid + 1)]
            known = df_master[df_master.index.get_level_values("SEASON") <= start]
            with _quiet():
                model = fit_rating_model(known, test_season=start, verbose=False)
                price = T.price_of_a_win(model, known)
                curve = T.fit_aging_curve(model, known)
                availability = T.fit_availability(known)
                level = T.current_level(model, known, availability=availability)
                first = T._first_seasons(T._regular_season(known))
            first.index = first.index.astype(str)
            years_in = {name_key(n): int(start[:4]) - first.get(str(p), 2000) for p, n in zip(level.index, level["Player"])}
            contracts = _contracts(pay, salary, start, ahead, years_in)
            if price is None or np.isnan(price):
                price = rows[-1]["PRICE"] if rows else 0.0436             # the first starts borrow a price (backtest does too)
            with _quiet():
                y, _ = T._years(model, known, CAP_GROWTH, contracts, price, curve, availability=availability,
                                title=(beta, field, T.TITLE_VALUE), market=None)
            y = y[(y["AHEAD"] > 0) & y["COUNTED"]]
            cap = SALARY_CAP[start] / 1e6
            for r in y.itertuples():
                rows.append({"START": start, "name_key": norm_name(r.Player), "Player": r.Player, "AHEAD": int(r.AHEAD),
                             "AGE": r.AGE, "RESIGN": bool(r.RESIGN), "WORTH": r.WORTH_M / cap, "TITLE": r.TITLE_M / cap,
                             "SALARY": r.SALARY_M / cap, "SURPLUS": r.SURPLUS_M / cap, "PRICE": price})
            print(f"{start}: {y['PLAYER_ID'].nunique():,} players, price of a win {price:.2%}", flush=True)
    finally:
        for k, v in saved.items():
            setattr(T, k, v)
    out = pd.DataFrame(rows)
    if save:
        out.to_parquet(SNAPSHOTS, index=False)
    return out


def _player_values(full=True):
    """Per (START, name_key) rows with AHEAD, SURPLUS (share of the cap), AGE and WINS_PART (the part that scales with
    the price of a win). full=True: build_snapshots' saved values (whole contract, title, re-signing); False: the
    backtest's (three seasons, no title or re-signing)."""
    if full:
        b = pd.read_parquet(SNAPSHOTS)
        b["WINS_PART"] = b["WORTH"]
        return b
    from backtest import load_backtest
    b = load_backtest()
    b = b[b["SETTING"] == "full"].copy()
    b["name_key"] = b["Player"].map(norm_name)
    b["SURPLUS"] = b["PRED_W"] * b["PRICE"] - b["SALARY"]
    b["WINS_PART"] = b["PRED_W"] * b["PRICE"]
    b["AGE"] = pd.to_numeric(b["AGE"], errors="coerce")
    return b


def _team_records(df_master):
    from awards import _regular_season
    d = _regular_season(df_master)
    return d.groupby(["SEASON", "TEAM_ABBREVIATION"])["W_PCT"].median()


def _pick_value(team, pick_year, rnd, start, records, curve, carry, lo=1, hi=30):
    """A pick's value (share of the cap), seen from the season-end `start`. lo/hi: the slots at which it conveys
    (protections); at other slots it's worth nothing here (a rollover to a later year isn't followed)."""
    season_end = int(start[:4]) + 1                       # the draft that season decided
    rec = records.get(start)
    slots = np.arange(1, 31)
    if rec is not None and team in rec.index:
        rank = int(rec.rank(method="first")[team])          # worst record = 1
        now = np.exp(-0.5 * ((slots - rank) / 3.0) ** 2)    # lottery and the season ahead blur the slot
        now /= now.sum()
    else:
        now = np.full(30, 1 / 30)
    ahead = max(pick_year - season_end, 0)
    keep = carry ** max(pick_year - season_end - 1, 0) if pick_year > season_end else 1.0
    p = keep * now + (1 - keep) * np.full(30, 1 / 30)
    vals = curve.loc[slots + (30 if rnd == 2 else 0), "VALUE"].to_numpy()
    vals = np.where((slots >= lo) & (slots <= hi), vals, 0.0)
    return float(p @ vals) * (1 + CAP_GROWTH) ** -ahead


def price_trades(df_master, curve, trades=None, carry=0.58, full=True, terms=False, swap_share=1.0):
    """One row per team per trade: RECEIVED / SENT (players, picks), NET in $M, and what's in it (ages, picks).

    terms=True: first-round picks get Wikipedia's terms (pick_terms_wiki): protected picks count only the slots at
    which they convey, and swap rights count swap_share of a full pick."""
    from draft_picks import _draft_history
    from trade_history import load_trades
    t = load_trades() if trades is None else trades
    if terms:
        from pick_terms_wiki import add_wiki_terms
        t = add_wiki_terms(t)
    vals = _player_values(full)
    by = {k: g for k, g in vals.groupby(["START", "name_key"])}
    records = {s: g for s, g in _team_records(df_master).groupby(level=0)}
    records = {s: g.droplevel(0) for s, g in records.items()}
    dh = _draft_history()
    dh["name_key"] = dh["PLAYER_NAME"].map(norm_name)
    drafted = dh.set_index(["name_key", "SEASON"])["OVERALL_PICK"].to_dict()

    rows = []
    for _, a in t.iterrows():
        y = int(a["SEASON_END"])
        start = _season(y - 2)                               # the last season finished before the trade
        left = _left_of_season(a["DATE"], y - 1)
        v, age, unpriced, kind, wins_part = 0.0, np.nan, 0, a["KIND"], 0.0
        if kind == "player":
            g = by.get((start, a["name_key"]))
            pick = drafted.get((a["name_key"], a["DATE"].year))
            if pick is not None and a["DATE"].month in (6, 7, 11):      # just drafted (the 2020 draft was in November)
                v, kind = float(curve.at[int(pick), "VALUE"]) if pick <= 60 else 0.0, "draftee"
                wins_part = v
            elif g is not None:
                w = np.where(g["AHEAD"] == 1, left, 1.0)
                v, age = float((g["SURPLUS"] * w).sum()), float(g["AGE"].iloc[0])
                wins_part = float((g["WINS_PART"] * w).sum())                  # the part that scales with the price of a win
            else:
                unpriced = 1
        elif kind == "pick":
            lo, hi = (int(a["CONVEY_LO"]), int(a["CONVEY_HI"])) if terms else (1, 30)
            v = _pick_value(a["PICK_TEAM"], int(a["PICK_YEAR"]), int(a["ROUND"]), start, records, curve, carry, lo, hi)
            if terms and a.get("WIKI_KIND") == "swap":
                v *= swap_share
            wins_part = v                                   # a pick's surplus is almost all wins (rookie pay is small)
        rows.append({"TRADE_ID": a["TRADE_ID"], "SEASON_END": y, "DATE": a["DATE"], "FROM": a["FROM"], "TO": a["TO"],
                     "KIND": kind, "NAME": a.get("NAME"), "VALUE": v, "WINS_PART": wins_part, "AGE": age, "UNPRICED": unpriced,
                     "ROUND": a.get("ROUND"), "CAP_M": SALARY_CAP.get(_season(y - 1), np.nan) / 1e6})
    m = pd.DataFrame(rows)

    sides = []
    teams =pd.concat([m[["TRADE_ID", "FROM"]].rename(columns={"FROM": "TEAM"}), m[["TRADE_ID", "TO"]].rename(columns={"TO": "TEAM"})]).drop_duplicates()
    for tid, team in teams.itertuples(index=False):
        g = m[m["TRADE_ID"] == tid]
        got, gave = g[g["TO"] == team], g[g["FROM"] == team]
        cap = g["CAP_M"].iloc[0]
        young = lambda x: x.loc[(x["KIND"] == "player") & (x["AGE"] <= 24), "VALUE"].sum()
        old = lambda x: x.loc[(x["KIND"] == "player") & (x["AGE"] >= 30), "VALUE"].sum()
        picks = lambda x: x.loc[x["KIND"].isin(["pick", "draftee"]), "VALUE"].sum()
        players = lambda x: x.loc[x["KIND"] == "player", "VALUE"].sum()
        sides.append({"TRADE_ID": tid, "SEASON_END": g["SEASON_END"].iloc[0], "DATE": g["DATE"].iloc[0], "TEAM": team,
                      "N_TEAMS": g[["FROM", "TO"]].stack().nunique(),
                      "GOT_M": got["VALUE"].sum() * cap, "GAVE_M": gave["VALUE"].sum() * cap,
                      "NET_M": (got["VALUE"].sum() - gave["VALUE"].sum()) * cap,
                      "PLAYERS_NET_M": (players(got) - players(gave)) * cap,
                      "PICKS_NET_M": (picks(got) - picks(gave)) * cap,
                      "YOUNG_NET_M": (young(got) - young(gave)) * cap,          # players 24 and under
                      "OLD_NET_M": (old(got) - old(gave)) * cap,                # players 30 and over
                      "FIRSTS_NET": int(((got["KIND"] == "pick") & (got["ROUND"] == 1)).sum()
                                        - ((gave["KIND"] == "pick") & (gave["ROUND"] == 1)).sum()),
                      "UNPRICED": int(got["UNPRICED"].sum() + gave["UNPRICED"].sum()),
                      "PRICED_SHARE": float(1 - (g["UNPRICED"].sum() / max((g["KIND"] == "player").sum(), 1)))})
    return pd.DataFrame(sides), m


def calibration_fit(sides, min_priced=0.75, two_team=True, boot=500, seed=0):
    """Revealed preference: how much teams value each kind of asset, per $ of model value, against prime-age players.

    If both teams accepted a deal, then by the teams' own values it was about even for each:
        MID + b_young * YOUNG + b_old * OLD + b_picks * PICKS ~ 0      (each the net received, in model $M)
    with prime-age players (25-29) as the yardstick (weight 1). Least squares over the trades' first sides (the
    other side is the same equation negated). b > 1: teams pay more for that kind of asset than the model does
    (b_young > 1 is a youth premium); b < 1: less. The interval is a bootstrap over trades.
    """
    s = sides[(sides["PRICED_SHARE"] >= min_priced)]
    if two_team:
        s = s[s["N_TEAMS"] == 2]
    s = s.sort_values("TEAM").drop_duplicates("TRADE_ID")                    # one side per trade
    s = s.assign(MID_NET_M=s["PLAYERS_NET_M"] - s["YOUNG_NET_M"] - s["OLD_NET_M"])
    X = s[["YOUNG_NET_M", "OLD_NET_M", "PICKS_NET_M"]].to_numpy(float)
    y = -s["MID_NET_M"].to_numpy(float)
    fit = lambda ix: np.linalg.lstsq(X[ix], y[ix], rcond=None)[0]
    coef = fit(np.arange(len(s)))
    rng = np.random.default_rng(seed)
    draws = np.array([fit(rng.integers(0, len(s), len(s))) for _ in range(boot)])
    names = ["YOUNG (24 and under)", "OLD (30 and over)", "PICKS (and draftees)"]
    out = pd.DataFrame({"WEIGHT": coef, "LOW_90": np.percentile(draws, 5, axis=0), "HIGH_90": np.percentile(draws, 95, axis=0)},
                       index=names)
    out.attrs["trades"] = len(s)
    return out.round(2), s
