"""The trade deadline, league-wide: who is buying, who is selling, who is available, and the trades that work for both sides.

    from trade_fit import *
    from trade_deadline import *
    ctx = trade_context(model, df_master, proj, absences=KNOWN_ABSENCES, curve=curve, odds=odds)   # once; about two minutes
    dirs = team_direction(ctx)                 # BUYER / MIDDLE / SELLER, with tax position
    avail = available(ctx, dirs)               # who sellers would move, and why
    deals = deadline_trades(ctx, dirs, avail)  # the best fair package for each available player, best first (a few minutes)
    deals = deadline_trades(ctx, dirs, avail, simulate=10)   # also play the season out with the top 10 (about 3s each)
    buyer_options(ctx, "GSW", dirs, avail)     # one team's best moves, the most wins added first

Who is buying (team_direction)
  BUYER   PLAYOFFS >= BUY_PLAYOFFS: a team that expects to be playing in April adds for now
  SELLER  TOP_10 <= SELL_TOP_10 (little chance of even the play-in) and outside the conference's top 10 today
          (CONF_RANK, by record): a team in the play-in race doesn't sell, whatever its projection (Dallas, 12-9 in Dec
          2026, projected 39 wins: MIDDLE, not a seller)
  MIDDLE  in between: could go either way, so it appears as a buyer for anyone, a seller of TAX_MOTIVE players, and
          within MIDDLE_SELL_DAYS of the deadline (DEADLINES) a seller of everyone but its MIDDLE_KEEP best players.
          Earlier in the season a team in the race doesn't sell (Dallas, December 2026). At past deadlines (deadline_backtest) MIDDLE teams moved picks like SELLERs (got
          net picks 44% of the time, paid 30%), not like buyers
  TAX_MOTIVE  over the tax line this season and not a BUYER: paying tax for a team that won't contend is the classic
          reason to dump salary at the deadline, whatever else it does
  OVER_TAX_M / NEXT_OVER_TAX_M  payroll minus the tax line, this season and next (negative: under it)

Who is available (available): players on SELLER teams, and on MIDDLE teams (over the tax, or within MIDDLE_SELL_DAYS
of the deadline), who are
  - 27 or older (VETERAN_AGE), or
  - on a contract ending this season or next (SHORT_YEARS): an expiring player is worth more to a contender now than to a
    rebuilder later, and a team that won't re-sign him gets nothing for him in July, or
  - worth less than nothing to their own team (a salary it would pay to move, TAX_MOTIVE teams especially).
  Left out: players YOUNG_CORE or younger (rebuilders keep them), a MIDDLE team's MIDDLE_KEEP best players, out for the
  season, paid by another team, and anyone a
  buyer wouldn't want (LEVEL below MIN_LEVEL: below a replacement-level rotation player).
  Also left out (paid_for=True): anyone his team traded a 1st for in the last PAID_FOR_DAYS (recent_acquisitions): a team
  that just paid for a player isn't flipping him, whatever the model says his contract is worth (Zubac and Bridges, 2026),
  unless he may be gone next summer: expiring, or an option next season either way (Anthony Davis 2026-27 can decline
  his player option; Dallas can decline Santi Aldama's team option if he keeps under-performing).
  Signing dates aren't known, so a player signed this season who can't be traded yet still appears: check.

Which trades work (deadline_trades): for each available player, trade_fit's best package from each buyer (BUYER and MIDDLE
teams), keeping the one with the most room for both sides once picks are priced the way real teams price them:
  - trade_fit's numbers (SELLER_MIN_M, BUYER_MAX_M, ROOM_M) are in the model's pick dollars. Past trades say real teams
    value picks below that: the side getting picks came out ahead by a median $9.5M on the model's numbers over all
    trades (trade_calibration), and by $15.5M in the six weeks before past deadlines (deadline_backtest; 90% interval
    9.5-19.4, 47 sides). So when picks go to the seller, it needs PICK_PREMIUM_M more in model dollars than break-even.
  - MARKET_ROOM_M = ROOM_M less PICK_PREMIUM_M when the seller needs picks. FAIR: MARKET_ROOM_M >= 0.
  - No star dumps: a star (LEVEL >= STAR_LEVEL) or his team's best player isn't given away with picks attached, however
    negative the model says his contract is. His seller asks at least break-even, so a buyer has to pay something.
  - Ranked by MARKET_ROOM_M: the value a trade creates for the two teams together, after the market's pick discount.
    TAX_SAVED_M is the part of it that is the two teams' tax and apron savings, BASKETBALL_M the rest (by="BASKETBALL_M"
    ranks on that: tax teams dumping salary otherwise crowd the top).
  - Each player is in one trade at most, so the list is a set of trades that could all happen together.
  The premium is a single median from about 300 trade sides; for small pick amounts it's too big, for big ones too small.
  It's a fit, not a forecast: no motives, no "who wants out", no fit on the court beyond the projection's wins.
"""
import contextlib
import io

import numpy as np
import pandas as pd

from nba_viz_utils import norm_name
from team_projection import project_season
from trade_fit import trade_fit

BUY_PLAYOFFS, SELL_TOP_10 = 0.60, 0.35   # buyer: playoff chance; seller: chance of the top 10 (play-in), and out of it now
VETERAN_AGE, YOUNG_CORE, SHORT_YEARS = 27, 24, 2
MIN_LEVEL = -1.5                 # rating; about a replacement-level rotation player
PICK_PREMIUM_M = 15.5            # deadline_backtest: median edge of the side that got picks at past deadlines (9.5 all year)
DEADLINES = {"2026-27": "2027-02-11"}   # NBA key dates (Thursday, 3 p.m. ET)
MIDDLE_SELL_DAYS = 45            # MIDDLE teams sell only this close to the deadline (deadline_backtest's window)
MIDDLE_KEEP = 3                  # a MIDDLE team's best players (by talent) aren't available: it may sell, not tear down
STAR_LEVEL = 1.5                 # rating; a star, or his team's best player, isn't given away (see deadline_trades)
BUYER_KEEP_AGE = 22             # buyers don't send their prospects this young for a deadline deal (keep_young)
PAID_FOR_DAYS = 365              # a player his team paid a 1st for this recently isn't available
OUT_FOR_SEASON = 0.9             # OUT_SHARE at which he's treated as out for the season


def team_direction(ctx):
    """Every team as a BUYER, MIDDLE or SELLER at the deadline, with its tax position. One row per team, most likely buyers first."""
    rows = []
    for team, t in ctx.teams.iterrows():
        pay = ctx.payroll(team)
        now, nxt = pay.iloc[0], pay.iloc[1] if len(pay) > 1 else pay.iloc[0]
        rows.append({"TEAM": team, "W": t["W"], "L": t["L"], "CONF_RANK": t["CONF_RANK"], "PROJ_W": t["PROJ_W"],
                     "PLAYOFFS": t["PLAYOFFS"], "TOP_10": t["TOP_10"], "RATING": t["RATING"],
                     "PAYROLL_M": now["PAYROLL_M"], "OVER_TAX_M": now["PAYROLL_M"] - now["TAX_LINE_M"],
                     "OVER_APRON1_M": now["PAYROLL_M"] - now["FIRST_APRON_M"],
                     "NEXT_OVER_TAX_M": nxt["PAYROLL_M"] - nxt["TAX_LINE_M"]})
    d = pd.DataFrame(rows).set_index("TEAM")
    seller = (d["TOP_10"] <= SELL_TOP_10) & (d["CONF_RANK"] > 10)
    d["DIRECTION"] = np.select([d["PLAYOFFS"] >= BUY_PLAYOFFS, seller], ["BUYER", "SELLER"], "MIDDLE")
    d["TAX_MOTIVE"] = (d["OVER_TAX_M"] > 0) & (d["DIRECTION"] != "BUYER")
    return d.sort_values("PLAYOFFS", ascending=False).round(2)


def _next_season(season):
    y = int(season[:4]) + 1
    return f"{y}-{str(y + 1)[2:]}"


def _years_left(through, season):
    """Contract seasons left, this one included."""
    return int(str(through)[:4]) - int(season[:4]) + 1 if isinstance(through, str) else np.nan


def recent_acquisitions(days=PAID_FOR_DAYS):
    """Players traded for in the last `days`, with how many 1sts the team that got him sent in that trade. From
    Basketball-Reference's trade pages: the saved history (trade_history) plus this season's page, fetched fresh."""
    from bbref_stats import _get
    from trade_history import load_trades, parse_page
    from trade_value import BBR_TEAM
    year = pd.Timestamp.today().year + (pd.Timestamp.today().month >= 7)
    tr = load_trades()
    try:
        cur = pd.DataFrame(parse_page(_get(f"https://www.basketball-reference.com/leagues/NBA_{year}_transactions.html"), year))
        tr = pd.concat([tr, cur], ignore_index=True).drop_duplicates(["TRADE_ID", "FROM", "TO", "KIND", "NAME", "PICK_YEAR"])
    except Exception as e:
        print(f"⚠️ this season's trades not available ({type(e).__name__}: {e}): only the saved history is used")
    tr = tr[tr["DATE"] >= pd.Timestamp.today() - pd.Timedelta(days=days)].copy()
    tr["FROM"], tr["TO"] = tr["FROM"].replace(BBR_TEAM), tr["TO"].replace(BBR_TEAM)
    firsts = tr[(tr["KIND"] == "pick") & (tr["ROUND"] == 1)].groupby(["TRADE_ID", "FROM"]).size()
    got = tr[tr["KIND"] == "player"].copy()
    got["FIRSTS_SENT"] = [int(firsts.get((t, team), 0)) for t, team in zip(got["TRADE_ID"], got["TO"])]
    got["name"] = got["NAME"].map(norm_name)
    return got.sort_values("DATE").drop_duplicates("name", keep="last")[["name", "NAME", "TO", "DATE", "FIRSTS_SENT"]]


def _days_to_deadline(today=None):
    from trade_fit import SEASON
    today = pd.Timestamp.today().normalize() if today is None else pd.Timestamp(today)
    return (pd.Timestamp(DEADLINES[SEASON]) - today).days


def available(ctx, dirs=None, paid_for=True, today=None):
    """Players sellers would move at the deadline, and why (see the module notes). Most valuable to the league first.
    today: the date to judge from (default: today); MIDDLE teams sell only within MIDDLE_SELL_DAYS of the deadline."""
    dirs = team_direction(ctx) if dirs is None else dirs
    from trade_fit import SEASON
    p = ctx.players.copy()
    p["DIRECTION"] = p["TEAM"].map(dirs["DIRECTION"])
    p["TAX_MOTIVE"] = p["TEAM"].map(dirs["TAX_MOTIVE"]).fillna(False).astype(bool)
    middle_sells = _days_to_deadline(today) <= MIDDLE_SELL_DAYS
    selling = (p["DIRECTION"] == "SELLER") | ((p["DIRECTION"] == "MIDDLE") & (middle_sells | p["TAX_MOTIVE"]))
    p["YEARS_LEFT"] = [_years_left(t, SEASON) for t in p["THROUGH"]]
    p = p[selling & ~p["ELSEWHERE"] & (p["OUT_SHARE"] < OUT_FOR_SEASON) & (p["AGE"] > YOUNG_CORE) & (p["LEVEL"] >= MIN_LEVEL)].copy()
    with contextlib.redirect_stdout(io.StringIO()):
        p["VALUE_TO_TEAM_M"] = [ctx.value(r["Player"], r["TEAM"]) for _, r in p.iterrows()]
    vet, short, burden = p["AGE"] >= VETERAN_AGE, p["YEARS_LEFT"] <= SHORT_YEARS, p["VALUE_TO_TEAM_M"] < 0
    # a MIDDLE team sells around its core, not the core: leave out its top MIDDLE_KEEP by talent
    top = ctx.players.sort_values("TALENT", ascending=False).groupby("TEAM").head(MIDDLE_KEEP).index
    p = p[(vet | short | burden) & ~((p["DIRECTION"] == "MIDDLE") & p.index.isin(top))].copy()
    p["WHY"] = [", ".join(w for w, on in (("veteran", v), ("expiring" if y == 1 else "short contract", s),
                                          ("costs his team more than he's worth", b), ("tax team", tm)) if on)
                for v, s, b, y, tm in zip(vet[p.index], short[p.index], burden[p.index], p["YEARS_LEFT"], p["TAX_MOTIVE"])]
    if paid_for:
        got = recent_acquisitions().set_index("name")
        k = p.index.to_series()
        from bbref_stats import fetch_contract_years
        c = fetch_contract_years()
        nxt = c[c["SEASON"] == _next_season(SEASON)].assign(name=lambda t: t["Player"].map(norm_name)).set_index("name")
        can_leave = (p["YEARS_LEFT"] <= 1) | k.map(nxt["OPTION"]).isin(["player", "team"])   # may be gone next summer: his team sells
        paid = k.map(got["FIRSTS_SENT"]).fillna(0).gt(0) & k.map(got["TO"]).eq(p["TEAM"]) & ~can_leave
        if paid.any():
            print("Left out, traded for with a 1st in the last year: " + ", ".join(
                f"{n} ({t}, {got.at[i, 'DATE']:%b %Y})" for i, n, t in zip(p.index[paid], p.loc[paid, "Player"], p.loc[paid, "TEAM"])))
        p = p[~paid]
    cols = ["Player", "TEAM", "DIRECTION", "AGE", "LEVEL", "SALARY_M", "YEARS_LEFT", "THROUGH", "VALUE_TO_TEAM_M", "WHY"]
    return p.sort_values("LEVEL", ascending=False)[cols].round(2)


def _is_star(ctx, a):
    """A star (LEVEL >= STAR_LEVEL) or his team's most productive player."""
    team = ctx.players[ctx.players["TEAM"] == a["TEAM"]]
    return a["LEVEL"] >= STAR_LEVEL or norm_name(a["Player"]) == team["TALENT"].idxmax()


def _best(ctx, a, buyers, keep, untradable, premium):
    """The available player's best package (most MARKET_ROOM_M) from any buyer, as a row, or None."""
    with contextlib.redirect_stdout(io.StringIO()):
        f = trade_fit(a["Player"], ctx, buyers=[b for b in buyers if b != a["TEAM"]], keep=keep, untradable=untradable,
                      simulate=0)
    if f.empty:
        return None
    if _is_star(ctx, a):                       # teams don't pay to give away a star: his seller asks at least break-even
        f["SELLER_MIN_M"] = f["SELLER_MIN_M"].clip(lower=0)
        f["ROOM_M"] = f["BUYER_MAX_M"] - f["SELLER_MIN_M"]
    f["MARKET_ROOM_M"] = f["ROOM_M"] - np.where(f["SELLER_MIN_M"] > 0, premium, 0.0)
    best = f.sort_values("MARKET_ROOM_M", ascending=False).iloc[0]
    tax = -(best["BUYER_TAX_M"] + best["SELLER_TAX_M"])          # what the two teams save in tax and apron costs together
    return {"Player": a["Player"], "FROM": a["TEAM"], "TO": best["TEAM"], "SENDS": best["SENDS"],
            "AGE": a["AGE"], "LEVEL": a["LEVEL"], "SALARY_M": a["SALARY_M"], "YEARS_LEFT": a["YEARS_LEFT"],
            "SELLER_MIN_M": best["SELLER_MIN_M"], "BUYER_MAX_M": best["BUYER_MAX_M"], "ROOM_M": best["ROOM_M"],
            "TAX_SAVED_M": round(tax, 1), "BASKETBALL_M": round(best["MARKET_ROOM_M"] - tax, 1),
            "MARKET_ROOM_M": best["MARKET_ROOM_M"],
            "MARKET_PRICE": _market_price(best["SELLER_MIN_M"], best["BUYER_MAX_M"], premium),
            "OTHER_BUYERS": int((f["MARKET_ROOM_M"] >= 0).sum()) - 1, "WHY": a["WHY"], "FLAG": best["FLAG"]}


def _prospects(ctx, teams):
    """Players BUYER_KEEP_AGE or younger on these teams."""
    p = ctx.players
    return tuple(p.loc[p["TEAM"].isin(teams) & (p["AGE"] <= BUYER_KEEP_AGE), "Player"])


def _names(sends):
    return {norm_name(n.strip()) for n in str(sends).split(",") if n.strip() and "(" not in n}


def deadline_trades(ctx, dirs=None, avail=None, premium=PICK_PREMIUM_M, simulate=0, sims=4000, keep=(), untradable=(),
                    fair_only=True, by="MARKET_ROOM_M", keep_young=True):
    """For each available player, the best package any buyer could send, with the market's pick discount applied. See the module notes.

    Each player appears in one trade at most: in rank order, a trade that needs a player already used (sent or received in
    a better one) is re-fitted without him. So the list is a set of trades that could all happen, not alternatives.
    by: the ranking. "MARKET_ROOM_M" (default) counts tax savings; "BASKETBALL_M" leaves them out (TAX_SAVED_M is the
    part of the room that is the two teams' tax and apron savings: a trade high only on that is a salary dump).
    simulate: play the season out with the top N trades (WINS_BEFORE / WINS_AFTER, PLAYOFFS_BEFORE / _AFTER for the buyer).
    keep / untradable: as in trade_fit (names no buyer sends / that can't be moved yet). fair_only: drop trades with MARKET_ROOM_M < 0.
    keep_young: buyers don't send players BUYER_KEEP_AGE or younger (prospects: Carter Bryant, Kingston Flemings)."""
    dirs = team_direction(ctx) if dirs is None else dirs
    avail = available(ctx, dirs) if avail is None else avail
    buyers = list(dirs.index[dirs["DIRECTION"] != "SELLER"])
    keep = tuple(keep) + (_prospects(ctx, buyers) if keep_young else ())
    skip = {norm_name(u) for u in untradable}
    rows = {a["Player"]: _best(ctx, a, buyers, keep, untradable, premium) for _, a in avail.iterrows() if norm_name(a["Player"]) not in skip}
    pending = sorted((r for r in rows.values() if r is not None), key=lambda r: -r[by])
    by_name = {a["Player"]: a for _, a in avail.iterrows()}
    used, final = set(), []
    while pending:
        r = pending.pop(0)
        if fair_only and r["MARKET_ROOM_M"] < 0:
            continue
        if norm_name(r["Player"]) in used:
            continue
        if _names(r["SENDS"]) & used:
            r = _best(ctx, by_name[r["Player"]], buyers, tuple(keep) + tuple(used), untradable, premium)
            if r is not None:
                pending.append(r)
                pending.sort(key=lambda x: -x[by])
            continue
        final.append(r)
        used |= _names(r["SENDS"]) | {norm_name(r["Player"])}
    out = pd.DataFrame(final)
    if out.empty:
        return out
    out = out.sort_values(by, ascending=False).reset_index(drop=True)      # a re-fitted trade can land above earlier ones
    out["WINS_BEFORE"] = out["TO"].map(dirs["PROJ_W"])
    out["PLAYOFFS_BEFORE"] = out["TO"].map(dirs["PLAYOFFS"])
    out["WINS_AFTER"] = out["PLAYOFFS_AFTER"] = np.nan
    for i in out.index[:simulate]:
        moves = {ctx.players.at[k, "Player"]: out.at[i, "FROM"] for k in _names(out.at[i, "SENDS"]) if k in ctx.players.index}
        moves[out.at[i, "Player"]] = out.at[i, "TO"]
        with contextlib.redirect_stdout(io.StringIO()):
            s = project_season(ctx.proj, ctx.df_master, absences=ctx.absences, moves=moves, sims=sims).set_index("TEAM")
        out.at[i, "WINS_AFTER"], out.at[i, "PLAYOFFS_AFTER"] = s.at[out.at[i, "TO"], "PROJ_W"], s.at[out.at[i, "TO"], "PLAYOFFS"]
    return out.round(2)


def _market_price(low, high, premium):
    """The price range in words, with the seller's ask raised by the market premium when it needs picks."""
    ask = low + premium if low > 0 else low
    if high < ask:
        return "no price works"
    if ask >= 0:
        return f"buyer adds ${ask:.0f}-{high:.0f}M in picks"
    if high <= 0:
        return f"seller adds ${-high:.0f}-{-ask:.0f}M in picks"
    return f"even, or buyer adds up to ${high:.0f}M in picks"


def buyer_options(ctx, team, dirs=None, avail=None, premium=PICK_PREMIUM_M, top=10, simulate=15, sims=4000, keep=(),
                  untradable=(), keep_young=True):
    """One team's best deadline moves: every available player it could fairly get, the trades that help it most first.

    Each available player's best package from `team` (trade_fit), with the market pick premium and the no-star-dump rule
    as in deadline_trades. The `simulate` fair trades with the most BASKETBALL_M are played out over the season and the
    list is sorted by FROM_PLAYER_W, the wins the incoming player adds: WINS_GAIN less FROM_SENDING_W, what sending the
    same players away for nobody would gain by moving their minutes to the rest of the roster (Golden State, Dec 2026:
    +2.1 wins from sending Niang and Will Richard anywhere, which made Ben Simmons look like a 2-win pickup).
    keep: players `team` won't send (its prospects too, keep_young)."""
    dirs = team_direction(ctx) if dirs is None else dirs
    avail = available(ctx, dirs) if avail is None else avail
    keep = tuple(keep) + (_prospects(ctx, [team]) if keep_young else ())
    rows = [_best(ctx, a, [team], keep, untradable, premium) for _, a in avail[avail["TEAM"] != team].iterrows()]
    out = pd.DataFrame([r for r in rows if r is not None and r["MARKET_ROOM_M"] >= 0])
    if out.empty:
        return out
    if not simulate:                                   # no projection runs: rank on the trade's basketball value
        return out.sort_values("BASKETBALL_M", ascending=False).head(top).round(2).reset_index(drop=True)
    out = out.sort_values("BASKETBALL_M", ascending=False).head(simulate).reset_index(drop=True)
    w0, p0 = dirs.at[team, "PROJ_W"], dirs.at[team, "PLAYOFFS"]
    for i in out.index:
        sent = {ctx.players.at[k, "Player"]: out.at[i, "FROM"] for k in _names(out.at[i, "SENDS"]) if k in ctx.players.index}
        with contextlib.redirect_stdout(io.StringIO()):
            s = project_season(ctx.proj, ctx.df_master, absences=ctx.absences, moves={**sent, out.at[i, "Player"]: team},
                               sims=sims).set_index("TEAM")
            alone = project_season(ctx.proj, ctx.df_master, absences=ctx.absences, moves=sent, sims=sims).set_index("TEAM") \
                if sent else None
        out.at[i, "WINS_GAIN"], out.at[i, "PLAYOFFS_GAIN"] = s.at[team, "PROJ_W"] - w0, s.at[team, "PLAYOFFS"] - p0
        # the same players sent for nobody: what the trade gains just by giving their minutes to the rest of the roster
        out.at[i, "FROM_SENDING_W"] = (alone.at[team, "PROJ_W"] - w0) if alone is not None else 0.0
        out.at[i, "FROM_PLAYER_W"] = out.at[i, "WINS_GAIN"] - out.at[i, "FROM_SENDING_W"]
        out.at[i, "WIN_R1"] = s.at[team, "WIN_R1"]
    out.attrs.update(team=team, wins=w0, playoffs=p0)
    return out.sort_values(["FROM_PLAYER_W", "WINS_GAIN"], ascending=False).head(top).round(2).reset_index(drop=True)
