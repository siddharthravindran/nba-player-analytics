# Team tools

- **`team_projection.py`**: every team's final record, as a rating from point margins pulled toward a prior built from
  the roster (players' ratings x minutes), with injuries, returns and trades played out over the remaining schedule
  10,000 times. How hard to pull toward the roster is fitted on past seasons frozen at the same point; at about 20
  games in, it misses final wins by 5.0 per 82 against 6.3 for the current pace and 5.9 for point differential.
  `project_season` also gives each team's chance of winning a first-round series (`WIN_R1`): the bracket after the
  play-in, best of seven with home court, at end-of-season ratings. Untested against past playoffs.
- **`trade_value.py`**: what a player should be worth over the rest of his contract, minus what he is owed: projected
  wins priced at what the league pays for a win, plus title odds and re-signing rights.
- **`trade_fit.py`**: which teams make sense for a player and what each could send, under salary matching, cap room and
  the aprons. **`trade_machine.py`**: what each team gives and gets in a deal, with a rough salary check.
- **`draft_picks.py`**: what each pick slot has been worth, and this season's lottery odds, in the same dollars.
- **`pick_ownership.py`**: who holds which pick through 2033, swaps, protections and "least favorable of" picks included,
  each valued by simulating every team's slot. The trade tools use it to value a held pick (`Pick("PHX", 2027, which=0)`)
  and to warn when a team sends a pick it doesn't hold, a frozen pick, or breaks the Stepien rule (no 1st two drafts
  running).
- **`trade_history.py`** / **`trade_calibration.py`**: every completed trade from Basketball-Reference (July 2020 to
  June 2026), priced with what the model knew at the time. See [Trade calibration](#trade-calibration).
- **`deadline_backtest.py`**: trade_deadline's rules against the 2021-2026 deadlines (who sold, who bought, who was
  moved, what picks cost then). Direction is a weak forecast; the pick premium is if anything larger at the deadline.
- **`role_fit.py`**: does lineup fit (a point-of-attack defender, hidden defenders, small ball) move team margins beyond
  the players' ratings? Not measurably, 2017-18 to 2025-26: the matchup cost of a lineup stays a note, not a number.
- **`team_identity.py`**: one team at a glance: what it does a lot and rarely (style, marking what follows the coach),
  what it's best and worst at, and how it guards the pick-and-roll, team-wide and per big (who switches, who drops).
  Puts together team_stats, coaches and pnr_defense.
- **`frozen.py`**: dated copies of the forecasts, never edited, to grade after the season.
- **`standings_convergence.py`**: when do the standings settle?

## Pick ownership

```python
from pick_ownership import *
hold = pick_holdings(curve, odds, proj)       # one row per pick held: TERMS (RealGM's words), READ_AS, STATUS, VALUE_M, CONVEYS
team_picks("PHX", hold)                       # one team's; WHICH numbers its picks within a draft
stepien("PHX", hold, sent=[2027, 2029])       # '' = legal
```

- **Data:** `data/pick_ownership_realgm.json` is a saved copy of
  [RealGM's future-drafts table](https://basketball.realgm.com/nba/draft/future_drafts/team) (the `fetched` date is in the file).
  RealGM refuses scripted requests, so it's refreshed by hand after trades: open the page in a browser, collect each team
  table's rows (team, year, first-round cell, second-round cell, line breaks joined with " | "), and save them in the same format.
- **Reading the terms:** each clause becomes an expression over the teams' slots: a team's pick (with protected ranges),
  the k-th most or least favorable of several, or a swap. Of 216 first-round holdings, 200 parse as written; 14 are
  approximate (a condition dropped, or a hand-written stand-in in `OVERRIDES` for the 2028 BKN-NYK-PHX-WAS chain and
  the 2029 CHA-MIN-PHX one); 2 aren't parsed and carry no value. `COUNT_OK` flags cells where the parsed count differs from
  RealGM's.
- **Approximations:** each team's slot is drawn on its own (two teams can share one in a draw; it averages out), each
  draft is valued separately (a protected pick that rolls over isn't followed, so "if not already settled" picks are
  counted in every year they might convey), and the Stepien check counts protected picks as held.

`trade_value.py` forecasts what each contract is worth to a
team: the player's projected wins, priced at what the league pays for a win, minus what he is owed (plus title
odds and re-signing rights, which this test leaves out). A forecast like that can't be checked today, so `backtest.py`
makes it in the past, where the answer is known.

**Method.** Stand at the end of each of six seasons (2019-20 to 2024-25). Refit the rating model, aging curve, price
of a win, minutes, rookie growth and availability on that season and earlier. Project every contract up to three seasons
ahead, then compare with the wins each player actually produced, priced the same way. That gives 2,405 contract
forecasts covering 675 players.

![Predicted and actual surplus by tenth of predicted surplus](../docs/backtest_calibration.png)

| | Trade value | Last season repeated | Salary alone |
|---|---|---|---|
| Correlation with actual surplus | **0.67** (0.61 to 0.72) | 0.57 (0.50 to 0.63) | 0.19 (0.06 to 0.33) |
| Surplus error (RMSE) | **$19.8M** | $24.0M | |
| Wins error, 1 / 2 / 3 seasons ahead (RMSE) | **1.48 / 1.84 / 2.05** | 1.68 / 2.16 / 2.42 | 1.90 / 2.23 / 2.38 |

- **"Last season repeated" is the fair baseline:** it assumes every player keeps producing what he just did. Trade value
  beats it in all six years. The gap in correlation is 0.10 (95% range 0.07 to 0.14).
- **The dollars are close on average.** The best tenth was predicted at $38M and produced $36M; the worst tenth, -$37M
  and -$30M, so it is somewhat harsh on bad contracts. 87% of the best tenth paid off, against 12% of the worst.
- Ranges are 95%, from resampling players, because the same player appears at several starting points. The wins column
  for salary alone is a straight line fitted to the test itself, which flatters it.

**Biggest misses** (surplus over the seasons tested, at most three)

| Too low | Predicted | Actual | Too high | Predicted | Actual |
|---|---|---|---|---|---|
| Gilgeous-Alexander, 2021-22 | -$16M | $178M | Simmons, 2020-21 | $11M | -$126M |
| Gilgeous-Alexander, 2022-23 | $53M | $191M | Morant, 2022-23 | $29M | -$95M |
| Jokic, 2019-20 | $69M | $189M | Embiid, 2022-23 | $20M | -$102M |
| Garland, 2019-20 | -$32M | $77M | Robert Williams III, 2021-22 | $78M | -$27M |

- **Breakouts and superstars come in too low:** the model expects average growth.
- **The big overestimates are mostly players who barely played.** Of the 100 largest one-year misses among players at 24+
  minutes a game, 47 were too high, and 40 of those played under half their games. Adding more games-played history to
  the forecast did not help on held-out seasons, so there is no easy fix in the data used here.
- **Not every addition helped.** Projecting changes in minutes leaves the error unchanged ($19.8M with, $19.6M without).
  Rookie growth brings rookies' average closer ($12.8M predicted against $15.6M; $9.7M without it) but overshoots the
  five best-rated rookies each year ($54M against $48M).

**Limits**

- There are no historical contracts in the data, only salaries. A salary that continues at normal raises is treated as
  the same deal, which uses later seasons and favors players who stayed useful.
- Outcomes come from the same family of rating model, so a blind spot in the rating is invisible here.
- Parameters are refitted as of each date, but the model was designed by someone who had seen these seasons.
- The two earliest starts lack the history to price a win and borrow the next one's price.
- It tests season-end forecasts, not early-season ones.

Hindsight in the design can only be ruled out by forecasting ahead. `frozen.py` saves a dated copy of the award, win-total and
trade-value forecasts each week of 2026-27 in `data/frozen/`, never edited, to be graded after the season.

```python
from backtest import *
bt = run_backtest(df_master)          # ~10 minutes; df_master is the full player-season table (the copy in this repo is out of date)
backtest_summary(bt)
carried_forward(bt, df_master)
calibration_chart(bt, "docs/backtest_calibration.png")
```


## Trade calibration

Two teams agreed to every completed trade, so a well-calibrated trade model should find them roughly even. `trade_calibration.py`
prices 348 trades (July 2020 to June 2026) with point-in-time contract values: everything refitted at the season-end
before the trade, whole contracts, title value and re-signing rights, as `trade_value` would have priced them then.

| Sides of two-team trades (444) | Median NET | Model says "won" |
|---|---|---|
| All | +$0.0M | ~50% |
| Got $5M+ more pick value | +$9.5M | 86% |
| Under the cap, took on $10M+ salary | -$13.0M | 21% |
| Tax team, paid picks in season (with tax saved) | -$15.7M (-$8.8M) | 4% (29%) |

- **No overall bias, but noisy:** one side's NET is typically off by ~$20M, so read a single verdict as rough.
- **Picks are priced above the market, relative to players, by about $9M per pick-heavy trade.** Nothing measurable
  explains it: not the team's cap situation, contender status, time, the slot curve's shape, tax, or who was bought.
  What's left is unrecorded protections and teams paying for fairly paid good players, which the model values near zero.
  The pick curve is unchanged; treat a verdict that hinges on picks with that in mind.
- **Cap room is cheap:** teams under the cap absorbed salary for far less than face value, so `trade_fit` now counts
  this season's salary taken into room at half (`ROOM_DISCOUNT`).
- **Tax relief explains deadline dumps:** with the tax saved counted, tax teams shedding salary in season come out ahead
  (+$13.0M median). `trade_fit` already counts tax.

```python
from trade_calibration import *
build_snapshots(df_master)                     # ~10 minutes, saves data/trade_snapshots.parquet
sides, assets = price_trades(df_master, curve)
```
