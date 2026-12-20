# NBA analytics → [nothingbutnumbers.net](https://nothingbutnumbers.net)

A live NBA site that predicts every award race and every team's final record, rebuilt automatically after every night
of games, with a weekly email. Everything on it comes from this repo: one data pipeline (2015-16 on, about 1,000 stats
per player-season), a set of models trained and tested on past seasons, and a static-site build that publishes itself.

**If you have two minutes, look at these three:**

1. **[A game page](https://nothingbutnumbers.net/games/2026-12-18-chi-sas.html)**: our own win-probability model run
   over every play of the game, the plays and runs that moved it most (each linked to its NBA.com video), and the
   stretch that swung it. One page for every game this season, rebuilt nightly. Code: `pipeline/win_prob.py`.
2. **[The trade machine](https://nothingbutnumbers.net/trade.html?a=MIL)**: values every contract and draft pick
   from today on, moves the wins with the players, and checks the CBA (salary matching, aprons, the Stepien rule). The
   Bucks' Dec 19 pick penalty was live in it the same evening. Code: `team/trade_machine.py`, `team/pick_ownership.py`.
3. **[The award races](https://nothingbutnumbers.net/)**: each race called four ways, with the model's record on
   seasons it never saw shown next to its numbers. Code: `awards/`.

**What's on the site:** the award races (MVP, Defensive Player, Rookie, Sixth Man, Most Improved, Clutch, Coach of the
Year, All-NBA, All-Star, All-Rookie, All-Defensive), each called four ways (our voter model, the betting market,
Basketball-Reference's tracker, and who has earned it); projected standings and playoff odds; a page per player and per
team; contract values; and a trade machine.

## Results on seasons the models never saw

Every vote model is tested one season at a time, with that season held out of training.

| Model | Held-out record |
|---|---|
| MVP | picked the winner 9 of 11 seasons; top three 11 of 11 |
| Sixth Man | winner 9 of 10 |
| Coach of the Year | winner 13 of 21; top three 19 of 21 |
| Defensive Player of the Year | winner 7 of 11; top three 9 of 11 |
| Rookie of the Year | winner 7 of 10; top three 10 of 10 |
| Most Improved | winner 6 of 10; top three 8 of 10 |
| All-NBA | 12.3 of the 15 real picks a season, over 11 seasons |
| All-Star | 19.8 of 24 |
| All-Rookie | 8.6 of 10 |
| All-Defensive | 6.9 of 10 |
| Team records (`team/team_projection.py`) | about 20 games in, misses final wins by 5.0 per 82, against 6.3 for current pace and 5.9 for point differential |
| Win probability (`pipeline/win_prob.py`) | trained on 2022-23 to 2024-25, tested on all 1,230 games of 2025-26: Brier 0.146 against 0.162 for score and time alone; every 10-point probability band within 3 points of how often teams actually won |
| Salary market model (`salary/`) | R² 0.845, MAE about $3.7M, out of time (train through 2021-22, test 2023-24 on) |

Clutch Player of the Year is only three seasons old (3 of 3), too few to mean much. The site shows each race's record
next to its numbers, and the [How it works](https://nothingbutnumbers.net/method.html) page has every season's result.

## How it runs

```
launchd, every 15 min from 7pm to 2:45am PT, plus a 4am backstop
  └─ pipeline/update_master.py --extras --after-final 60
       waits until an hour after the night's last game goes final, then:
       ├─ refreshes the season's stats (NBA stats API, Basketball-Reference) and checks them
       ├─ snapshots every award race and team projection, with the injury report and hand-set absences
       ├─ site/build_awards.py --publish: builds about 1,050 static pages and share cards, pushes to GitHub Pages
       └─ on Sunday nights, site/digest.py --draft: writes Monday's email and saves it to Buttondown as an unsent draft
```

- **Award races:** each vote model is a softmax over the season's candidates, trained on Basketball-Reference vote
  shares. Early in a season the inputs are projected to 82 games. Eligibility (the 65-game rule) and injuries are
  played out over the remaining schedule.
- **"Who deserves it":** nothing learned from voters; wins added from two player ratings, with outside stats as a check.
- **Market:** Polymarket's public prices, rescaled to sum to 100% so the market's margin is taken out.
- **Standings:** team ratings from point margin pulled toward a roster prior, then the rest of the season simulated
  10,000 times with injuries, returns and trades.
- **Win probability:** gradient-boosted trees on each play's state (time left, margin, who has the ball, and a pregame
  edge from each team's earlier games), monotone in the margin. Play-by-play for 5,330 games (2022-23 on) feeds it.
  On neutral courts (the NBA Cup final) it averages the game seen from both benches.
- **Win probability added:** each play's change in a team's chance to win, credited to the player who made it. It
  drives the "Lately" card on team pages (last 14 days), next to who's hotter or colder than his own season, counting
  only games he played. It credits shooters and rebounders, not the defender who forced the miss, and the card says so.
- **Player ratings** (`ratings/`): a ridge regression from box, tracking and play-type stats onto LEBRON; everything
  else builds on it.

## What running it live taught me

- **A missing history is a modeling problem, not a display problem.** Injury reports aren't archived, so the model
  only knew about them from the day I started saving them (Dec 9). Before that, a player sitting out counted as
  available, and every race jumped on Dec 9. I backfilled what could be rebuilt (the MVP jump went from 12.0 points to
  0.9), marked the date on the chart, and added a "date the timeline became public" to hand-set absences so recomputed
  days don't use news early.
- **Domain experts catch what reviews don't.** NBA fans found the bugs that mattered: a player shown at 20 minutes a
  game (projected minutes times availability, where fans expect minutes per game played), a team in the wrong colors,
  rankings that looked wrong until the page explained games missed. Two AI reviewers that went over the site missed all three.
- **Nightly jobs need to be idempotent and resumable.** An internet outage killed 12 days of a backfill midway and
  merged a half-converted history. The fix: back up before merging, a `--no-merge` mode, and a "last game night done"
  marker so reruns are safe.
- **Off-by-one dates hide in plain sight.** The "what changed last night" panel showed the previous night's box scores
  for days before anyone noticed: snapshots are dated by game night, and one query used the run date.
- **Two views of one number must come from one computation.** A game page's swing line used every play while its runs
  table used the thinned-out chart, so the same 19–6 run got two different start times. A reviewer caught it; both now
  come from the full play-by-play.
- **"Didn't play" is not "changed."** A first cut of the hot/cold card called a player's return from injury a new role.
  Comparing only games he played fixed it; the catch came from a fan.
- **Anything that can send, defaults to sending.** Buttondown's API sends a new email unless told otherwise, so the
  digest always asks for a draft and fails loudly if the reply says anything else.

## The code

| Folder | What it is |
|---|---|
| [`awards/`](awards/README.md) | The award models, voter and deserving, with season-by-season tests |
| [`team/`](team/README.md) | Season projection, trade value (backtested on every trade since 2020), trade machine, draft-pick values, pick ownership |
| [`salary/`](salary/README.md) | **Market Value**: a LightGBM model of how the league prices a player's profile, with SHAP explanations and a Streamlit app |
| [`pipeline/`](pipeline/README.md) | Data extraction (NBA stats API, Basketball-Reference, Polymarket), the nightly refresh, charting utilities |
| `ratings/` | The player rating model |
| `site/` | The static-site build, share cards, and weekly email |
| `launchd/` | The nightly schedule |

## Setup

```bash
pip install -r requirements.txt
```

Notebooks and scripts live at the repo root and start with `import nba_paths`, which puts every folder on the import
path; the modules import each other by name (`from awards import ...`). Data is in `data/`, API responses are cached in
`cache/` (not in git).

- `01_modeling.ipynb`: trains the salary model.
- `02_data_pipeline_exploration.ipynb`: the working notebook for everything else (kept out of git; its outputs are large).

Stack: Python (pandas, scikit-learn incl. HistGradientBoosting, LightGBM, SHAP), nba_api, Pillow for share cards, launchd, GitHub Pages,
Buttondown, GoatCounter.
