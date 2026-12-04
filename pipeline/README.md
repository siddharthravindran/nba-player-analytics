# Pipeline

Data extraction and the charting utilities everything else is built on.

- **`nba_viz_utils.py`**: pulls the NBA stats API (box, advanced, tracking, play types, shot locations, hustle, clutch,
  on/off) into `df_master`, one row per player-season, with caching (`cache/`) and the chart helpers.
- **`pnr_defense.py`**: how teams and players defend the pick-and-roll (Synergy's defensive play types, plus a switch rate from the matchups). Synergy charged handler plays to the handler's defender through 2022-23, to the defender on the finish since.
- **`bbref_stats.py`**: Basketball-Reference: advanced stats, position shares (PG..C), contracts, the injury report, the MVP tracker.
- **`update_master.py`**: refreshes the season in progress, checks it and saves a backup. Scheduled nightly by
  `launchd/com.nbadatavis.update-master.plist`.

  ```bash
  python3 pipeline/update_master.py --extras      # from the repo root
  ```
- **`team_stats.py`**: team-level shot zones, play types and contested shots, both ends of the floor.
- **`inside_the_game.py`**: NBA.com's Inside the Game stats (shot difficulty, gravity, leverage, handle score, zone
  defense) into `data/inside_the_game/`, one file per stat and season. They start in 2025-26, so for now they're
  context, not model inputs; the nightly `--extras` run saves the season in progress so the history builds up.
- **`matchups.py`**: who guarded whom, from NBA.com's season matchups (2017-18 on, about 140,000 defender-offensive
  player pairs a season) into `data/matchups/`. `matchup_defense()` turns them into each defender's assignment
  difficulty (how dangerous the players he guarded were), the share of his time on opponents' top scorers, and points
  allowed against what those players scored on everyone else, adjusted for role (bigs get charged with rim finishes).
  `add_matchups(df_master)` writes them into the master (`MU_` columns, 2017-18 on), where the rating model uses them:
  they cut its defensive error against LEBRON by 1.5%, in all nine held-out seasons. The nightly run keeps the season
  in progress current. They didn't improve the All-Defensive vote model (75 of 110 spots either way), so it doesn't use them.
  The deserving All-Defensive teams do use them (`awards.py`, ASSIGNMENT: guards and forwards only).
- **`award_markets.py`**: the betting market's view of this season's awards (MVP, DPOY, ROY, sixth man, MIP) from
  Polymarket's public API, as each player's chance to win. The `deserving_*` award tables add it as `MARKET` and
  `MARKET_RANK` for the season in progress, and name the market's favorites they leave out. Each fetch is saved to
  `data/award_markets/` with its date, so the market's view through the season is kept.
- **`monthly_splits.py`**, **`player_profiles.py`**, **`archetypes.py`**: month-by-month splits, style profiles, and
  offensive roles clustered from play-type shares.
- **`ask_plot.py`**: ask for a chart in plain English.
