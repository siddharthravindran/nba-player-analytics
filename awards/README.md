# Awards

Two kinds of model for each award, kept side by side rather than blended, because they answer different questions:

- **Who voters will pick.** Trained on Basketball-Reference's vote shares since 2015-16 (Coach of the Year since
  2004-05), as a softmax over each season's candidates. Every season is predicted with that season held out. Early in
  a season the inputs are projected to 82 games, so November numbers don't read as a short season.
- **Who deserves it.** Nothing learned from voters: no reputation, team record or narrative for its own sake. Usually
  wins added so far, averaged over a LEBRON-based and a BPM-based rating, with an outside yardstick
  (Basketball-Reference's win shares or BPM) as a check. "Deserves" is a choice, not something past seasons can test.

| Award | Voters (held-out seasons) | Deserves |
|---|---|---|
| MVP | winner picked 9 of 11, in the top three 11 of 11 | `deserving_mvp`: total wins added, or `by="per_possession"`; `mvp_history` compares every past winner |
| Defensive Player of the Year | 7 of 11, top three 9 of 11 | `deserving_dpoy`: three defensive categories weighted equally (below); matches the winner 6 of 11 |
| Coach of the Year | 13 of 21, top three 19 of 21; the strongest input is the record against a preseason expectation from the roster | `deserving_coy`: margin beyond what the players' pre-season ratings explain |
| All-NBA, All-Star | `predict_allnba`, `predict_allstars` | `deserving_allnba`, `deserving_allstars`, `picked_vs_deserving` |
| Rookie of the Year | `fit_roy_model` | `deserving_roy`: wins added among rookies; matches the winner 7 of 10 seasons |
| Sixth Man | `fit_smoy_model` | `deserving_smoy`: wins added in games off the bench only |
| Most Improved | `fit_mip_model` | `deserving_mip`: climb in league stature (rank by wins added per game played, on a log scale) beyond what's typical for his year in the league, so a healthy season after a lost one isn't "improvement" and a sophomore gets credit only for out-climbing other sophomores. Measured from his last full season, so a year lost to injury is skipped; winners' median rank 2.5, 7 of 10 in the top three. `by="value"` (rise in wins at an 82-game pace) or `"per_possession"` |
| All-Defensive | `pick_all_defense` | `deserving_alldefense`: the same categories, defended FG% and activity measured within each position; 61 of 100 picks 2016-17 to 2025-26 match the real teams |

`award_history("roy" / "smoy" / "mip", ...)` lists every past winner next to who deserved it.

Each `fit_*` prints its season-by-season test; `.check` has the table and `.weights` what voters reward.

## Defense, for "who deserves it"

`defense_categories` scores every player on three categories, weighted equally: **advanced** (our defensive rating,
defensive BPM, defensive win shares per 48), **defended FG%** (opponents' FG% against their usual with him the closest
defender, FG% allowed at the rim, both shrunk by attempts) and **activity** (contests, deflections, charges per 36).
Tested against team defense (each team's players' scores from the season before, at this season's minutes, 300
team-seasons): advanced predicts it best (r 0.59), defended FG% next (0.42), activity 0.21. On/off is left out: a
single season of it repeats at only 0.29. Equal weights are a choice: the advanced stats alone put defensive
rebounders first (Jokic first for 2022-23); with all three he is out of the All-Defensive top ten in every season.
Early in a season the categories are blended with last season's. None of it knows who a player guarded.

## What follows the coach (`coaches.py`)

Coaches, mid-season changes and Coach of the Year voting are scraped from Basketball-Reference (2004-05 on).
`follow_the_coach` tests which team stats are the coach's: when a coach moves (57 moves), does his old team's level
show up at his new one, holding the new team's own last season? And when a team changes coaches (142 changes), does the
stat move more than roster turnover explains?

- **Style travels:** shot quality allowed (about 0.4 of it carries over), three-point rate, pace, where opponents shoot
  from, defensive rebounding.
- **Results don't:** offensive, defensive and net rating carry over about 0. Neither does the margin beyond what the
  players explain, which barely repeats year to year even under the same coach. So `deserving_coy` measures a team's
  season more than its coach, and says so.

`style_changes` ranks teams by how far their style moved between two seasons.
