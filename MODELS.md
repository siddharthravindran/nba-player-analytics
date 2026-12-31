# Predictive models and their algorithms

Written Dec 30, 2026 from the code itself (not from memory). File paths are relative to this repo.

## Player ratings

| Model | What it predicts | Algorithm | File |
|---|---|---|---|
| Player rating (O, D, overall) | Impact per 100 possessions | Ridge regression from box/tracking stats onto LEBRON (minutes-weighted) | `ratings/player_ranking.py` |
| Wins added | Wins a player adds | Least squares (OLS, no intercept) on LEBRON's own rating x minutes and minutes, applied to our ratings | `ratings/player_ranking.py` |
| Our RAPM (research, not live) | Plus-minus adjusted for teammates and opponents | Sparse ridge regression on possessions, each season shrunk toward 70% of the last | `ratings/rapm.py` |
| Rim points saved | Points a defender saves at the rim | Sparse ridge regression, offense as a control, on top of a 4-season prior | `pipeline/rim_saved.py` |
| Aging curve | Expected rating change at each age | Weighted least squares (quadratic) | `team/trade_value.py` |
| Availability | Chance of playing N of the remaining games | Beta-binomial (missed games come in clumps); parameters by method of moments, league-wide | `awards/awards.py` |

## Teams and games

| Model | What it predicts | Algorithm | File |
|---|---|---|---|
| Team ratings | Points better than average, adjusted for opponents and home court | Least squares on every game margin, early season pulled toward a roster-based prior | `team/team_projection.py` |
| Season projection, playoff odds | Final records, seeds, playoffs, title | Monte Carlo (10,000 simulated seasons) with a fitted "luck" term | `team/team_projection.py` |
| "What would it take" (teams) | What the seasons where a team hits a goal look like | Filters the same simulated seasons | `team/team_paths.py` |
| Win probability | Each team's chance at every play | Gradient-boosted trees (HistGradientBoosting), monotone in the score margin | `pipeline/win_prob.py` |

## Awards

| Model | What it predicts | Algorithm | File |
|---|---|---|---|
| MVP | Vote share and chance to win | Softmax over each season's candidates fitted to vote shares (L2 penalty), sharpness tuned | `awards/awards.py` |
| DPOY, ROY, Sixth Man, Clutch, MIP winner | Vote share and chance to win | Same softmax-on-vote-shares method | `awards/awards.py` |
| Coach of the Year | Vote share | Same softmax method | `awards/coaches.py` |
| All-NBA, All-Defense, All-Star, All-Rookie, MIP top 5 | Chance of making the team | Regularized logistic regression, each season held out once | `awards/awards.py` |
| MVP "what would it take" | The seasons a player wins | Monte Carlo (40,000 simulated rest-of-seasons) | `awards/paths.py` |

## Contracts, trades and picks

| Model | What it predicts | Algorithm | File |
|---|---|---|---|
| Market salary | What a player "should" be paid | LightGBM (gradient-boosted trees), averaged over 10 training runs | `salary/salary_market.py` |
| Trade value | Surplus over the rest of the contract | Projected wins x price of a win - salary (rating, aging curve, availability) | `team/trade_value.py` |
| Draft pick values | What each slot (1-60) is worth | Average realized surplus of past picks, rolling average + isotonic regression | `team/draft_picks.py` |
| Pick odds, owned-pick values | Each team's chance at each slot; swaps, protections | Monte Carlo (season sims + lottery, 20,000 runs) | `team/draft_picks.py`, `team/pick_ownership.py` |
| "As teams trade them" pick weight | How teams actually price picks | Regression on 222 real trades (0.10 as of Dec 30, 2026) | `team/trade_calibration.py` |
| Trade fit, deadline deals | Trades that work for both sides | Rules + search over packages; optional season sims | `team/trade_fit.py`, `team/trade_deadline.py` |

## Descriptive (groups or tests, not forecasts)

| Model | Algorithm | File |
|---|---|---|
| Offensive archetypes | K-means on play-type shares (with PCA) | `pipeline/archetypes.py` |
| "Follow the coach" test | Least squares on coaches who changed teams, bootstrap | `awards/coaches.py` |
| Role-fit test (team level) | Least squares, held out by season | `team/role_fit.py` |

Patterns: ridge and logistic regression with season-by-season holdouts do most of the work (small samples: 30 teams, ~15 award winners a season). Gradient-boosted trees only where data is plentiful (win probability, salaries).

## Notes on the terms

- **Sparse ridge regression.** "Sparse" describes the data: each possession row has 10 non-zero entries (5 offense, 5 defense) out of ~1,200 player columns, so it's stored and solved in a sparse format (`scipy.sparse`, `lsqr`). The method is ordinary ridge: least squares plus a penalty on large coefficients.
- **Priors.** Ridge normally shrinks toward 0; ours shrinks toward a prior (last season x 0.7 in RAPM, a box-score estimate in the box-prior version): subtract what the prior predicts, fit ridge on the rest, add the prior back. That minimizes errors^2 + lambda (rating - prior)^2. Bayesian in interpretation (same answer as a normal likelihood with a normal prior centered on the prior rating: the MAP estimate), but not full Bayesian modeling: one best estimate per player, no posterior distribution, and lambda is picked on held-out data.
- **Least-squares conversion.** Plain linear regression (OLS).
- **Beta-binomial.** A probability distribution, not a regression: games played out of n is binomial with p itself drawn from a Beta(alpha, beta), which widens the spread to match how injuries clump. Used for "chance he reaches 65 games."
