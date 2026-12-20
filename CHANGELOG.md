# Changelog: Nothing But Numbers

What changed on [nothingbutnumbers.net](https://nothingbutnumbers.net), newest first, in plain English.
Code-level detail is in the git history; this is the readable version.

## Dec 20, 2026
- **Projected standings now give a little credit for winning close games.** Teams whose record runs ahead of their point margins (the 76ers are 19–9 while being outscored; the Lakers 22–6 at +5.8 a game) keep 10% of that edge going forward, the share that best predicted final records over 10 past seasons (more than that made predictions worse: close-game records are mostly luck once the roster is known). Philadelphia and the Lakers rose about a win; the Clippers, Raptors and Thunder dipped about half a win.
- **Player pages show height, weight and position** next to team and age ("The Celtics, age 29, 6-1, 212 lbs, guard"), from NBA.com's player index, refreshed weekly.
- **"Why it moved" only names injuries that matter.** A player's return or absence is listed as a reason for a standings move only if he's expected to play 10+ minutes a game (Bronny James coming back was listed as a reason for the Lakers' rise).
- **Injury updates count the same day.** Changing a player's expected games out now shows on the next daytime update, even when the injury was first entered the night before (Scottie Barnes: out 5 more games, hyperextended right knee).
- **Clearer search results:** player pages are titled "Stats, Contract & Ratings", Players is "Best NBA Players Right Now", and the search snippet starts "Jrue Holiday plays for the Trail Blazers, age 36…".

## Dec 19, 2026
- **Muse evening fixes:** the Bucks page now has a League penalty box and Trent's Contracts row says why his deal ends this season; game pages' runs table now uses every play (it disagreed with the swing line on Hawks–Nuggets); multi-season Players pages get a name search, explain the dashes, and fix the 2-season Wins tooltip; Lately says what "before" means and no longer names the same player twice; "What it changed" says injury news counts too.
- **"Watch on NBA.com" now opens the exact play's video** (NBA.com's free sign-in), not the quarter's play-by-play.
- **New: "Lately" on every team page.** The last 14 days: who added the most win probability (from our model, play by play), and who's heating up or cooling off against his own season, counting only games he played.
- **New: Last 2 seasons** joins This season and Last 3 seasons on Players. Players who have stepped away for good (Porziņģis) are left out; injured players show how many games they've played this season, under their current team.
- **Bucks penalties (Gary Trent Jr. cap circumvention):** Milwaukee's own 2031 and 2032 1sts removed; Trent's contract now ends this season, with the rest of the original deal kept on the Bucks' cap as dead money.
- **New: player rankings over the last three seasons.** A "This season | Last 3 seasons" switch on Players. Each season counts by minutes, the latest extra by age (6× for 23 and under, 2× for 24–31, 3× for 32+, the mix that best predicted the next season).
- **New: a page for every game.** The chart and swing, the five plays that moved win probability most (each with a link to that quarter's play-by-play on NBA.com, where the play has its video), the three biggest runs, largest leads, lead changes and ties, and each team's projected wins before and after. Every game box links to it ("Full game"), and the biggest play links to NBA.com.
- **Game boxes say what win probability is** (each team's chance to win at every moment, from our model) and name the winner's **biggest play**: "Powell 26' 3PT Pullup Jump Shot, Q4 0:49: puts the Bulls up 108–105, Bulls 33% → 64%."
- **Nav: "Trade machine" is now "Trades"**, to give the row room (the page keeps its name). The homepage's last-night line jumps straight to that game's card.
- **Games is in the main nav** (second, after Awards), and the homepage's What changed strip links last night's biggest comeback to it. Each swing now names who drove it: "Led by Powell (7 pts, 1 stl), Jones (3 pts, 2 ast) and Giddey (2 pts, 2 ast)."
- **Skill pages: the heading says what's on screen** ("All 311", or "1 of 311 match 'davis'") when you search or show all.
- **Contracts: Paid / yr and Worth / yr are defined under each table's heading** (this season → the average per season after it), not only in the notes below.
- **Latest games: the NBA Cup final gets its night** (Dec 11, Celtics–Spurs), tagged and charted with no home-court edge; it still counts in no standings or season stats. Each past night's page now shows only its own date up top.
- **Coach of the Year records now count the latest night.** The table, its pace line and the nightly odds were one game behind (Memphis showed 19–9, not 19–10).
- **Latest games: a "How to read it" line** (which way the line runs, why a strong team can stay favored while trailing, what counts as an upset and how games are ordered), and the final buzzer now reads 100% instead of topping out at 94–99%.
- **Standings moves say "now out N more games"** instead of "out N games", so a new absence doesn't read as games already missed.
- **New: Latest games, with every night this season.** Every game from the latest night, comebacks and upsets first: the final score, who was favored at tip, a win-probability chart (hover or tap for the score and chance at any moment), and the swing, the stretch of up to six minutes that moved the odds most. Each team page now opens with its last game the same way. The win-probability model is our own, built from NBA.com play-by-play (score, time left, who has the ball, each team's form before tip), trained on 2022-23 to 2024-25 and checked on 2025-26: teams it gave 75% won 76% of the time. Previous/next links and an "Any night" menu reach every game night since opening night, each on its own page.
- **Skill pages: find any player, or show everyone who qualifies.** A search box and "Show all" above each ranking (the top 25 still show first), and the # column now follows the sort.
- **Projection moves read the right way round.** A team that rose after a win with two players newly out now says "won, despite X and Y out", instead of listing the injuries as if they were why it rose.
- **"Standings projection" is now "Projected standings"** everywhere (nav, page title, headings).
- **News between nightly runs counts right away in the standings.** An absence set after the nightly run (Ajay Mitchell, out for the season) now goes into the next daytime publish: projections, playoff and title odds, contract values. Award odds still update at night.
- **Award chart: no empty space under the chart in the long deserving views** (All-Star, All-NBA and the other team races). When the list beside the chart runs long, "Since …" (the week's climbs and drops) moves under the chart, in two columns.
- **Standings: the 80% range reads "51 to 64" under "Win range"**, so it no longer looks like a win–loss record next to Now and Projected.
- **Nav: a small ▾ next to Teams** on devices with hover, so it's clear that menu opens (it's the only one with sub-pages).
- **Award models: a team's games this season come from NBA.com's team table**, not its busiest player's games played
  (Orlando: 26, not 25). Games-played share for players on such teams drops slightly. From tonight's run.
- **Muse pass 3:** Coach of the Year records from NBA.com's team table (Basketball-Reference's coaches page ran a game
  behind); lineup rankings drop groups with a player since traded or waived; "Swaps in the 10" for 10-player teams; All-Star
  games-missed text uses the team's real games; the first one out gets a row; one rounding rule for percentages (tables now
  match the charts); What changed says "(any team)" for team awards; a player dropped from the out list reads "no longer
  listed out", not "back".
- **Nightly site check** (pipeline/health.py check_site): warns when a page isn't through the same day as the rest, an
  award chance on a player/team page differs from the saved data, a contract value differs between a player page and
  Contracts, a player is on two rosters or his page names another team, or a nightly data file stopped updating.
- **Finishing headline** claims what it ranks ("adds the most points finishing at the rim"); play-style changes read
  "SDs of change"; Porziņģis's Owed hover says the salary is withheld (Muse).
- **Skill pages:** the line under each play-type headline says which plays count ("on drives he finishes himself",
  "on pick-and-rolls he finishes as the ball handler"...), not only the table intro (Muse).
- **Team rosters:** a visible note under the table on re-sign rights, option years and what a dash means (Muse).

## Dec 18, 2026
- **Award charts show the whole season again** (from Nov 2). A 40-day window from the first build had started cutting off
  early November, so Wembanyama passing Dončić on Nov 8 had dropped off the chart.
- **Players table: the rank number follows the sorted column** (ties share a rank), instead of staying in per-82 order.
- **Team-award deserving charts name everyone safely above the bubble** ("Also in, ranked 1st-7th: ...").
- **Phone nav:** Players now sits before Trade machine (Awards, Teams, Players, Trade machine, then the rest).
- **Deserving numbers under the ranks** on every award table: wins added (MVP, All-Star, All-NBA, All-Rookie), bench wins
  (Sixth Man), defensive wins (DPOY, All-Defensive, two decimals), wins beyond the roster (Coach), and league rank before ->
  now (Most Improved). Clutch already showed its number.
- **Sixth Man voter model counts spot starts.** Share of games started is now an input (weight -0.35): top-3 finishers
  who started a third of their games all came second. Held out over 10 seasons the winner's chance rises from 62% to 69%.
  Cam Spencer (10 starts in 29) 82% -> 65%, Jrue Holiday 4% -> 13%. Tonight's saved odds restated, so tomorrow's changes
  show games, not the model change.
- **Trade machine: trade exceptions.** All 57 live traded player exceptions (capsheets.com, Dec 18) now count: one takes in a
  player whose salary fits, outside matching, for a team ending at or under the first apron. Post-trade cap figures for
  Gordon (LAC, with his trade bonus) and Derrick Jones Jr. (DEN, $10.83M; Basketball-Reference had $10.48M, which made the
  real Gordon trade fail our check by $188K).
- **"n/a" value hover** says why: no season at 10+ minutes a game, the cutoff for a player rating (Bronny James).
- **Muse fixes:** a contract's Value hover says how much of it is the team's rights to re-sign him; roster players with no
  valued contract show their salary and "n/a" (too few minutes to value) or "Two-way" (no salary listed); share images:
  room under the headers on 15-row standings, bigger notes and "Change (SDs)" with a line on what an SD is on play style.
- **Fix:** team pages and the homepage's Your team card showed only MVP, All-NBA and All-Star chances since Dec 17: a
  second list named TEAM_RACES (races where team wins matter) replaced the team pages' list. Renamed it WIN_RACES; DPOY,
  All-Defensive, ROY, Sixth Man, Most Improved, Clutch and All-Rookie are back (Dyson Daniels: All-Defensive 83%).
- **Standings on phones and tablets:** East / West buttons show one conference at a time (the followed team's the first
  time, then the last picked). Desktop still shows both side by side.
- **Team pages: Strengths and weaknesses** card up top: offense, defense and net rating ranks, then its four best and four
  worst ranks across play types, shot zones, open shots allowed and the four factors (at most two of a kind; rare plays
  and little-used zones left out). In the jump links as Strengths.
- **Teams:** the hub is gone (it repeated the standings). Teams in the nav opens Standings; teams.html redirects there.
- **Teams: Shot profile** (shots.html): where every team's shots come from (rim, paint, mid-range, corner three, above the
  break) by share, FG% and points per shot, and how open they are (nearest defender), offense and defense, sortable.
  The heatmap is now a shared component (heat_card).
- **Projection moves:** a player still out whose expected absence grows or shrinks (beyond the day's countdown) is now named
  ("Kawhi Leonard now out 36 more games (was 11)"), not "results around the league". The homepage strip links to the
  projection moves on Standings when it lists one.
- **Teams: Play types** (play-types.html): every team on NBA.com's ten play types, offense or defense, points per play or
  how often, colored by rank and sortable by any column. In the Teams menu, link row and hub.
- **Nav:** hovering Teams opens a menu (Standings projection, Ball-screen coverage, All teams), so Standings stays one
  click away. Phones (no hover) open the Teams hub.
- **Teams section:** the nav's Standings link is now Teams, a hub (teams.html) linking the standings projection, the
  new Ball-screen coverage page (ball-screens.html, moved off the bottom of standings) and all 30 team pages with projected
  records. A link row ties the three together; team pages' top line links to Teams.
- **Skills:** new Finishing page (points added on shots in the restricted area), under Inside.
- **Standings:** "How every team guards ball screens": all 30 teams' coverage side by side, sortable by switch, drop, blitz
  or points allowed. Each team page's ball screens card links to it.
- **Skills:** new Mid-range shooting page (points added on twos from outside the paint), under Shooting and spacing.
- **Skills:** grouped into Defense, Shooting and spacing, Scoring by play, and Inside, on the Skills page and in every
  skill page's chip row.
- **Skills:** new Defensive playmaking page: takeaways (steals + charges drawn) a game above average, with deflections and
  defensive speed shown alongside.
- **Team pages:** an "On this page" row of jump links (Awards, Roster, Lineups, Ball screens, Picks, Style).
- **Team pages:** the ball screens card says how often the team plays zone (NBA.com's tags), with points allowed in it once a
  team has 100+ zone possessions.
- **Players:** Leverage column in the Ratings view, NBA.com's win-probability score as a second opinion, explained below the table.
- **Skills:** new Gravity page, NBA.com's measure of how much defensive attention a player draws beyond what the spacing
  predicts (on and off the ball, 80 tracked minutes to qualify). Method page explains it.
- **Award charts:** Share this race and Save image moved below the chart, on the right.
- **Team pages:** the ball screens card adds how the team runs them: screens a game, points per possession, what its
  screeners do (roll, pop, slip, ghost) and its four most-used pairs. A projected-wins move that rounds to 0.0 is no longer shown.
- **Homepage:** a calmer top: Your team fits on two lines (no "0.0 since yesterday"), and the email signup sits below the chart.
- **Skills:** a Shot making page: points a game above what an average player would score on the same shots, by
  NBA.com's expected field goal percentage (Curry leads).
- **Team pages:** a "Guarding ball screens" card: how often the team drops, switches and blitzes on ball screens against
  the league average, each big's own mix, and points allowed per possession, from NBA.com's coverage tags.
- **Award charts:** Save image works in the Most deserving view: five ranks with each one's move over the week and two
  rank lines. Team races pick the player (the last one in to start) and show the cut.

## Dec 17, 2026
- **Award charts:** a Voters / Most deserving switch. Most deserving draws each player's rank by our deserving model,
  night by night since Nov 11 (Coach of the Year from when its history starts), with today's ranks and the week's
  biggest climbs and drops; team races show the players around the cut and a line at it, All-Star by conference.
- **Homepage:** an award move after a strong game says when the team's result explains it ("33 pts, 5 reb, 10 ast; Nuggets lost to the Hawks").
- **Skill pages:** rim protection's headline names what it ranks ("saves the most points per shot at the rim") and says how
  small samples are handled; pull-ups label threes as 3PA/g; tied values keep their order when sorted.
- **Award tables:** the arrow marks the column the rows are sorted by (Voters on Clutch and Coach of the Year).
- **Team pages:** a player whose pay is withheld (Porziņģis) shows $0 paid this season, as on the contracts page.
- **Clutch "last night" lines:** each day's clutch totals are now dated by the last night of games in them. A build
  between the night's games and that night's snapshot had filed Zion Williamson's 4 clutch points against the Knicks
  (Dec 16) a day early, so the next night read "no clutch minutes last night". The Dec 15 totals were refetched.
- **Team pages:** the roster's money columns come in pairs: paid and value this season, owed and value over the whole
  deal (as on the contracts page). On phones, the rating and both values.
- **Save image for "Who plays differently this year"** (standings page): the five teams whose style changed most, each
  with its three biggest changes.
- **Rim protection ranks per shot:** points saved per rim shot faced, not per game. A per-game total ranked a player up
  for being attacked more, and the shots a rim protector scares off never show up in it. Points saved a game stays as a column.
- **Skill headlines say what's measured:** "Kessler saves the most points at the rim", not "the NBA's best rim protector".
  A per-game total rewards volume, so "best" claimed more than the number shows. Same on every skill page and image.
- **Skill pages sort:** click any column (shots faced, opponents' FG%, blocks...) to sort by it; again for the other way.
  The top paragraph is one sentence now; the table has the definition.
- **Rim protection, per shot:** a Saved/shot column next to points saved a game. Kessler saves the most a game because he
  faces the most shots; Wembanyama saves the most per shot.
- **Save image for the standings:** each conference's projected standings, all fifteen teams, as a picture: record now,
  projected record and playoff chance.
- **Save image for the team awards:** All-Star, All-NBA, All-Defensive and All-Rookie now have Save image too. Pick a
  player, and the picture shows him in the lead with the four closest to him, and his line next to his nearest rival's.
- **All-NBA, All-Defensive and All-Rookie team tabs:** each team's tab now lists the players likeliest to make *that* team,
  highest first. Before, a player only showed under the one team he was most likely placed on, so Scottie Barnes (a 31-36%
  shot at the Second Team) only appeared under the Third Team, looking like its weakest candidate.

## Dec 16, 2026
- **The Aaron Gordon trade** (agreed, not official yet): Gordon and Zeke Nnaji are on the Clippers, and Rui Hachimura, Derrick
  Jones Jr. and Kris Dunn on the Nuggets, on every page. The Clippers also get Cleveland's 2031 1st and Sacramento's 2032 2nd.
  Payrolls, projections and the trade machine all count it.
- **Payrolls:** the extra the league charges for some minimum contracts now counts toward the cap and the tax, not just the
  aprons. Denver is $9.5M over the tax after the Gordon trade, not $8.4M.
- **Old trade links:** when a player or pick in a shared trade has since moved, the page says who and where, instead of just
  leaving him out.
- **Trades count this season too:** a traded player used to be projected on last season's rating alone. Now it's a mix of both
  seasons (last season counts like 20 games), in the standings and in the trade machine. Over nine past seasons that was about
  14% closer to how veterans played the rest of the way. Everyone else's projection works as before: it didn't help there,
  because a team's results already include how its players have played.
- **Betting market, fixed:** outside MVP, few people are betting on awards, and the placeholder prices on everyone else were
  watering down the real ones (Wembanyama's Defensive Player price is 77%, not the 46% we showed; Davion Mitchell's Most
  Improved price is 32%, not 24%). Now only prices with real betting behind them are shown, and Sixth Man has no market
  column until there is one.
- **Save image (award races):** the same button on the awards chart: the top five, how far each has moved in a week, and the
  season so far.
- **Save image:** the 11 skill pages, the player rankings and the lineups page save their top 10 as a picture, like the trade machine and award races.
- **Preview cards:** the player rankings and lineups cards show their top three, and the skills card no longer runs past its box. Short names keep both parts ("da Silva").
- **Visit counts:** opening any page with `?nocount` stops counting that browser from then on (`?count` turns it back on).
- **Phones:** the menu is one line you swipe, with the trade machine second, and the team picker moved below the chart, so the headline and the chart come sooner.
- **Wins added:** the awards page now says why its numbers differ a little from the Players page (it averages two ratings).
- **Labels:** the trade page shows payroll and wins to one decimal, like its picture; player pages say "Rating this season";
  the method page defines payroll; the menu stays in view on computers.
- **Save image (trade machine):** turns the trade on screen into a picture to post: who gets whom, value, projected wins, payroll
  and whether it passes the cap check. The headline says what the trade does, so when a team wins on value without getting
  better, it says that.
- **Award chances, tested at this point of the last ten seasons (21 for coaches) and fixed:** a coding mistake on Nov 24 dropped
  how sure each award's model should be, so Sixth Man, Most Improved and Rookie chances were too flat (Sixth Man's leader showed
  about 8%). They're restored: Cam Spencer 62%, Davion Mitchell 24%, Darius Acuff Jr. 37%. Coach of the Year had a different
  problem: it was far too sure this early, and leaders it gave 48% won 4 times in 21, so Tuomas Iisalo goes from 58% to 24%.
  MVP and Defensive Player barely move now and get surer as the season goes on. The charts' past days are redone the same way.
- **Sixth Man:** a few missed games count for less early on (five missed of 27 isn't fifteen of 82).
- **Labels:** the MVP and Sixth Man "most deserving" notes show the wins behind the pick, team pages say "Proj. rating", the
  contracts page explains when an option year counts, and the compare page says what its verdict and bars measure.
- **Player pages:** everyone who has played this season has a page now, about 95 more players, mostly rookies and two-way
  players who hadn't played enough to be rated. Players who aren't in the league (Nicolas Batum, Pat Connaughton, Haywood
  Highsmith) no longer have one.
- **Payrolls, checked against all 30 teams' cap sheets:** 43 salaries corrected (De'Anthony Melton is $6.1M, not $5.5M), three
  players added who had no salary listed (Quenton Jackson, Tristan Vukčević, Dylan Cardwell), and Nicolas Batum, who retired in
  September, is off the Clippers' books.
- **Trade machine:** the aprons and hard caps now count bonuses a player isn't expected to earn, as the league does. That puts
  Denver over the second apron and leaves Golden State $348K under its hard cap, not $1.4M. Cleveland is hard-capped at the
  first apron, not the second, with $45K to spare. "Payroll after" is explained at the bottom of the page.
- **Injuries:** Zach LaVine, Jaren Jackson Jr., Tobias Harris and Jerami Grant are back, so they no longer count as out. New
  estimates for Caleb Wilson (8 games), Cameron Boozer (5) and Jrue Holiday (3). From now on a player stops counting as out
  on his own once he plays again.
- **Picks:** the Nets-Pelicans trade (Dec 11) and the Suns-Pelicans one (Dec 3) are in: the Knicks' 2027 1st (if 17-30) and the
  worst of the Mavericks', Suns' and Rockets' 2029 1sts are the Pelicans' now. Charlotte's right to swap 2030 1sts with
  Minnesota is in too; it was in a footnote we skipped.
- **Trade machine:** who gets whom is now the first thing above the verdict, so a shared link shows the trade right away; a
  trade that breaks a rule also says who would win it. **Contracts:** a link at the top goes to the team picker.
- **Salaries and payrolls:** now read from each team's own payroll page. The league-wide page adds what a waived player's old
  team owes him to his new salary (Lillard showed $36M, he makes $13.4M), which put 12 teams' payrolls off by up to $28M.
  Porziņģis is $20M, not $19.5M. The trade machine shows each team's hard cap, with Toronto, New Orleans, Minnesota and
  Cleveland added.
- **Homepage:** how often the model has been right stands out under the headline; the All-NBA note says its swaps are about
  who makes the 15 at all.
- **Lineups page:** what "adjusted" means is now above the list, the headline follows the list you pick, shared surnames get
  an initial in 4- and 5-man groups, and it says how many teams have a 5-man lineup that qualifies.
- **Contracts:** a player whose age is missing from the latest stats (Terance Mann) gets it from his last season; he was shown
  as "—" and valued as if he were 27.
- **Lineups on the team and player pages:** a team's most-used fives and best pairs and trios; a player's numbers with each
  teammate he's played enough beside.
- **Trade machine:** for a player who has stepped away (Porzingis), it now says how much the most a buyout can take off
  shrinks by the deadline. What he has left is counted by days of the season, as salaries are paid, not by games.
- **Lineups (new, in the nav):** the best and worst pairs, trios, 4-man groups and 5-man lineups, by team or league-wide.
  Ranked by an adjusted net rating, which predicted the rest of five past seasons better than raw net rating did. Also
  sortable by net rating, offense, defense, minutes and results against expectations.
- **Compare any two players (new, Compare in the nav):** ratings, stats, shooting, skill ranks, award chances and
  contracts side by side, with a plain-English line on who has been better and why. Each pair has its own link.
- **Trade machine: the side-by-side sits under the verdict,** above the player lists, so the whole result is in one place.
  The list stays put as you check players, and the bar with the result now always shows once the verdict is off screen.
- **Trade machine: change a trade from the verdict.** "Edit trade" goes back to your place in the lists, an × beside
  anything a team gives takes it out, and "Start over" clears it (with a way to bring it back).
- **Players page ranks by wins added per 82 games played.** It had ranked by rating (minutes ignored, so Alex Caruso's
  great 22 minutes a night put him 19th), and before that by total wins (games missed counted, so Stephen Curry was in the
  30s). Now Curry is 6th and Caruso 48th. "Per 82" replaces "Pace 82", which did count missed games; rating and total
  wins are still there to sort by.

## Dec 15, 2026
- **Pick swaps.** A team can give the right to swap 1sts in a draft, with a protection if it wants one. Worth the average
  gain over every way the two picks can land (matches a 400,000-draw simulation), and it doesn't count against the rule
  on going two straight drafts without a 1st. One swap per draft.
- **Picks that roll over.** A protected 1st can become a later 1st with its own protection (2027 top-14, then 2028
  top-14, then a 2nd), with the chance one of them conveys. The Stepien check covers both ways it can go.
- **Three-team trades.** Add a third team and say where each player or pick goes. The cap check covers all three, plus
  the league's rule that each team has to deal with both of the others. "Make it work" can bring in a third team by
  itself when two can't make the money work (Porzingis for Carter needs one: the Grizzlies have the room).
- **Trades with the Heat, 76ers and Blazers** aren't all called illegal anymore: their contract lists already add up
  past their hard cap, so the test is now whether the trade adds salary.
- **Trade machine: "Make it work."** When a trade breaks a cap rule, the page says by how much and lists up to three
  small changes that would make it legal (add a player from either side, one from each, or leave a pick out), each one
  tap to try and one to undo. Salaries and payrolls are exact now (they were rounded to $100K), 35 players the model
  has no rating for are listed as "not rated", and payrolls count the Nets-Pelicans trade.
- **Players who have stepped away count for $0 of contract value** (Kristaps Porzingis, +$1.6M before: the model assumed
  he'd be back next season at his old level). The trade machine says what a buyout would have to take off to get his
  new team under the tax or an apron, since his cap number is all he offers.
- **"What changed: Dec 13 → Dec 14"** replaces "Moves since Dec 13", which read as if the last night wasn't counted.

## Dec 14, 2026
- **Skill rankings (new, Skills in the nav):** ten leaderboards, from rim protection and offensive rebounding to
  catch-and-shoot threes, pull-ups, drives, transition, isolation, pick-and-roll, post-ups and cuts. Each ranks the
  points a game a player adds over an average player on the same plays (rebounding: the share of misses he grabs),
  with small samples pulled toward the league average. A hub with each skill's top five, a page and share card per skill.
- **Players page ranks by rating:** how good, not how much so far, so a star who has missed games isn't buried
  (Curry was 32nd by wins added in 13 of 24 games; he's 2nd by rating). Wins stays a sortable column.
- **Share cards:** the site name and date sit bottom-right, clear of the title X lays over the bottom-left corner.
- **Visit counts on:** GoatCounter (nothingbutnumbers.goatcounter.com) on every page, plus the existing events
  (shares, follows, signups). No cookies, no visitor IDs, no consent banner.
- **"What changed last night" no longer explains sitters with other sitters:** when a player didn't play, his move is
  credited only to race-mates who played or were newly ruled out (Murray "up as Wagner (now out) and Harper (now
  out) slipped", where before Murray and Wagner each pointed at the other).
- **Track record in the homepage's first screen:** under the headline, the shown race's record on seasons its model
  never saw ("picked the winner 9 of 11 past seasons"), with a link to how it's tested.
- **The weekly email, rebuilt:** the subject is the week's biggest story (a new leader in MVP, Defensive Player or
  Rookie of the Year, else the biggest swing), a two-line intro, a reason on every move (the week's averages and
  team record, or the injury report), a sign-off, and the standings' weekly moves only once a full week of snapshots
  exists. After Sunday night's games the nightly job saves Monday's issue in Buttondown as an unsent draft; the API
  key lives in the keychain. Setup text for Buttondown is in docs/newsletter_setup.md.
- **Fixed: "What changed last night" showed the night before's stat lines.** A snapshot holds its own game night's
  games, but the panel fetched the previous night's box scores, so players who played read "didn't play" and players
  who sat showed an old line.
- **Team rosters show minutes per game played.** The column was the projection's minutes per *team* game (his minutes
  times how often he's expected to play), so Stephen Curry read 20 instead of 27. The roster sorts by it too.
- **Celtics colors are green and white**, not green and gold.
- **Player pages say when missed games, not his play, are why he ranks low:** "He has played 15 of the Pistons' 23
  games, which is why he's 43rd in wins added: per game played he's 16th."
- **Why related races disagree:** a note on player pages in both All-Star and All-NBA, or both Rookie of the Year and
  All-Rookie, when his places differ.
- **The signup bar names the email's other sections** ("Plus the standings and the trades").
- **The nightly update runs an hour after the last game goes final,** checked every 15 minutes from 7pm, instead of at
  a fixed 11:30pm; 4:05am stays as a backstop.

## Dec 12, 2026
- **Share buttons** on player and team pages and beside the homepage chart ("Share this race"): the phone's share
  sheet on phones, copy-link on desktop. The link unfurls into the page's share card.
- **The weekly email adds the standings and roster moves:** the teams whose projections moved most, and the trades.
- **Email signup on the first screen:** a slim form under the homepage's moves, and under the top of every player, team,
  standings, players and contracts page (no longer footer-only).
- **Trade verdict right under the title,** above the rosters, so a shared trade opens on who wins it.
- **Player pages spell out ../ links,** for tools that ignore the base tag. Standings headline drops "N games in";
  the About page describes every model; unfollowing a team resets the team picker.
- **Award history before Dec 9 now uses Basketball-Reference stats too,** from archived copies of its pages, so the
  Dec 9 jump is gone: MVP's biggest move that day fell from 12.0 points to 0.9 (a typical day is 1.1), All-Defensive
  from 25.7 to 5.4, Defensive Player of the Year from 9.0 to 0.7. The chart note now names only the injury report.
- **Placeholder site icon** (NBN) instead of the browser's gray globe, until a designed logo.
- **Players page: Box score and Shooting views** beside Ratings, all sortable. Percentages rank only players with
  enough attempts (5 shots, 2 threes or 1.5 free throws a game). Player pages add turnovers and a shooting table.
- **Players qualify on half their own team's games,** not half the league's most, so a team that has played fewer
  games doesn't lose players to the cut (Stephen Curry, 12 of the Warriors' 23, was left out).
- **How it works covers the whole site:** player ratings, the standings projection, contract values and the trade
  machine, each with how it was tested. Every page's "How it works" link goes to its own section.
- **Share cards.** A link to any page now shows its own picture when posted: the homepage's MVP race, a team's record
  and odds, a player's headline with his rating, wins added, best award chance and contract value.
- **Weekly email.** Sign up on any page: the homepage has a box under "What changed last night", a link in the Today
  strip and a second form at the bottom; every other page has one above the footer. One email a week, unsubscribe
  anytime.
- **About page,** linked from every footer.
- **Award history before Dec 9 recomputed with Basketball-Reference's stats** as they stood each day (saved copies
  from the Wayback Machine), so the early season is measured like the rest.
- **Dates say what they mean.** Pages read "games through Dec 11" instead of "updated", and the homepage strip and
  panel say "since" and "last night" instead of "today".
- **Small fixes:** no more "-0.0" for wins added; when two All-NBA picks tie, the headline names both; the Rookie chart
  legend says "Acuff Jr.", not "Jr."; the trade verdict bar at the bottom is bigger and easier to spot.
- **Phones:** the player chart scrolls instead of shrinking, and table headers no longer run together.
- **Player pages.** One page for every player under contract (430): his award chances and how they moved, his rating,
  his contract year by year and what it's worth, a link to build a trade with him, and stats by season. Every
  player's name across the site links to his page, and a search box in the menu finds any player or team.
- **All-Defensive model reads matchups.** It now counts who a player guards and how much time he spends on top
  scorers, and drops steals and deflections (gamble stats). It gets 76 of 110 past All-Defensive spots right, up
  from 74. The whole season's history was recomputed with it.

## Dec 11, 2026
- **The trade machine follows the CBA.** Trades that break salary matching, the apron rules, a team's hard cap or the
  Stepien rule are flagged with the reason. Each team's card shows its payroll after the trade and where it lands
  (over the cap, over the first apron and so on).
- **The trade machine needs two sides.** A trade with nothing going one way asks for the other side instead of naming
  a winner. On a phone, the verdict stays pinned at the bottom while you pick players.
- **Rosters agree across pages.** Players traded but not yet playing for their new team (Poole, Murphy, Porter Jr.,
  Mann) show on their new team everywhere, not only in the trade machine.
- **Players page ranks by wins added** (impact times minutes played), not impact per possession alone, so a
  role player in 20 minutes a game doesn't rank as a top-20 player.
- **What changed today explains itself better.** A player who didn't play but moved gets the real reason (others in
  the race slipped or gained). Clutch Player of the Year moves show last night's clutch numbers, not the whole game.
- **All-Defensive model rebuilt.** It reads steals, blocks and other defensive counts per 36 minutes, so heavy minutes
  don't pass for defense, and uses our own defensive score. It now gets 36 of 55 past First Team spots right, up
  from 31.
- **Follow your team.** A Follow button on each team page; the homepage then leads with that team. No account needed.
- **Shareable trades.** Every trade has its own link, with a Copy link button.
- **A "Today" summary** of the day's biggest moves under the homepage headline.
- **Team colors** for every team page, in both of each team's colors.
- **Players page:** every rotation player, sortable and searchable.
- **New address:** nothingbutnumbers.net (old links still work).
- **Past award chances recomputed** to count long injuries that were public at the time, so the history doesn't
  overreact (Cade Cunningham's December).
- **Updates now run at 11:30pm Pacific,** after the night's games finish, with a 4am backup.
- **Contracts page:** totals that add up (worth minus owed equals value), salary by season on hover.

## Dec 9–10, 2026
- **Trade machine** (first version): pick two teams, see who wins on contract value and projected wins.
- **Team pages** for all 30 teams: projection, award candidates, roster with contracts, draft picks, style changes.
- **Contracts page:** every contract ranked by value, best and worst.
- **Standings page:** projected records, playoff and title odds.
- **Award chances count the injury report** from Dec 9 on.

## Dec 7–8, 2026
- **Launch:** the awards race page, with every major award (MVP, Defensive Player, Rookie, Most Improved, Sixth Man,
  Clutch, Coach of the Year, All-NBA, All-Defensive, All-Star, All-Rookie), a chart of how each race moved, and a
  How it works page.
