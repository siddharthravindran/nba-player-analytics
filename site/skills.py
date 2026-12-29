"""Skill leaderboards: who's best at one thing (rim protection, catch-and-shoot threes, isolation, ...).

skills.html is the hub (each skill's top five); skills/<slug>.html is one skill's full list, with its own share card.
Built by build_awards.main(), which passes itself in as B for the shared pieces (CSS, nav, name cells, share tags).

One method for almost every list: points per game added over an average player on the same shots or plays.
    added = (his rate - league rate) x points per make x his volume a game
His rate is pulled toward the league's by K attempts of league-average play, so a hot two weeks on a few shots can't
top a list: a player needs volume and efficiency both. Offensive rebounding is a rate, not points: the share of his
team's misses he grabs while on the floor, pulled toward the league's the same way by minutes.

Stats are NBA.com tracking and play-type numbers, per game, in the master (update_master.py refreshes them nightly).
A play type the NBA leaves blank for a player (too few possessions to list) counts as none.
"""
import numpy as np
import pandas as pd

FOLDER = "skills"
SHOW = 25                   # rows on a skill's page
HUB_SHOW = 5
MIN_MIN = 12.0              # minutes a game to be listed
MIN_GP_SHARE = 0.5          # and half his team's games, as the Players page
OFF, DEF = "#6EA8FF", "#34D399"   # the site blue; defense in the DPOY race's green


def _shrink(made, att, lg, k):
    """Rate pulled toward the league's by k attempts at the league rate."""
    return (made + k * lg) / (att + k)


def _rate_league(c, made, att):
    return (c[made] * c.GP).sum() / (c[att] * c.GP).sum()


def _playtype(prefix, k):
    """A play type (transition, isolation, ...): points per possession over the league's, times possessions a game."""
    def f(c):
        poss, pts = c[f"{prefix}_POSS"].fillna(0), c[f"{prefix}_PTS"].fillna(0)
        lg = (pts * c.GP).sum() / (poss * c.GP).sum()
        ppp = _shrink(pts * c.GP, poss * c.GP, lg, k)
        out = pd.DataFrame({"VAL": (ppp - lg) * poss, "POSS": poss, "PPP": c[f"{prefix}_PPP"]})
        return out, lg
    return f


def _rim(c):
    fga, fgm = c.DEF_RIM_FGA.fillna(0), c.DEF_RIM_FGM.fillna(0)
    lg = (fgm * c.GP).sum() / (fga * c.GP).sum()
    shr = _shrink(fgm * c.GP, fga * c.GP, lg, 80)
    out = pd.DataFrame({"VAL": (lg - shr) * 2, "TOT": (lg - shr) * 2 * fga, "FGA": fga, "PCT": c.DEF_RIM_FG_PCT, "BLK": c.BLK})
    out["RSAVED"] = np.nan
    try:                                 # rim points saved per 100 opponent shots, on/off the floor (pipeline/rim_saved.py)
        import rim_saved
        f = rim_saved.OUT / f"rim_saved_{rim_saved.SEASON}.parquet"
        if f.exists():
            r = pd.read_parquet(f)
            r = r[r.shots >= rim_saved.MIN_SHOTS]
            r = r.set_index(r.PLAYER_ID.astype(str))["saved"]
            out["RSAVED"] = c.PLAYER_ID.astype(str).map(r).values
    except Exception as ex:
        print(f"⚠️ rim points saved left out of rim protection ({type(ex).__name__}: {ex})")
    return out, lg


def _takeaways(c):
    """Expected takeaways (steals plus charges drawn: both end the other team's possession) a game above an average
    player in his minutes. Deflections count as evidence of the skill, not as points saved: fitted Dec 22, 2026 on
    2016-17 to 2024-25 (2015-16 dropped: deflections only partly tracked, its zeros aren't real), next season's
    takeaways per 36 = 0.316 + 0.420 x takeaways/36 + 0.178 x deflections/36, so about two deflections are as telling
    as one steal. Out of sample, steals and deflections together predict next season's steals best (R2 .57 vs .53
    steals alone, .54 deflections alone). A team test (300 team-seasons) still finds a deflection that isn't a steal
    saves about 0 points by itself, which is why they inform the rating rather than add to it. The estimated rate is
    pulled toward the league's by 300 minutes, as offensive rebounding. Defensive speed: shown, not counted."""
    mins = c.MIN * c.GP
    ta = (c.STL.fillna(0) + c.CHARGES_DRAWN.fillna(0)) * c.GP
    lg = ta.sum() / mins.sum()
    has = c.DEFLECTIONS.notna()
    lgd = (c.DEFLECTIONS[has] * c.GP[has]).sum() / mins[has].sum()
    rate = ta / mins.where(mins > 0)
    drate = (c.DEFLECTIONS * c.GP / mins.where(mins > 0)).where(has, lgd)        # untracked: league rate, so steals decide
    est = 0.316 / 36 + 0.420 * rate.fillna(lg) + 0.178 * drate.fillna(lgd)
    lge = 0.316 / 36 + 0.420 * lg + 0.178 * lgd
    shr = (est * mins + 300 * lge) / (mins + 300)
    return pd.DataFrame({"VAL": (shr - lge) * c.MIN, "STL": c.STL, "DEFL": c.DEFLECTIONS, "CHG": c.CHARGES_DRAWN,
                         "P36": c.STL.fillna(0).add(c.CHARGES_DRAWN.fillna(0)) * 36 / c.MIN, "MPH": c.AVG_SPEED_DEF}), lg


def _oreb(c):
    mins = c.MIN * c.GP
    lg = (c.OREB_PCT.fillna(0) * mins).sum() / mins.sum()
    shr = (c.OREB_PCT.fillna(0) * mins + 300 * lg) / (mins + 300)
    return pd.DataFrame({"VAL": shr, "PCT": c.OREB_PCT, "OREB": c.OREB, "PUT": c.PUTBACK_PTS}), lg


def _catch_shoot(c):
    a, m = c.CATCH_SHOOT_FG3A.fillna(0), c.CATCH_SHOOT_FG3M.fillna(0)
    lg = (m * c.GP).sum() / (a * c.GP).sum()
    shr = _shrink(m * c.GP, a * c.GP, lg, 150)
    return pd.DataFrame({"VAL": (shr - lg) * 3 * a, "FGA": a, "PCT": c.CATCH_SHOOT_FG3_PCT}), lg


def _finishing(c):
    """Points added a game on shots in the restricted area (the 4-foot arc under the basket), pulled toward the league
    by 150 shots. NBA.com's expected FG% isn't split by zone, so this is against the league rate, not each shot's."""
    a, m = c.Restricted_Area_FGA.fillna(0), c.Restricted_Area_FGM.fillna(0)
    lg = (m * c.GP).sum() / (a * c.GP).sum()
    shr = _shrink(m * c.GP, a * c.GP, lg, 150)
    return pd.DataFrame({"VAL": (shr - lg) * 2 * a, "FGA": a, "PCT": c.Restricted_Area_FG_PCT}), lg


def _mid_range(c):
    """Points added a game on mid-range shots (NBA.com's zone: twos from outside the paint), pulled toward the league
    by 150 shots, as catch-and-shoot."""
    a, m = c.Mid_Range_FGA.fillna(0), c.Mid_Range_FGM.fillna(0)
    lg = (m * c.GP).sum() / (a * c.GP).sum()
    shr = _shrink(m * c.GP, a * c.GP, lg, 150)
    return pd.DataFrame({"VAL": (shr - lg) * 2 * a, "FGA": a, "PCT": c.Mid_Range_FG_PCT}), lg


def _pull_up(c):
    a = c.PULL_UP_FGA.fillna(0)
    made_pts = (c.PULL_UP_FGM.fillna(0) + 0.5 * c.PULL_UP_FG3M.fillna(0))       # eFG makes: a three counts 1.5
    lg = (made_pts * c.GP).sum() / (a * c.GP).sum()
    shr = _shrink(made_pts * c.GP, a * c.GP, lg, 150)
    return pd.DataFrame({"VAL": (shr - lg) * 2 * a, "FGA": a, "THREES": c.PULL_UP_FG3A, "PCT": c.PULL_UP_EFG_PCT}), lg


def _drives(c):
    """Points per drive that ends in his own shot, free throws or turnover (a pass out isn't his scoring chance)."""
    ch = (c.DRIVE_FGA + 0.44 * c.DRIVE_FTA + c.DRIVE_TOV).fillna(0)
    pts = c.DRIVE_PTS.fillna(0)
    lg = (pts * c.GP).sum() / (ch * c.GP).sum()
    shr = _shrink(pts * c.GP, ch * c.GP, lg, 60)
    return pd.DataFrame({"VAL": (shr - lg) * ch, "DRIVES": c.DRIVES, "PTS": pts,
                         "PPC": (pts / ch).where(ch > 0)}), lg


def _shot_making(c):
    """Points scored over what an average player would score on the same shots: NBA.com's shot quality (Inside the Game,
    pipeline/inside_the_game.py) is each shot's chance of going in for an average player, given its player-tracking details
    (NBA.com doesn't list the inputs). Twos and threes each against their own expected rate. NBA.com lists qualified shooters only (about
    130); everyone else is left off. Pulled toward expected by SHOT_K shots."""
    from pathlib import Path
    f = Path(__file__).resolve().parent.parent / "data" / "inside_the_game" / f"shot_difficulty_{c.SEASON.iloc[0]}_regular_season.parquet"
    sd = pd.read_parquet(f).assign(_ID=lambda x: x.PLAYERID.astype(str)).set_index("_ID")
    ids = c.PLAYER_ID.astype(str)
    g = lambda col: ids.map(sd[col])
    fga2, fga3 = g("FG2A"), g("FG3A")
    act = 2 * g("FG2M") + 3 * g("FG3M")
    exp = 2 * g("AVGSHOTQUALITY2PT") * fga2 + 3 * g("AVGSHOTQUALITY3PT") * fga3
    att = fga2 + fga3
    per_shot = (act - exp) / (att + SHOT_K)                  # shrunk toward expected
    lg = float((act.sum() - exp.sum()) / att.sum()) if att.notna().any() else 0.0
    return pd.DataFrame({"VAL": per_shot * att / c.GP, "FGA": att / c.GP, "XFG": g("AVGSHOTQUALITY"), "PCT": g("FGPCT")}), lg


def _gravity(c):
    """NBA.com's gravity (Inside the Game): defensive pressure drawn above what the floor spacing predicts, averaged over
    the moments it's measured (all ten players and the ball in the frontcourt, not rebounds). 0 is what spacing
    predicts. NBA.com doesn't publish the scale, so the score is shown as it is, not converted to points. A rate, so a
    player needs GRAV_MIN tracked minutes to be ranked (Kispert was 9th on 52 in Dec 2026)."""
    from pathlib import Path
    f = Path(__file__).resolve().parent.parent / "data" / "inside_the_game" / f"gravity_{c.SEASON.iloc[0]}_regular_season.parquet"
    g = pd.read_parquet(f).assign(_ID=lambda x: x.PLAYERID.astype(str)).set_index("_ID")
    ids = c.PLAYER_ID.astype(str)
    m = lambda col: ids.map(g[col])
    mins = m("FRAMES") / 600                  # NBA.com's gravity minutes (GV-MP)
    val = m("AVGGRAVITYSCORE").where(mins >= GRAV_MIN)
    out = pd.DataFrame({"VAL": val, "ONP": m("AVGONBALLPERIMETERGRAVITYSCORE"), "OFFP": m("AVGOFFBALLPERIMETERGRAVITYSCORE"),
                        "GMIN": mins})
    return out, float(g["AVGGRAVITYSCORE"].mean())


GRAV_MIN = 80               # tracked gravity minutes to be ranked
SHOT_K = 150                # shots at the expected rate added to each shooter's, so a hot month on few shots can't top it


f1 = lambda v: "—" if pd.isna(v) else f"{v:.1f}"
f2 = lambda v: "—" if pd.isna(v) else f"{v:.2f}"
pc = lambda v: "—" if pd.isna(v) else f"{v * 100:.1f}%"
sg = lambda v: f"{v:+.2f}"
g1 = lambda v: "—" if pd.isna(v) else f"{v:+.1f}"
f0 = lambda v: "—" if pd.isna(v) else f"{v:.0f}"

# slug, title, who-it-is, side, function, the K-free one-line definition,
# extra columns [(head, column, format)], the ranking column's head and format
POSS_COLS = [("Poss/g", "POSS", f1), ("Pts/poss", "PPP", f2)]
SKILLS = [
    ("rim-protection", "Rim protection", "rim protector", DEF, _rim,
     "Points saved per shot at the rim with him the nearest defender: how much less often those shots go in than against an "
     "average defender. Per shot, not per game, so a player isn't ranked up for being attacked more; shots he scares off "
     "never show up here at all. Each defender's rate counts as if he'd also faced 80 shots at the league's rate, so a "
     "low Opp FG% on few shots ranks below a good one on many. Pts saved/g is the total, which rewards facing more shots. "
     "Rim saved/100 counts what this misses: points saved per 100 opponent shots while he's on the floor, from fewer shots "
     "at the rim and worse shooting on the ones taken, adjusted for his teammates and the offense and steadied by his last "
     "four seasons.",
     [("Rim saved/100", "RSAVED", lambda v: "—" if pd.isna(v) else f"{v:+.1f}"), ("Pts saved/g", "TOT", sg), ("Rim shots faced/g", "FGA", f1), ("Opp FG% at rim", "PCT", pc), ("Blk/g", "BLK", f1)], ("Saved/shot", sg)),
    ("defensive-playmaking", "Defensive playmaking", "defensive playmaker", DEF, _takeaways,
     "Takeaways a game above an average player in his minutes, judged from his steals and charges drawn (the two ways a "
     "defender ends the other team's possession himself) and his deflections. Deflections count as evidence: players who "
     "get their hands on more balls get more steals the next season, so about two deflections tell us as much as one steal. "
     "A deflection that isn't a steal doesn't save points by itself, so they shape the rating rather than add to it. Each "
     "player's rate counts as if he'd also played 300 minutes at the league's rate, so a hot few games off the bench can't "
     "top it. Defensive speed (NBA.com tracking: how fast he moves on defense, in miles an hour) is shown but not counted: "
     "it's effort and role, not the ball.",
     [("Steals/g", "STL", f1), ("Deflect/g", "DEFL", f1), ("Charges/g", "CHG", f2), ("Def speed", "MPH", f2),
      ("Takeaways/36", "P36", f1)], ("Extra/g", sg)),
    ("finishing", "Finishing", "finisher", OFF, _finishing,
     "Points added a game on shots in the restricted area, the arc right under the basket: layups, dunks, tip-ins and "
     "short hooks, however he got there.",
     [("At-rim FGA/g", "FGA", f1), ("At-rim FG%", "PCT", pc)], ("Pts added/g", sg)),
    ("offensive-rebounding", "Offensive rebounding", "offensive rebounder", OFF, _oreb,
     "The share of his team's misses he rebounds while he's on the floor.",
     [("Off reb/g", "OREB", f1), ("Putback pts/g", "PUT", f1)], ("Off reb %", pc)),
    ("transition", "Transition scoring", "transition scorer", OFF, _playtype("TRANS", 40),
     "Points added a game on fast breaks and early offense he finishes: a shot, free throws or a turnover.",
     POSS_COLS, ("Pts added/g", sg)),
    ("catch-and-shoot", "Catch-and-shoot threes", "catch-and-shoot shooter", OFF, _catch_shoot,
     "Points added a game on threes he shoots off the catch, with no dribble.",
     [("C&S 3PA/g", "FGA", f1), ("C&S 3P%", "PCT", pc)], ("Pts added/g", sg)),
    ("pull-up", "Pull-up shooting", "pull-up shooter", OFF, _pull_up,
     "Points added a game on jumpers off the dribble, twos and threes (effective field goal %: a three counts one and a half).",
     [("Pull-ups/g", "FGA", f1), ("3PA/g", "THREES", f1), ("eFG%", "PCT", pc)], ("Pts added/g", sg)),
    ("mid-range", "Mid-range shooting", "mid-range shooter", OFF, _mid_range,
     "Points added a game on mid-range shots: twos from outside the paint, off the catch or the dribble.",
     [("Mid-range FGA/g", "FGA", f1), ("Mid-range FG%", "PCT", pc)], ("Pts added/g", sg)),
    ("shot-making", "Shot making", "shot maker", OFF, _shot_making,
     "Points scored a game above what an average player would score on the same shots, by NBA.com's expected FG%: "
     "each shot's chance of going in for an average player, given its player-tracking details. Twos and threes, not free throws. "
     "Expected FG% is the average of his shots' chances, so lower means harder shots. NBA.com rates qualified shooters only.",
     [("Shots/g", "FGA", f1), ("Expected FG%", "XFG", pc), ("FG%", "PCT", pc)], ("Pts added/g", sg)),
    ("gravity", "Gravity", "player who draws the defense", OFF, _gravity,
     "NBA.com's gravity: how much a player pulls defenders toward him beyond what the spacing on the floor predicts, "
     "averaged over the time it's measured (all ten players and the ball in the frontcourt). 0 is what the spacing "
     "predicts, and most big men score below 0. NBA.com doesn't publish the "
     "scale, so this is their score as it is. On and off the ball split it for 20+ feet from the basket.",
     [("On ball, 20+ ft", "ONP", g1), ("Off ball, 20+ ft", "OFFP", g1), ("Tracked min", "GMIN", f0)], ("Gravity", g1)),
    ("drives", "Driving", "driver", OFF, _drives,
     "Points added a game on drives he finishes himself: a shot, free throws or a turnover. Drives he passes out of don't count against him.",
     [("Drives/g", "DRIVES", f1), ("Pts/g off drives", "PTS", f1), ("Pts/chance", "PPC", f2)], ("Pts added/g", sg)),
    ("isolation", "Isolation scoring", "isolation scorer", OFF, _playtype("ISO", 40),
     "Points added a game in isolation: one-on-one plays he finishes.", POSS_COLS, ("Pts added/g", sg)),
    ("pick-and-roll", "Pick-and-roll ball handler", "pick-and-roll ball handler", OFF, _playtype("PNRBH", 60),
     "Points added a game as the ball handler in pick-and-roll, on plays he finishes (his passes out don't count).",
     POSS_COLS, ("Pts added/g", sg)),
    ("roll-man", "Pick-and-roll roll man", "pick-and-roll roll man", OFF, _playtype("RM", 60),
     "Points added a game as the screener in pick-and-roll, on rolls and pops he finishes.", POSS_COLS, ("Pts added/g", sg)),
    ("post-ups", "Post scoring", "post scorer", OFF, _playtype("POST", 40),
     "Points added a game on post-ups he finishes.", POSS_COLS, ("Pts added/g", sg)),
    ("cutting", "Cutting", "cutter", OFF, _playtype("CUT", 30),
     "Points added a game on cuts to the basket he finishes.", POSS_COLS, ("Pts added/g", sg)),
]
# under the headline, so "adds the most points" carries its qualifier where it's read, not only above the table (Muse, Dec 19)
FINISH_Q = {"drives": " on drives he finishes himself", "isolation": " on isolation plays he finishes",
            "pick-and-roll": " on pick-and-rolls he finishes as the ball handler", "roll-man": " on rolls and pops he finishes",
            "post-ups": " on post-ups he finishes", "cutting": " on cuts he finishes", "transition": " on fast breaks he finishes"}
# the saved picture's column heads: shorter, and in plain words
IMAGE_HEAD = {"Rim saved/100": "Rim saved per 100", "C&S 3PA/g": "Threes/game", "C&S 3P%": "Made", "Pts added/g": "Points added", "Pts saved/g": "Points saved",
              "Rim shots faced/g": "Shots/game", "Opp FG% at rim": "Opp. made", "Saved/shot": "Per shot", "Off reb/g": "Per game", "Putback pts/g": "Putback pts",
              "Off reb %": "Share", "Poss/g": "Plays/game", "Pts/poss": "Pts/play", "Pull-ups/g": "Shots/game", "3PA/g": "Threes",
              "Drives/g": "Drives/game", "Pts/g off drives": "Pts/game", "Shots/g": "Shots/game",
              "Expected FG%": "Expected", "Deflect/g": "Deflect", "Mid-range FGA/g": "Mid FGA", "At-rim FGA/g": "Rim FGA", "At-rim FG%": "Rim FG%", "Mid-range FG%": "Mid FG%", "Takeaways/36": "Per 36", "On ball, 20+ ft": "On ball", "Off ball, 20+ ft": "Off ball", "Tracked min": "Minutes"}
NOTE = ("Each rate is pulled toward the league's by a set number of league-average attempts, so a few hot games on a "
        "small sample can't top the list: it takes volume and efficiency both. Players with at least half their team's "
        "games and 12 minutes a game.")


# the column heads sort the table: best first on the first click (lowest first where lower is better), reversed on the second
SORT_JS = """<style>
.sk.collapsed .trow.body.more{display:none}.sk.finding .trow.body{display:none}.sk.finding .trow.body.hit{display:grid}
.skctl{display:flex;gap:10px;flex-wrap:wrap;align-items:center}
.skfind{font:inherit;font-size:14px;color:#EEF0F3;background:#0C0D10;border:1px solid #2A2E36;border-radius:999px;padding:7px 14px;width:220px;max-width:100%}
.skall{cursor:pointer;font:inherit;font-size:13px;color:#EEF0F3;background:transparent;border:1px solid #2A2E36;border-radius:999px;padding:6px 12px}
</style><script>
const SHOW = """ + str(SHOW) + """;
const fold = (x) => x.normalize('NFD').replace(/[\\u0300-\\u036f]/g, '').toLowerCase();
function renumber(t) {          // rank follows the sort; ties share a rank; the first SHOW of this order are the ones shown
  const col = +(t.querySelector('button.sort.on') || {dataset: {col: -1}}).dataset.col;
  const val = (r) => col < 0 ? 0 : r.querySelectorAll('[data-v]')[col].dataset.v;
  const rows = [...t.querySelectorAll('.trow.body')];
  rows.forEach((r, i) => { r.firstElementChild.textContent = i && val(r) === val(rows[i - 1]) ? rows[i - 1].firstElementChild.textContent : i + 1;
    r.classList.toggle('more', i >= SHOW); });
}
document.querySelectorAll('.skctl').forEach((c) => {
  const t = c.nextElementSibling, box = c.querySelector('.skfind'), all = c.querySelector('.skall'), none = t.nextElementSibling;
  const h2 = c.previousElementSibling && c.previousElementSibling.querySelector('h2'), base = h2 ? h2.textContent : '';
  const total = t.querySelectorAll('.trow.body').length;
  let n = 0;
  const head = () => { if (!h2) return; const q = box.value.trim();      // the heading says what's on screen
    h2.textContent = q ? (n + ' of ' + total + ' match “' + q + '”') : t.classList.contains('collapsed') ? base : 'All ' + total; };
  if (all) all.addEventListener('click', () => { const open = t.classList.toggle('collapsed');
    all.textContent = open ? 'Show all ' + all.dataset.n : 'Show the top ' + SHOW; head(); });
  box.addEventListener('input', () => {
    const q = fold(box.value.trim()); n = 0;
    t.classList.toggle('finding', !!q);
    t.querySelectorAll('.trow.body').forEach((r) => { const hit = !!q && fold(r.children[1].textContent).includes(q); r.classList.toggle('hit', hit); n += hit; });
    none.hidden = !q || n > 0;
    head();
  });
});
document.querySelectorAll('.tbl.sortable').forEach((t) => {
  const btns = t.querySelectorAll('button.sort');
  btns.forEach((b) => b.addEventListener('click', () => {
    const col = +b.dataset.col, rows = [...t.querySelectorAll('.trow.body')], low = 'low' in b.dataset;
    const flip = b.classList.contains('on') && !b.classList.contains('up');
    btns.forEach((o) => o.classList.remove('on', 'up')); b.classList.add('on'); if (flip) b.classList.add('up');
    const val = (r) => +r.querySelectorAll('[data-v]')[col].dataset.v, ok = (v) => v > -1e8;
    rows.forEach((r, i) => { if (!('i' in r.dataset)) r.dataset.i = i; });   // ties keep the page's own order
    rows.sort((a, c) => { const x = val(a), y = val(c); if (ok(x) !== ok(y)) return ok(x) ? -1 : 1;
      return ((flip !== low) ? x - y : y - x) || (a.dataset.i - c.dataset.i); }).forEach((r) => t.appendChild(r));
    renumber(t);
  }));
});
</script>"""


# what each page's headline claims: only what its ranking column measures ("the best rim protector" would claim more
# than points saved per shot shows: it can't see the shots he scares off)
# groups for the skill chips and the hub, so the list stays readable as it grows (every skill in exactly one)
CATEGORIES = [
    ("Defense", ["rim-protection", "defensive-playmaking"]),
    ("Shooting and spacing", ["catch-and-shoot", "pull-up", "mid-range", "shot-making", "gravity"]),
    ("Scoring by play", ["isolation", "pick-and-roll", "roll-man", "post-ups", "cutting", "transition"]),
    ("Inside", ["drives", "finishing", "offensive-rebounding"]),
]
_in = [x for _, xs in CATEGORIES for x in xs]
assert sorted(_in) == sorted(s for s, *_ in SKILLS), "every skill in exactly one category"

CLAIM = {"rim-protection": "saves the most points per shot at the rim",
         "offensive-rebounding": "grabs the biggest share of his team's misses",
         "transition": "adds the most points in transition",
         "catch-and-shoot": "adds the most points on catch-and-shoot threes",
         "pull-up": "adds the most points on pull-up jumpers",
         "drives": "adds the most points on drives",
         "shot-making": "scores the most above expected on his shots",
         "gravity": "draws the most defensive attention",
         "mid-range": "adds the most from mid-range",
         "finishing": "adds the most points finishing at the rim",
         "defensive-playmaking": "takes the ball away the most",
         "isolation": "adds the most points in isolation",
         "pick-and-roll": "adds the most points as a pick-and-roll ball handler",
         "roll-man": "adds the most points as a pick-and-roll screener",
         "post-ups": "adds the most points in the post",
         "cutting": "adds the most points on cuts"}


def path(slug):
    return f"{FOLDER}/{slug}.html"


def boards(d, B, master):
    """{slug: DataFrame} each skill's qualified players, best first, with Player, TEAM and the skill's columns."""
    m = master.reset_index() if isinstance(master.index, pd.MultiIndex) else master
    c = m[(m.SEASON == B.SEASON) & (m.SEASON_TYPE == "Regular Season")].copy().reset_index(drop=True)
    c["TEAM"] = c.TEAM_ABBREVIATION
    c["Player"] = c.PLAYER_NAME
    pl = d.get("players")
    if pl is not None:                       # the site's own name and current team where the ratings have him
        cur = pl.assign(_ID=pl.PLAYER_ID.astype(str)).set_index("_ID")
        ids = c.PLAYER_ID.astype(str)
        c["TEAM"] = ids.map(cur["TEAM"]).fillna(c.TEAM)
        c["Player"] = ids.map(cur["Player"]).fillna(c.Player)
    team_g = c.groupby("TEAM_ABBREVIATION").GP.max()
    ok = (c.MIN >= MIN_MIN) & (c.GP >= MIN_GP_SHARE * c.TEAM_ABBREVIATION.map(team_g))
    out = {}
    for slug, *_rest in SKILLS:
        fn = _rest[3]
        t, lg = fn(c)                        # league rates come from everyone; the list from the qualified
        t = pd.concat([c[["Player", "TEAM", "GP", "MIN"]], t], axis=1)[ok]
        t = t.sort_values("VAL", ascending=False).reset_index(drop=True)
        t.attrs["league"] = lg
        out[slug] = t
    return out


def _head(B, d, slug, title, side, h, sub, card, tab=None):
    """tab: the browser-tab and search-result title, when it should differ from the page's own label."""
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
{B.share_meta(h, sub, path(slug) if slug else "skills.html", eyebrow=title, card=card)}
<title>{B.e(tab or title)} {B.SEASON} · Nothing But Numbers</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&amp;family=JetBrains+Mono:wght@500&amp;display=swap" rel="stylesheet">
<style>{B.CSS}
.skillnav{{display:flex;flex-direction:column;gap:8px}}.skrow{{display:flex;flex-wrap:wrap;gap:6px;align-items:center}}.sklab{{font-size:11px;letter-spacing:0.1em;text-transform:uppercase;color:{B.DIM};min-width:150px}}@media (max-width:600px){{.sklab{{min-width:0;width:100%}}}}
.skillnav a{{font-size:13px;border:1px solid {B.LINE};border-radius:999px;padding:4px 11px;color:{B.MUTED}}}
.skillnav a.on{{color:{B.INK};border-color:{side};background:{B._rgba(side, 0.12)}}}
.hub{{display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:16px}}
.hub .card{{gap:10px}}.skgroup{{margin:8px 0 -4px;font-size:13px;letter-spacing:0.1em;text-transform:uppercase;color:{B.MUTED}}}
.hub ol{{margin:0;padding:0;list-style:none;display:flex;flex-direction:column;gap:6px}}
.hub li{{display:flex;justify-content:space-between;gap:10px;font-size:14px}}
@media (max-width:600px){{.sk .trow{{grid-template-columns:24px minmax(0,1fr) repeat(var(--n),56px) !important;font-size:13px}}
.sk .trow>.opt{{display:none}}}}</style>
</head>
<body>
<div class="page"><div class="wrap">
{B.nav("skills")}"""


def _skillnav(here):
    on = lambda x: ' class="on"' if x else ""
    title = {s: t for s, t, *_ in SKILLS}
    rows = "".join(f'<div class="skrow"><span class="sklab">{g}</span>' + "".join(f'<a href="{path(x)}"{on(x == here)}>{title[x]}</a>' for x in xs)
                   + "</div>" for g, xs in CATEGORIES)
    return (f'<div class="skillnav" role="navigation" aria-label="Skills"><div class="skrow"><a href="skills.html"{on(here is None)}>All skills</a></div>'
            + rows + "</div>")


def _foot(B, d, script=""):
    return (f'<footer style="font-size: 12px; color: {B.DIM}; line-height: 1.6; border-top: 1px solid {B.LINE}; padding-top: 20px">'
            f'Tracking and play-type stats from NBA.com. Games through {B.day(d["today"])}.</footer>\n</div></div>\n{script}</body>\n</html>\n')


def skill_page(B, d, spec, t):
    slug, title, noun, side, _, define, cols, (rank_head, rank_fmt) = spec
    top = t.head(SHOW)
    lead = top.iloc[0]
    last = B.last_name(B.show(lead.Player))
    h = f"{last} {CLAIM[slug]} this season"
    second = top.iloc[1]
    sub = (f"{B.show(lead.Player)} leads at {rank_fmt(lead.VAL)}"
           + (" points a game" + FINISH_Q.get(slug, "") if "Pts" in rank_head else " points a shot" if rank_head == "Saved/shot" else "") + f", ahead of {B.show(second.Player)} ({rank_fmt(second.VAL)}).")
    card = {"colors": [side, side],
            "tiles": [[f"{B.last_name(B.show(r.Player))} · {rank_head.lower()}", rank_fmt(r.VAL), side if i == 0 else None]
                      for i, r in enumerate(top.head(3).itertuples())]}
    ih = lambda x: IMAGE_HEAD.get(x, x)
    shown = lambda p: B.ACCENTS.get(B.show(p), B.show(p))
    image = B.top_script(dict(race=title, head=f"{last} {CLAIM[slug]}", sub=define, accent=side, through=f"Games through {B.day(d['today'])}",
                              unit=ih(rank_head), cols=[ih(c[0]) for c in cols[:2]],
                              rows=[dict(name=shown(r.Player), team=r.TEAM, v=rank_fmt(r.VAL), val=round(float(r.VAL), 4),
                                         more=[fmt(getattr(r, col)) for _, col, fmt in cols[:2]]) for r in top.head(10).itertuples()]), "skill", f"nba-{slug}-top-10")
    heads = [c[0] for c in cols] + [rank_head]
    n = len(heads)
    grid = "34px minmax(0, 1fr) " + " ".join(["84px"] * n)
    # on a phone: the ranking column and the first extra; the rest (.opt) hidden
    low = {"Opp FG% at rim"}                 # lower is better: sorted that way first
    head = (f'<div role="row" class="trow thead" style="grid-template-columns: {grid}"><span role="columnheader">#</span>'
            f'<span role="columnheader">Player</span>'
            + "".join(f'<span role="columnheader" class="r{" opt" if 0 < i < n - 1 else ""}"><button class="sort{" on" if i == n - 1 else ""}" '
                      f'data-col="{i}"{" data-low" if x in low else ""} style="--accent: {side}">{B.e(x)}<span class="arrow" aria-hidden="true"></span></button></span>'
                      for i, x in enumerate(heads)) + "</div>")
    num = lambda v: "-1e9" if pd.isna(v) else f"{float(v):.6g}"
    rows = ""
    for i, r in enumerate(t.itertuples(), 1):
        cells = "".join(f'<span role="cell" class="num r{" opt" if 0 < j < n - 1 else ""}" data-v="{num(getattr(r, col))}" style="color: {B.MUTED}">{B.e(fmt(getattr(r, col)))}</span>'
                        for j, (_, col, fmt) in enumerate(cols))
        cells += f'<span role="cell" class="num r" data-v="{num(r.VAL)}" style="color: {B.INK}">{B.e(rank_fmt(r.VAL))}</span>'
        rows += (f'<div role="row" class="trow body{" more" if i > SHOW else ""}" style="grid-template-columns: {grid}">'
                 f'<span role="cell" class="num" style="color: {B.DIM}; font-size: 12px">{i}</span>'
                 + B.name_cell(r.Player, r.TEAM) + cells + "</div>")
    lg = t.attrs["league"]
    lg_line = {"rim-protection": f"League-wide, shots at the rim go in {lg * 100:.1f}% of the time. "
                                 "A saved/shot of +0.20 is about 2 points saved for every 10 shots he faces.",
               "offensive-rebounding": f"The league average is {lg * 100:.1f}%.",
               "catch-and-shoot": f"League-wide, catch-and-shoot threes go in {lg * 100:.1f}% of the time.",
               "pull-up": f"League-wide, pull-up jumpers make an effective {lg * 100:.1f}%.",
               "drives": f"League-wide, a drive a player finishes himself scores {lg:.2f} points.",
               "finishing": f"League-wide, shots in the restricted area go in {lg * 100:.1f}% of the time. Each player's "
                            "rate counts as if he'd also taken 150 at that rate.",
               "mid-range": f"League-wide, mid-range shots go in {lg * 100:.1f}% of the time. Each player's rate counts as "
                            "if he'd also taken 150 at that rate.",
               "defensive-playmaking": f"An average player gets {lg * 36:.1f} takeaways per 36 minutes.",
               "gravity": f"The average player NBA.com lists is {lg:+.1f}. A player needs {GRAV_MIN} tracked minutes to be "
                          "ranked, so a few hot weeks off the bench can't top it.",
               "shot-making": "Each player's total counts as if he'd also taken 150 shots at exactly the expected rate, so a "
                              "hot stretch on few shots can't top the list."}.get(
        slug, f"League-wide, these plays score {lg:.2f} points per possession.")
    return _head(B, d, slug, title, side, h, sub, card, tab=f"{title} leaders in the NBA") + f"""
<header class="hero" style="display: flex; flex-direction: column; gap: 14px">
<div style="font-size: 12px; letter-spacing: 0.12em; text-transform: uppercase; color: {B.DIM}">Skill rankings · {B.e(title)} · games through {B.day(d['today'])}</div>
<h1>{B.e(h)}</h1>
<p style="margin: 0; font-size: 19px; line-height: 1.5; max-width: 720px; color: {B.MUTED}">{B.e(sub)}</p>
<div style="display: flex; gap: 10px; flex-wrap: wrap">{B.share_button()}{B.save_button()}</div>
</header>
{_skillnav(slug)}
<section class="card" style="gap: 14px">
{B.section_head(f"The top {SHOW}" + (f" of {len(t)}" if len(t) > SHOW else ""), f"{define} {lg_line}", side)}
<div class="skctl"><input type="search" class="skfind" placeholder="Find a player" aria-label="Find a player in this ranking" autocomplete="off">{f'<button type="button" class="skall" data-n="{len(t)}">Show all {len(t)}</button>' if len(t) > SHOW else ""}</div>
<div role="table" class="tbl sk sortable collapsed" style="--n: 2" aria-label="{B.e(title)}">{head}{rows}</div>
<p class="sub sknone" hidden style="margin: 0">No player by that name qualifies for this ranking.</p>
<p class="sub" style="margin: 0; font-size: 12px">{B.e(NOTE)} <a href="method.html#m-skills" style="text-decoration: underline">How these work</a>.</p>
</section>
{_foot(B, d, image + SORT_JS)}"""


def hub_page(B, d, tables):
    cards_by, firsts = {}, []
    by_slug = {sp[0]: sp for sp in SKILLS}
    for spec in SKILLS:
        slug, title, noun, side, _, define, _, (rank_head, rank_fmt) = spec
        t = tables[slug].head(HUB_SHOW)
        firsts.append((title, t.iloc[0]))
        li = "".join(f'<li><span>{B.plink(r.Player)} {B.team_tag(r.TEAM)}</span><span class="num" style="color: {B.MUTED}">{B.e(rank_fmt(r.VAL))}</span></li>'
                     for r in t.itertuples())
        cards_by[slug] = (f'<section class="card"><h2><span class="mark" style="background: {side}"></span>{B.e(title)}</h2>'
                  f'<div class="sub">{B.e(rank_head)}</div><ol>{li}</ol>'
                  f'<a href="{path(slug)}" style="font-size: 13px; color: {B.MUTED}; text-decoration: underline">Top {SHOW} →</a></section>')
    cards = "".join(f'<h2 class="skgroup">{g}</h2><div class="hub">' + "".join(cards_by[x] for x in xs) + "</div>"
                    for g, xs in CATEGORIES)
    # find a player: his rank in every skill he qualifies for (Muse: the hub had no search). Names once, then each
    # skill's order as indexes into them, with the value as the skill page shows it
    import json
    names = sorted({p for t in tables.values() for p in t["Player"]})
    at = {n: i for i, n in enumerate(names)}
    skills = [[sp[0], sp[1], [[at[r.Player], sp[7][1](r.VAL)] for r in tables[sp[0]].itertuples()]] for sp in SKILLS]
    finder = ('<style>.skfind{font:inherit;font-size:14px;color:#EEF0F3;background:#0C0D10;border:1px solid #2A2E36;border-radius:999px;padding:7px 14px;max-width:100%}'
              '.skall{cursor:pointer;font:inherit;font-size:13px;color:#EEF0F3;background:transparent;border:1px solid #2A2E36;border-radius:999px;padding:6px 12px}</style>'
              f'<section class="card" style="gap: 10px"><h2 style="margin: 0">Find a player</h2>'
              f'<div class="sub">His rank in every skill he qualifies for (at least half his team\'s games and 12 minutes a game)</div>'
              f'<input type="search" id="hubfind" class="skfind" style="width: 300px" placeholder="Type a name" aria-label="Find a player\'s skill ranks" autocomplete="off">'
              f'<div id="hubpick" style="display: flex; flex-wrap: wrap; gap: 6px"></div><div id="hubres"></div></section>'
              f'<script>(function(){{const N={json.dumps([B.show(n) for n in names], ensure_ascii=False)},S={json.dumps(skills, ensure_ascii=False)};'
              r"""const fold=x=>x.normalize('NFD').replace(/[̀-ͯ]/g,'').toLowerCase().replace(/[.'’]/g,'');
const box=document.getElementById('hubfind'),pick=document.getElementById('hubpick'),res=document.getElementById('hubres');
const ord=n=>n+(['th','st','nd','rd'][(n%100-20)%10]||['th','st','nd','rd'][n%100]||'th');
function show(i){const rows=[];S.forEach(([slug,title,list])=>{const k=list.findIndex(x=>x[0]===i);if(k>=0)rows.push([k+1,list.length,slug,title,list[k][1]]);});
rows.sort((a,b)=>a[0]/a[1]-b[0]/b[1]);pick.innerHTML='';
res.innerHTML=rows.length?'<div class="sub" style="margin:4px 0 8px">'+N[i]+': ranked in '+rows.length+' of '+S.length+' skills, best first</div>'+rows.map(r=>
'<div style="display:grid;grid-template-columns:96px minmax(0,1fr) auto;gap:10px;padding:7px 0;border-bottom:1px solid #1A1C21"><span class="num">'+ord(r[0])+' <span style="color:#969CA7">of '+r[1]+'</span></span><a href="skills/'+r[2]+'.html" style="text-decoration:underline">'+r[3]+'</a><span class="num" style="color:#A3A8B2">'+r[4]+'</span></div>').join(''):
'<div class="sub">'+N[i]+' doesn’t qualify for any skill yet (needs half his team’s games and 12 minutes a game).</div>';}
box.addEventListener('input',()=>{const q=fold(box.value.trim());res.innerHTML='';pick.innerHTML='';if(q.length<2)return;
const hits=N.map((n,i)=>[n,i]).filter(([n])=>fold(n).includes(q));
if(hits.length===1){show(hits[0][1]);return;}
if(!hits.length){res.innerHTML='<div class="sub">No ranked player matches “'+box.value.trim()+'”.</div>';return;}
hits.slice(0,12).forEach(([n,i])=>{const b=document.createElement('button');b.type='button';b.className='skall';b.textContent=n;b.onclick=()=>{box.value=n;show(i);};pick.appendChild(b);});});
})();</script>""")
    rim = tables["rim-protection"].iloc[0]
    h = "Who adds the most in the NBA, skill by skill"
    sub = (f"{len(SKILLS)} skills, from rim protection to pull-up shooting, most ranked by what they add over an "
           f"average player on the same plays. Updated every night.")
    card = {"head": h, "tiles": [[title, B.last_name(B.show(r.Player)), None] for title, r in firsts[:3]]}
    return _head(B, d, None, "Skill rankings", OFF, h, sub, card, tab="NBA Skill Rankings") + f"""
<header class="hero" style="display: flex; flex-direction: column; gap: 14px">
<div style="font-size: 12px; letter-spacing: 0.12em; text-transform: uppercase; color: {B.DIM}">Skill rankings · {B.SEASON} · games through {B.day(d['today'])}</div>
<h1>{B.e(h)}</h1>
<p style="margin: 0; font-size: 19px; line-height: 1.5; max-width: 720px; color: {B.MUTED}">{B.e(sub)}</p>
<div>{B.share_button()}</div>
</header>
{_skillnav(None)}
{finder}
{cards}
<p class="sub" style="margin: 0; font-size: 12px">{B.e(NOTE)} <a href="method.html#m-skills" style="text-decoration: underline">How these work</a>.</p>
{_foot(B, d)}"""


def build(d, B, master):
    """[(relative path, html)]: the hub and every skill's page."""
    tables = boards(d, B, master)
    pages = [("skills.html", hub_page(B, d, tables))]
    for spec in SKILLS:
        pages.append((path(spec[0]), skill_page(B, d, spec, tables[spec[0]])))
    return pages
