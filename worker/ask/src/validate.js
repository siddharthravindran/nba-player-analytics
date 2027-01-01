// Checks a spec against the site's manifest before anything is drawn. Returns null when it's fine, else an error
// message the model can act on (it gets one repair). The checks follow ask_plot.py's _column / _season / _names.

const PLAYER_CHARTS = new Set(["player_bar", "player_scatter", "player_trend_seasons", "player_season_change"]);
const TEAM_CHARTS = new Set(["team_bar", "team_scatter"]);
const TEAMS = new Set(("ATL BOS BKN CHA CHI CLE DAL DEN DET GSW HOU IND LAC LAL MEM MIA MIL MIN NOP NYK OKC ORL PHI " +
  "PHX POR SAC SAS TOR UTA WAS").split(" "));
const FACTS = new Set(["bio", "players", "contracts", "awards", "deserving", "standings", "games", "stories", "injuries", "past_awards", "recent", "lineups", "trade", "needs", "cap", "untouchable", "picks", "bench", "playtypes", "career", "year", "market"]);
const LINEUP_STATS = new Set(["NET_RATING", "OFF_RATING", "DEF_RATING", "VS_EXP", "MIN"]);
const RECENT = new Set(["PTS", "REB", "AST", "STL", "BLK", "TOV", "MIN", "FG3M", "FG3A", "FGA", "FTA", "FG_PCT", "FG3_PCT", "FT_PCT", "EFG_PCT", "TS_PCT"]);

export function fold(s) {
  return String(s).normalize("NFKD").replace(/[\u0300-\u036f]/g, "").replace(/[øđłı]/g, (c) => ({ ø: "o", đ: "d", ł: "l", ı: "i" })[c])
    .toLowerCase().replace(/[.'’]/g, "").replace(/\s+/g, " ").trim();
}

export function validate(spec, man, names) {
  if (!spec || typeof spec !== "object") return "not a spec object";
  const c = spec.chart;
  if (spec.substitute && !String(spec.explanation || "").trim()) return "a substitute answer must say what's missing in explanation";
  if (c === "none") return spec.explanation ? null : "chart none needs an explanation";
  if (c === "clarify") return Array.isArray(spec.options) && spec.options.length >= 2 ? null : "clarify needs 2-4 options";

  const playerCols = { ...man.columns, ...(man.skill_columns || {}) };
  const column = (name, cols, what) => {
    if (!name) return `\`${what}\` is required for this chart`;
    if (!(name in cols)) return `column ${JSON.stringify(name)} does not exist. Closest: ${closest(name, Object.keys(cols)).join(", ")}`;
    return null;
  };
  const season = (s, what) => (s && !man.seasons.includes(s) ? `${what} ${JSON.stringify(s)} is not in the data (${man.seasons[0]} to ${man.season})` : null);

  for (const t of spec.teams || []) if (!TEAMS.has(t)) return `team ${JSON.stringify(t)} is not a three-letter team code`;
  const nameErr = checkNames(spec.players || [], names) || checkNames((spec.leave_out || []).filter((x) => !TEAMS.has(x)), names);
  if (nameErr) return nameErr;
  // contracts: season is the year a deal must run through ("paid through 2028-29"), so later seasons are fine
  const thru = c === "fact" && spec.fact === "contracts" && /^\d{4}-\d\d$/.test(spec.season || "") && spec.season > man.season;
  let e = (thru ? null : season(spec.season, "season")) || season(spec.season_from, "season_from");
  if (e) return e;

  if (PLAYER_CHARTS.has(c)) {
    e = column(spec.stat, playerCols, "stat");
    if (e) return e;
    if (c === "player_scatter" && (e = column(spec.stat_y, playerCols, "stat_y"))) return e;
    if (c === "player_trend_seasons" && !(spec.players || []).length) return "player_trend_seasons needs 1-4 players";
    if (c === "player_season_change" && !spec.season_from) return "player_season_change needs season_from";
    if (spec.stat.startsWith("SKILL_") && spec.season && spec.season !== man.season) return "skill grades exist for this season only";
    for (const f of spec.filters || []) if ((e = column(f.column, playerCols, "filter column"))) return e;
    return null;
  }
  if (TEAM_CHARTS.has(c)) {
    e = column(spec.stat, man.team_columns, "stat");
    if (e) return e;
    if (c === "team_scatter" && (e = column(spec.stat_y, man.team_columns, "stat_y"))) return e;
    return null;
  }
  if (c === "fact") {
    if (!FACTS.has(spec.fact)) return `fact must be one of ${[...FACTS].join(", ")}`;
    const races = (man.facts && man.facts.awards) || [];
    if (["awards", "deserving"].includes(spec.fact) && spec.award && !races.includes(spec.award))
      return `award ${JSON.stringify(spec.award)} is not a race here: ${races.join(", ")}`;
    if (spec.fact === "recent") {
      if (spec.last_n && spec.last_days) return "recent takes last_n or last_days, not both";
      if (spec.last_n != null && !(spec.last_n >= 1 && spec.last_n <= 82)) return "last_n must be 1 to 82";
      if (spec.last_days != null && !(spec.last_days >= 1 && spec.last_days <= 200)) return "last_days must be 1 to 200";
      if (spec.stat && !RECENT.has(spec.stat)) return `recent has only these stats: ${[...RECENT].join(", ")}`;
      if (spec.season && spec.season !== man.season) return "recent covers this season only";
    }
    if (spec.fact === "lineups") {
      if (spec.group_size != null && !(spec.group_size >= 2 && spec.group_size <= 5)) return "group_size must be 2 to 5";
      if (spec.stat && !LINEUP_STATS.has(spec.stat)) return `lineups ranks by null (adjusted) or ${[...LINEUP_STATS].join(", ")}`;
      if ((spec.players || []).length > 5) return "a lineup has at most five players";
      if (spec.season && spec.season !== man.season) return "lineups cover this season only";
    }
    if (spec.fact === "standings" && spec.stat && !["SEED_1", "TOP_4", "TOP_6", "PLAYOFFS", "TOP_10", "TITLE"].includes(spec.stat))
      return "standings stat is null or a goal: SEED_1, TOP_4, TOP_6, PLAYOFFS, TOP_10, TITLE";
    if (spec.fact === "bio" && !(spec.players || []).length && !(spec.teams || []).length) return "bio needs a player or a team";
    return null;
  }
  return `unknown chart ${JSON.stringify(c)}`;
}

// accent-folded, and never guesses between two players ("Mitchell")
function checkNames(list, names) {
  if (!list.length) return null;
  const folded = new Map();
  for (const n of names) if (!folded.has(fold(n))) folded.set(fold(n), n);
  for (const n of list) {
    const k = fold(n);
    if (folded.has(k)) continue;
    const inside = [...folded.keys()].filter((f) => f.includes(k));
    if (inside.length > 1) return `${JSON.stringify(n)} matches more than one player: ${inside.slice(0, 6).map((f) => folded.get(f)).join(", ")}. Use chart clarify.`;
    if (inside.length === 1) continue;
    return `no player named ${JSON.stringify(n)}. Closest: ${closest(k, [...folded.keys()]).map((f) => folded.get(f) || f).join(", ")}`;
  }
  return null;
}

function closest(name, options, n = 4) {
  const a = fold(name);
  return options.map((o) => [o, dist(a, fold(o))]).sort((x, y) => x[1] - y[1]).slice(0, n).map((x) => x[0]);
}

function dist(a, b) {
  const d = Array.from({ length: b.length + 1 }, (_, i) => i);
  for (let i = 1; i <= a.length; i++) {
    let prev = d[0];
    d[0] = i;
    for (let j = 1; j <= b.length; j++) {
      const t = d[j];
      d[j] = Math.min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] === b[j - 1] ? 0 : 1));
      prev = t;
    }
  }
  return d[b.length];
}

// "how I read your question": the line shown under every answer, built from the spec, not the model's words
export function describe(spec, man) {
  const parts = [];
  if (spec.chart === "fact") parts.push({ bio: "Player info", players: "Player ranking", contracts: "Contracts", awards: "Award odds",
    deserving: "Who deserves it", standings: "Standings", games: "Last night's games", stories: "Game stories",
    injuries: "Injuries", past_awards: "Past awards", recent: "Recent games", trade: spec.intent === "suggest" ? "Trade idea" : "Trade", needs: spec.intent === "suggest" ? "Trade targets" : "Team needs", cap: "Cap picture", untouchable: "Untouchable?", picks: "Draft picks", bench: "Bench vs starters", playtypes: "Play types", career: "Career", year: "Best of 2026", market: "What teams pay for" }[spec.fact]);
  if (spec.fact === "recent") parts.push(spec.last_days ? `last ${spec.last_days} days` : `last ${spec.last_n || 10} games`);
  if (spec.stat) parts.push(spec.stat_y ? `${spec.stat} vs ${spec.stat_y}` : spec.stat);
  if (spec.award) parts.push(spec.award);
  if (spec.players && spec.players.length) parts.push(spec.players.join(", "));
  if (spec.teams && spec.teams.length) parts.push(spec.teams.join(", "));
  if (spec.leave_out && spec.leave_out.length) parts.push(`without ${spec.leave_out.join(", ")}`);
  if (spec.positions && spec.positions.length) parts.push(spec.positions.join("/"));
  if (spec.chart !== "fact") {
    parts.push(spec.season_from ? `${spec.season_from} → ${spec.season || man.season}` : spec.season || man.season);
    if (spec.season_type === "Playoffs") parts.push("playoffs");
  }
  for (const f of spec.filters || []) parts.push(`${f.column} ${f.op} ${f.value}`);
  if (spec.top_n) parts.push(`${spec.direction === "bottom" ? "bottom" : "top"} ${spec.top_n}`);
  return parts.filter(Boolean).join(" · ");
}
