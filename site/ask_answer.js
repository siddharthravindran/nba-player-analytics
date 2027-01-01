// Ask's answer display (docs/ask_design.md). The Worker returns a checked spec; this file fetches the numbers from
// the site's own ask/ data files and draws the answer. The model never writes a number: every value shown here
// comes from those files. Loaded on the first question, so pages that never use Ask don't pay for it.
(function () {
  "use strict";
  var BASE = "/ask/";
  var cache = {};
  function get(p) {
    if (!cache[p]) cache[p] = fetch(BASE + p).then(function (r) { if (!r.ok) throw new Error("missing " + p); return r.json(); });
    return cache[p];
  }
  var search = null;
  function pages() {           // player name -> his page, from the site search index
    if (!search) search = fetch("/search.json").then(function (r) { return r.json(); }).then(function (rows) {
      var m = {}; rows.forEach(function (r) { if (r[1] && r[1].indexOf("players/") === 0) m[fold(r[0])] = r[1]; }); return m;
    }).catch(function () { return {}; });
    return search;
  }

  var TEAMS = { ATL: "Hawks", BOS: "Celtics", BKN: "Nets", CHA: "Hornets", CHI: "Bulls", CLE: "Cavaliers", DAL: "Mavericks",
    DEN: "Nuggets", DET: "Pistons", GSW: "Warriors", HOU: "Rockets", IND: "Pacers", LAC: "Clippers", LAL: "Lakers",
    MEM: "Grizzlies", MIA: "Heat", MIL: "Bucks", MIN: "Timberwolves", NOP: "Pelicans", NYK: "Knicks", OKC: "Thunder",
    ORL: "Magic", PHI: "76ers", PHX: "Suns", POR: "Trail Blazers", SAC: "Kings", SAS: "Spurs", TOR: "Raptors", UTA: "Jazz", WAS: "Wizards" };
  var TEAM_FILE = function (t) { return (TEAMS[t] || t).toLowerCase().replace(/ /g, "-").replace("76ers", "76ers") + ".html"; };
  var COLORS = ["#6EA8FF", "#F6AD55", "#A78BFA", "#4FD1C5"];
  var MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

  function fold(s) {
    return String(s).normalize("NFKD").replace(/[\u0300-\u036f]/g, "").replace(/[øđłı]/g, function (c) { return { "ø": "o", "đ": "d", "ł": "l", "ı": "i" }[c]; })
      .toLowerCase().replace(/[.'’]/g, "").replace(/\s+/g, " ").trim()
      .replace(/\bschroeder\b/g, "schroder");   // Dec 25: "What about Schroeder" missed Dennis Schroder
  }
  // how many players the ratings rank: ranks are set over everyone rated, and the file keeps fewer rows (Dec 25: "335th of 330")
  function poolN(all) { var m = all.length; all.forEach(function (r) { if (+r.RANK > m) m = +r.RANK; }); return m; }
  function esc(s) { return String(s == null ? "" : s).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); }
  function day(iso) { if (!iso) return ""; var p = iso.split("-"); return MONTHS[+p[1] - 1] + " " + (+p[2]); }
  var BLANK = { chart: "fact", last_n: null, last_days: null, leave_out: [], stat: null, stat_y: null, season: null, season_from: null, season_type: "Regular Season", players: [], teams: [],
    positions: [], filters: [], top_n: 10, direction: "top", fact: null, award: null, options: [], reason: null, title: "", explanation: "", substitute: false, second: null, group_size: null };
  function F(q, spec) { return { q: q, spec: spec ? Object.assign({}, BLANK, spec) : null }; }     // a follow-up button
  function card(name) { return { chart: "fact", fact: "players", players: [name] }; }
  function last(n) { var p = String(n).split(" "); return p.length > 1 && /^(Jr|Sr|II|III|IV)\.?$/.test(p[p.length - 1]) ? p[p.length - 2] : p[p.length - 1]; }
  function pct(v) { return v == null ? "—" : (v * 100 >= 99.5 ? ">99" : v * 100 < 0.5 && v > 0 ? "<1" : Math.round(v * 100)) + "%"; }
  // "\u2060" (word joiner) keeps "−$139M" on one line (Dec 27: it split after the minus on phones)
  function money(m) { return m == null ? "—" : (m < 0 ? "−\u2060" : "") + "$" + (Math.abs(m) >= 9.95 ? Math.round(Math.abs(m)) : Math.abs(m).toFixed(1)) + "M"; }
  function fmt(v, info) {
    if (v == null || isNaN(v)) return "—";
    var f = info && info.fmt;
    if (info && info.dec) return (+v).toFixed(info.dec);
    if (f === "pct") return (v * 100).toFixed(1) + "%";
    if (f === "pct100") return (+v).toFixed(1) + "%";
    if (Number.isInteger(v)) return String(v);
    var a = Math.abs(v);
    return a >= 1000 ? v.toFixed(0) : a < 1 ? v.toFixed(2) : v.toFixed(1);
  }
  function signed(v, info) { var s = fmt(Math.abs(v), info); return (v > 0 ? "+" : v < 0 ? "−" : "") + s; }

  // a name as the spec gives it -> the one row name it means (the Worker already refused ambiguous ones)
  function resolver(names) {
    var byFold = {}; names.forEach(function (n) { byFold[fold(n)] = byFold[fold(n)] || n; });
    return function (q) {
      var f = fold(q);
      if (byFold[f]) return byFold[f];
      var hits = Object.keys(byFold).filter(function (k) { return (" " + k + " ").indexOf(" " + f + " ") >= 0; });
      return hits.length === 1 ? byFold[hits[0]] : null;
    };
  }

  // ---------- player rows ----------
  async function rows(man, seasons, stats) {
    // rows for the given seasons with the given columns: {season, playoffs, player, team, pos, v: {col: value}}
    var dirs = {};
    seasons.forEach(function (s) { dirs[s === man.season ? "p/cur/" : "p/hist/"] = 1; });
    var out = [];
    for (var dir in dirs) {
      var cur = dir === "p/cur/";
      var cols = stats.filter(function (c) { return cur || c.indexOf("SKILL_") !== 0; });
      var got = await Promise.all([get(dir + "_rows.json")].concat(cols.map(function (c) { return get(dir + c + ".json"); })));
      var R = got[0];
      for (var i = 0; i < R.length; i++) {
        if (seasons.indexOf(R[i][0]) < 0) continue;
        var v = {};
        for (var k = 0; k < cols.length; k++) v[cols[k]] = got[k + 1][i];
        out.push({ season: R[i][0], playoffs: R[i][1], player: R[i][2], team: R[i][3], pos: R[i][4], v: v });
      }
    }
    return out;
  }
  // "aren't on the Spurs", "besides Curry": spec.leave_out holds team codes and player names
  function outSet(spec) { var s = {}; (spec.leave_out || []).forEach(function (x) { s[TEAMS[x] ? x : fold(x)] = 1; }); return s; }
  function leftOut(out, team, player) { return !!(out[team] || (player && out[fold(player)])); }
  function posSet(man, list) {
    var s = {};
    (list || []).forEach(function (p) { var g = man.positions[p]; (Array.isArray(g) ? g : [p]).forEach(function (x) { s[x] = 1; }); });
    return Object.keys(s).length ? s : null;
  }
  function passes(r, f) {
    var v = r.v[f.column];
    if (v == null) return false;
    switch (f.op) { case ">=": return v >= f.value; case ">": return v > f.value; case "<=": return v <= f.value;
      case "<": return v < f.value; case "==": return v === f.value; case "!=": return v !== f.value; }
    return true;
  }
  // "PG, SG, SF, PF" reads as "everyone but centers", "PG, SG" as "guards only" (Dec 27: four names joined by "and")
  function posWords(ps) {
    var N = { PG: "point guards", SG: "shooting guards", SF: "small forwards", PF: "power forwards", C: "centers" }, all = ["PG", "SG", "SF", "PF", "C"];
    var k = all.filter(function (p) { return ps.indexOf(p) >= 0; }).join(","), out = all.filter(function (p) { return ps.indexOf(p) < 0; });
    var G = { "PG,SG": "guards", "SF,PF": "forwards", "PF,C": "bigs", "SG,SF": "wings", "SF,PF,C": "forwards and centers", "PG,SG,SF": "guards and wings" };
    if (G[k]) return G[k] + " only";
    if (out.length === 1) return "everyone but " + N[out[0]];
    if (out.join(",") === "PG,SG") return "everyone but guards";
    return ps.map(function (p) { return N[p] || p; }).join(", ") + " only";
  }
  function info(man, c) { return man.columns[c] || (man.skill_columns || {})[c] || (man.team_columns || {})[c] || { label: c, fmt: "num" }; }
  // team charts read the team entry first: a name can mean a percent for players (TM_TOV_PCT 12.3) and a share for teams (0.144) (Dec 27)
  function tinfo(man, c) { return (man.team_columns || {})[c] || info(man, c); }
  // one row per player-season: a traded player's rows are folded into the one with the most games
  function onePer(list) {
    var best = {};
    list.forEach(function (r) { var k = r.player + "|" + r.season; if (!best[k] || (r.v.GP || 0) > (best[k].v.GP || 0)) best[k] = r; });
    return Object.keys(best).map(function (k) { return best[k]; });
  }
  async function selected(man, spec, seasons, extra) {
    var need = {}; [spec.stat, spec.stat_y, "GP"].concat(extra || []).forEach(function (c) { if (c) need[c] = 1; });
    (spec.filters || []).forEach(function (f) { need[f.column] = 1; });
    var all = await rows(man, seasons, Object.keys(need));
    var gone = outSet(spec), po = spec.season_type === "Playoffs" ? 1 : 0, ps = posSet(man, spec.positions), tm = spec.teams || [];
    var named = null;
    if ((spec.players || []).length) {
      var res = resolver(all.map(function (r) { return r.player; }));
      named = {}; spec.players.forEach(function (p) { var n = res(p); if (n) named[n] = 1; });
    }
    return { all: all, keep: function (r, withFilters, anyone) {
      return r.playoffs === po && !leftOut(gone, r.team, r.player) && (!ps || ps[r.pos]) && (!tm.length || tm.indexOf(r.team) >= 0) && (!named || anyone || named[r.player])
        && (!withFilters || (spec.filters || []).every(function (f) { return passes(r, f); }));
    }, named: named };
  }

  // ---------- who can be ranked ----------
  // The same minimums as the All stats tab on the player pages (manifest.minimums, from site/all_stats.py): rotation
  // players, and enough attempts for a percentage. A minimum the fan sets on the same thing replaces the site's.
  function siteMin(man, spec) {
    var M = man.minimums, stats = [spec.stat, spec.stat_y].filter(function (c) { return c && c.indexOf("SKILL_") !== 0; });
    if (!M || !stats.length) return { rot: false, vols: [], cols: [] };
    var set = {}; (spec.filters || []).forEach(function (f) { set[f.column] = 1; });
    var rot = !set.GP && !set.MIN, vols = [];
    stats.forEach(function (c) { var m = M.columns[c]; if (m && !set[m[0]]) vols.push({ stat: c, col: m[0], need: m[1], times: m[2] || 1 }); });
    return { rot: rot, vols: vols, cols: (rot ? [M.rotation] : []).concat(vols.map(function (v) { return v.col; }), vols.length && M.floor ? ["GP", M.floor] : []) };
  }
  function total(r, v) { return Math.floor((r.v[v.col] || 0) * r.v.GP + 0.5 + 1e-6); }     // attempts in all, as all_stats.total
  var EXACT = { FGA: 1, FG3A: 1, FTA: 1 };       // exact this season; checked as shown, one decimal (all_stats.a_game)
  function aGame(r, v) { var x = r.v[v.col] || 0; return EXACT[v.col] ? Math.floor(x * 10 + 0.5 + 1e-6) / 10 : x; }
  function enough(r, v, man) { return aGame(r, v) >= v.need && (!man.minimums.floor || total(r, v) >= r.v[man.minimums.floor] * v.times); }
  function qualifies(r, sm, man) {
    return (!sm.rot || r.v[man.minimums.rotation] === 1) && sm.vols.every(function (v) { return enough(r, v, man); });
  }
  function minNote(man, sm) {
    if (!sm.rot && !sm.vols.length) return "";
    var M = man.minimums, t = sm.rot ? "Ranks rotation players: " + M.min + "+ minutes a game in at least half their team’s games" : "Ranks players";
    sm.vols.forEach(function (v, i) { t += (i ? " and " : ", with ") + v.need + "+ " + unit(man, v) + " a game"; });
    if (sm.vols.length && M.floor) t += " (" + 25 * Math.max.apply(null, sm.vols.map(function (v) { return v.times; })) + "+ in all, once teams have played 25)";
    return '<p class="ask-sub">' + esc(t) + ".</p>";
  }
  function unit(man, v) { return info(man, v.stat).unit || "attempts"; }
  // everyone who can be ranked in spec.stat, best first, with ties sharing a rank; and the named players' own rows
  async function ranking(man, spec) {
    var season = spec.season || man.season, st = spec.stat, inf = info(man, st), sm = siteMin(man, spec), ours = /^OUR_/.test(st || "");
    var sel = await selected(man, spec, [season], ours ? sm.cols.concat(["GP", "MIN"]) : sm.cols);
    var of = function (anyone, filters) { return onePer(sel.all.filter(function (r) { return r.season === season && sel.keep(r, filters, anyone) && r.v[st] != null; })); };
    var any = of(true, true), pool = any.filter(function (r) { return qualifies(r, sm, man); }), lower = !!inf.lower_better, ranks = {};
    pool.sort(function (a, b) { return lower ? a.v[st] - b.v[st] : b.v[st] - a.v[st]; });
    pool.forEach(function (r, i) { ranks[r.player] = i && pool[i - 1].v[st] === r.v[st] ? ranks[pool[i - 1].player] : i + 1; });
    // our ratings leave out players under the rating's own minimum (no number at all), so say who and why (Dec 31: "best
    // Pistons player" skipped Cade Cunningham silently; "include Elijah Harkless" said "no our rating to show for that")
    var stn = ours && season === man.season ? await get("f/standings.json") : [];
    var unrated = function (anyone, filters) {
      if (!ours) return [];
      var all = sel.all.filter(function (r) { return r.season === season; }), top = {};
      all.forEach(function (r) { top[r.team] = Math.max(top[r.team] || 0, r.v.GP || 0); });
      stn.forEach(function (x) { if (x.W + x.L) top[x.TEAM] = x.W + x.L; });     // this season: the team's real games played
      return onePer(all.filter(function (r) { return sel.keep(r, filters, anyone) && r.v[st] == null && (r.v.GP || 0) > 0; }))
        .map(function (r) { return Object.assign({}, r, { ourNeed: ourNeed(r, season === man.season, top) }); });
    };
    return { pool: pool, ranks: ranks, named: sel.named ? of(false, false) : null, sm: sm, inf: inf, lower: lower,
             rest: any.filter(function (r) { return !qualifies(r, sm, man); }),
             unratedTeam: unrated(true, true), unratedNamed: sel.named ? unrated(false, false) : [] };
  }
  function whyNot(man, sm, r) {          // why a named player has a number but no rank
    if (sm.rot && r.v[man.minimums.rotation] !== 1) return "he hasn’t played enough to be ranked";
    var v = sm.vols.filter(function (x) { return !enough(r, x, man); })[0];
    if (v && aGame(r, v) >= v.need) return "that’s on only " + (r.season === man.season && EXACT[v.col] ? "" : "about ") + total(r, v) + " " + unit(man, v) + " all season, and it takes " + r.v[man.minimums.floor] * v.times + " to be ranked";
    return v ? "that’s on " + (+(r.v[v.col] || 0)).toFixed(1) + " " + unit(man, v) + " a game, and it takes " + v.need + "+ to be ranked" : "he doesn’t meet the minimum you set";
  }
  function ourNeed(r, cur, top) {
    var gp = r.v.GP || 0, mn = +(r.v.MIN || 0), minMin = cur ? 10 : 15, games = cur ? top[r.team] || 0 : Math.max.apply(null, Object.keys(top).map(function (k) { return top[k]; }));
    var needG = Math.ceil(games / 2), g = gp + (gp === 1 ? " game" : " games");
    if (mn < minMin) return { short: mn.toFixed(1) + " minutes a game", long: cur ? "he plays " + mn.toFixed(1) + " minutes a game (" + g + "), and our rating needs " + minMin + "+" : "he played " + mn.toFixed(1) + " minutes a game (" + g + "), and our rating needs " + minMin + "+" };
    if (gp < needG) return { short: gp + " of " + games + " games", long: cur ? "he’s played " + g + " of his team’s " + games + ", and our rating needs half (" + needG + ")" : "he played " + g + ", and our rating needs " + needG + " (half the season)" };
    return { short: "under the minimum", long: "he’s under our rating’s minimum" };
  }
  function lc(label) { return label.replace(/^[A-Z](?=[a-z])/, function (c) { return c.toLowerCase(); }); }

  // ---------- drawing ----------
  async function nameLink(n) {
    var m = await pages(), f = m[fold(n)];
    return f ? '<a href="/' + f + '">' + esc(n) + "</a>" : esc(n);
  }
  var FOLD_AT = 7, SHOW = 5;    // lists longer than 7 show the top 5 and a "Show all" button
  function more(n) { return n > FOLD_AT ? '<button type="button" class="ask-all" onclick="this.parentNode.classList.add(\'all\');this.remove()">Show all ' + n + "</button>" : ""; }
  function narrow(items) {      // everyone within ~30% of the top value: bars from zero would all look the same
    var v = items.map(function (x) { return x.v; }), hi = Math.max.apply(null, v), lo = Math.min.apply(null, v);
    return items.length > 1 && lo > 0 && (hi - lo) / hi < 0.3;
  }
  function dots(items, inf, lower, avg, league) {
    // a dot per row on one shared axis, zoomed to the band, with the average of everyone who qualified
    var v = items.map(function (x) { return x.v; }).concat(avg != null ? [avg] : []), hi = Math.max.apply(null, v), lo = Math.min.apply(null, v);
    var pad = (hi - lo) * 0.12 || Math.abs(hi) * 0.05 || 1, a = lo - pad, b = hi + pad, at = function (x) { return Math.round((x - a) / (b - a) * 1000) / 10; };
    var html = "";
    for (var i = 0; i < items.length; i++) {
      var x = items[i];
      html += '<div class="ab-row' + (items.length > FOLD_AT && i >= SHOW ? " ab-x" : "") + '"><span class="ab-n">' + (x.n || i + 1) + '</span><span class="ab-who">' + (x.link || esc(x.name))
        + (x.team ? ' <span class="ab-tm">' + esc(x.team) + "</span>" : "") + (x.sub ? '<span class="ab-s">' + esc(x.sub) + "</span>" : "") + '</span><span class="ab-v">' + esc(x.label != null ? x.label : fmt(x.v, inf)) + "</span>"
        + '<span class="ab-dot">' + (avg != null ? '<b style="left:' + at(avg) + '%"></b>' : "") + '<i style="left:' + at(x.v) + '%"></i></span></div>';
    }
    var ap = avg != null ? at(avg) : null, end = function (pos, x) { return ap != null && Math.abs(ap - pos) < 22 ? "<span></span>" : "<span>" + esc(fmt(x, inf)) + "</span>"; };
    var scale = '<div class="ab-scale">' + end(0, a) + (ap != null ? '<span class="ab-avg" style="left:' + Math.min(88, Math.max(8, ap)) + '%">' + (league ? "league avg " : "avg ") + esc(fmt(avg, inf)) + "</span>" : "") + end(100, b) + "</div>";
    return '<p class="ask-sub">' + (lower ? "Lower is better. " : "") + "Dots on a zoomed-in scale" + (avg != null ? (league ? "; the line is the league average (every qualifier, all teams)" : "; the line is the average of everyone who qualified") : "") + ".</p>"
      + '<div class="ab">' + html + scale + more(items.length) + "</div>";
  }
  async function bars(items, inf, lower, opts) {
    if (opts && opts.dots && narrow(items)) return dots(items, inf, lower, opts.avg, opts.league);
    // items: [{name, team, v}] in the order asked. Bar length is the value itself, measured from zero (so 40% is twice
    // 20%); with negatives, bars run left or right of a zero line. Lower-is-better stats say so in words.
    if (!items.length) return '<p class="ask-none">No one matches that.</p>';
    var vals = items.map(function (x) { return x.v; }), hi = Math.max(0, Math.max.apply(null, vals)), lo = Math.min(0, Math.min.apply(null, vals));
    var span = hi - lo || 1, zero = -lo / span;
    var html = "";
    for (var i = 0; i < items.length; i++) {
      var x = items[i], a = (Math.min(x.v, 0) - lo) / span, b = (Math.max(x.v, 0) - lo) / span;
      var left = Math.round(a * 1000) / 10, w = Math.max(1.5, Math.round((b - a) * 1000) / 10);
      html += '<div class="ab-row' + (x.hl ? " ab-hl" : items.length > FOLD_AT && i >= SHOW ? " ab-x" : "") + '"><span class="ab-n">' + (x.n || i + 1) + '</span><span class="ab-who">' + (x.link || esc(x.name))
        + (x.team ? ' <span class="ab-tm">' + esc(x.team) + "</span>" : "") + (x.sub ? '<span class="ab-s">' + esc(x.sub) + "</span>" : "") + '</span><span class="ab-v">' + esc(x.label != null ? x.label : fmt(x.v, inf)) + "</span>"
        + '<span class="ab-bar">' + (lo < 0 ? '<b style="left:' + Math.round(zero * 1000) / 10 + '%"></b>' : "") + '<i style="left:' + left + "%;width:" + w + '%"></i></span></div>';
    }
    return (lower ? '<p class="ask-sub">Lower is better, so the shortest bars are the best.</p>' : "") + '<div class="ab">' + html + more(items.length) + "</div>";
  }
  function axisTicks(lo, hi) { var d = hi - lo || 1; return [lo, lo + d / 2, hi]; }
  function scatter(points, ix, iy, opts) {
    // points: [{name, x, y, hl}]; one axis each, the named or best few labeled
    var W = 340, H = 250, L = 40, B = 30, T = 10, R = 10;
    var xs = points.map(function (p) { return p.x; }), ys = points.map(function (p) { return p.y; });
    var x0 = Math.min.apply(null, xs), x1 = Math.max.apply(null, xs), y0 = Math.min.apply(null, ys), y1 = Math.max.apply(null, ys);
    var px = function (v) { return L + (x1 === x0 ? 0.5 : (v - x0) / (x1 - x0)) * (W - L - R); };
    var py = function (v) { return H - B - (y1 === y0 ? 0.5 : (v - y0) / (y1 - y0)) * (H - B - T); };
    var s = '<svg class="as" viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="' + esc(ix.label + " against " + iy.label) + '">';
    axisTicks(y0, y1).forEach(function (v) { s += '<line x1="' + L + '" x2="' + (W - R) + '" y1="' + py(v) + '" y2="' + py(v) + '" class="g"/><text x="' + (L - 5) + '" y="' + (py(v) + 3) + '" text-anchor="end">' + esc(fmt(v, iy)) + "</text>"; });
    axisTicks(x0, x1).forEach(function (v, i) { s += '<text x="' + px(v) + '" y="' + (H - B + 14) + '" text-anchor="' + (i === 2 ? "end" : "middle") + '">' + esc(fmt(v, ix)) + "</text>"; });
    s += '<text x="' + ((L + W - R) / 2) + '" y="' + (H - 2) + '" text-anchor="middle" class="al">' + esc(ix.label) + " →</text>";
    points.forEach(function (p) {
      s += '<circle cx="' + px(p.x).toFixed(1) + '" cy="' + py(p.y).toFixed(1) + '" r="' + (p.hl ? 4.5 : 3.2) + '" class="' + (p.hl ? "d hl" : "d") + '"><title>'
        + esc(p.name + ": " + fmt(p.x, ix) + ", " + fmt(p.y, iy)) + "</title></circle>";
    });
    var placed = [];          // a label that would overlap one already drawn is left to the dot's hover text
    points.filter(function (p) { return p.hl; }).slice(0, 8).forEach(function (p) {
      var label = opts && opts.short ? p.name : last(p.name), tw = label.length * 6.2 + 8;   // rough width at 11px
      var x = px(p.x), y = py(p.y), anchor = x + tw > W ? "end" : "start";
      var x0 = anchor === "end" ? x - tw : x, box = [x0, y - 9, x0 + tw, y + 4];
      if (placed.some(function (b) { return box[0] < b[2] && b[0] < box[2] && box[1] < b[3] && b[1] < box[3]; })) return;
      placed.push(box);
      s += '<text x="' + (x + (anchor === "end" ? -7 : 7)) + '" y="' + (py(p.y) + 3) + '" text-anchor="' + anchor + '" class="lb">' + esc(label) + "</text>";
    });
    return '<div class="as-y">' + esc(iy.label) + " ↑</div>" + s + "</svg>";
  }
  function lines(series, seasons, inf) {
    // series: [{name, pts: {season: v}}]; one line per player, a legend under it
    var W = 340, H = 220, L = 40, B = 26, T = 10, R = 12, vals = [];
    series.forEach(function (s) { for (var k in s.pts) vals.push(s.pts[k]); });
    if (!vals.length) return '<p class="ask-none">No seasons to show.</p>';
    var y0 = Math.min.apply(null, vals), y1 = Math.max.apply(null, vals);
    if (y0 === y1) { y0 -= 1; y1 += 1; }
    var px = function (i) { return L + (seasons.length === 1 ? 0.5 : i / (seasons.length - 1)) * (W - L - R); };
    var py = function (v) { return H - B - (v - y0) / (y1 - y0) * (H - B - T); };
    var s = '<svg class="as" viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="' + esc(inf.label + " by season") + '">';
    axisTicks(y0, y1).forEach(function (v) { s += '<line x1="' + L + '" x2="' + (W - R) + '" y1="' + py(v) + '" y2="' + py(v) + '" class="g"/><text x="' + (L - 5) + '" y="' + (py(v) + 3) + '" text-anchor="end">' + esc(fmt(v, inf)) + "</text>"; });
    var step = Math.ceil(seasons.length / 6);
    seasons.forEach(function (se, i) { if (i % step === 0 || i === seasons.length - 1) s += '<text x="' + px(i) + '" y="' + (H - B + 15) + '" text-anchor="middle">’' + esc(se.slice(-2)) + "</text>"; });
    series.forEach(function (sr, k) {
      var d = "", pen = "M";
      seasons.forEach(function (se, i) { var v = sr.pts[se]; if (v == null) { pen = "M"; return; } d += pen + px(i).toFixed(1) + " " + py(v).toFixed(1) + " "; pen = "L"; });
      s += '<path d="' + d + '" fill="none" stroke="' + COLORS[k] + '" stroke-width="2" stroke-linejoin="round"/>';
      seasons.forEach(function (se, i) { var v = sr.pts[se]; if (v != null) s += '<circle cx="' + px(i).toFixed(1) + '" cy="' + py(v).toFixed(1) + '" r="4" fill="' + COLORS[k] + '" stroke="#1A1D24" stroke-width="2"><title>' + esc(sr.name + ", " + se + ": " + fmt(v, inf)) + "</title></circle>"; });
    });
    var leg = series.map(function (sr, k) { return '<span><i style="background:' + COLORS[k] + '"></i>' + esc(sr.name) + "</span>"; }).join("");
    return s + '</svg><div class="as-leg">' + leg + "</div>";
  }
  function table(head, body, keep) {
    var fold = !keep && body.length > FOLD_AT;
    return '<div class="atw"><table class="at"><thead><tr>' + head.map(function (h) { return "<th>" + esc(h) + "</th>"; }).join("") + "</tr></thead><tbody>"
      + body.map(function (r, i) { return "<tr" + (fold && i >= SHOW ? ' class="ab-x"' : "") + ">" + r.map(function (c) { return "<td>" + c + "</td>"; }).join("") + "</tr>"; }).join("") + "</tbody></table>" + (fold ? more(body.length) : "") + "</div>";
  }
  function kv(hl, pairs) {        // hl: the label to highlight (optional)
    if (Array.isArray(hl)) { pairs = hl; hl = null; }
    return '<dl class="akv">' + pairs.filter(function (p) { return p[1] != null && p[1] !== ""; }).map(function (p) { var c = p[0] === hl ? ' class="hl"' : ""; return "<dt" + c + ">" + esc(p[0]) + "</dt><dd" + c + ">" + p[1] + "</dd>"; }).join("") + "</dl>";
  }

  function lead(items, inf, verb) {     // "Name leads at 31.2, ahead of Name2 (29.8)."
    var a = items[0], b = items[1], v = function (x) { return x.label != null ? x.label : fmt(x.v, inf); };
    // always name the stat: "leads in shots per 36 minutes at 21.4", never a bare number (user, Dec 23)
    var what = inf && inf.label ? (/^ha(s|ve) the/.test(verb) ? " " : " in ") + lc(inf.label) : "";
    return "<b>" + esc(a.name) + "</b> " + verb + esc(what) + " at " + esc(v(a)) + (b ? ", then " + esc(b.name) + " at " + esc(v(b)) : "") + ".";
  }
  // ---------- charts ----------
  var DRAW = {};
  DRAW.player_bar = async function (man, spec, extra) {
    var R = await ranking(man, spec), inf = R.inf, lower = R.lower, list = R.pool;
    if (R.named) return namedBar(man, spec, R, (extra || {}).question || "");
    if (spec.direction === "bottom") list = list.slice().reverse();
    var avg = list.length ? list.reduce(function (t, r) { return t + r.v[spec.stat]; }, 0) / list.length : null, lg = false;
    // Muse Rockets #3 (Dec 29): one team's 3 qualifiers drew "avg 1.03", their own average. A team's list is measured
    // against the league instead: the average of every qualifier, all teams.
    if ((spec.teams || []).length && !(spec.players || []).length) { try {
      var L = (await ranking(man, Object.assign({}, spec, { teams: [] }))).pool;
      if (L.length >= 10) { avg = L.reduce(function (t, r) { return t + r.v[spec.stat]; }, 0) / L.length; lg = true; } } catch (e) {} }
    list = list.slice(0, Math.min(spec.top_n || 15, 25));
    var items = await Promise.all(list.map(async function (r) { return { name: r.player, team: r.team, v: r.v[spec.stat], n: spec.direction === "bottom" ? null : R.ranks[r.player], link: await nameLink(r.player) }; }));
    var verdict = items.length ? lead(items, inf, spec.direction === "bottom" ? (lower ? "has the highest" : "has the lowest") : "leads") : "";
    // a list cut by another stat ("chucker": below-average true shooting): show that stat too, so the cut can be checked
    var cutNote = "";
    (spec.filters || []).forEach(function (f) {
      var ci = (man.columns || {})[f.column];
      if (!ci || f.column === "GP" || f.column === "MIN" || f.column === spec.stat) return;
      var vals = list.slice(0, 6).map(function (r) { return esc(last(r.player)) + " " + esc(fmt(r.v[f.column], ci)); });
      if (vals.length) cutNote += '<p class="ask-sub">' + esc(ci.label || f.column) + " (only players " + esc(f.op === "<" ? "under" : f.op === "<=" ? "at or under" : f.op === ">" ? "over" : f.op === ">=" ? "at or over" : f.op) + " " + esc(fmt(f.value, ci)) + "): " + vals.join(", ") + ".</p>";
    });
    // one team's list: name its rotation players left off for too few plays (Muse Rockets #3, Dec 29: "Sengun and Amen
    // def run pick n rolls" when Sengun wasn't ranked as a ball handler, and the answer didn't say why)
    if ((spec.teams || []).length && !(spec.players || []).length && R.rest && R.rest.length && man.minimums) {
      var off = R.rest.filter(function (r) { return r.v[man.minimums.rotation] === 1; }).sort(function (a, b) { return (b.v.MIN || 0) - (a.v.MIN || 0); }).slice(0, 4);
      if (off.length) {
        var why = off.map(function (r) { return whyNot(man, R.sm, r); }), re = /^that’s on ([\d.]+) (.+?) a game, and it takes (.+?) to be ranked$/;
        var m0 = why.map(function (w) { return w.match(re); }), same = m0.every(function (m) { return m && m[2] === m0[0][2] && m[3] === m0[0][3]; });
        cutNote += '<p class="ask-sub">' + (same ? "Not ranked, under " + esc(m0[0][3].replace(/\+$/, "")) + " " + esc(m0[0][2]) + " a game: " + off.map(function (r, i) { return esc(r.player) + " (" + m0[i][1] + ")"; }).join(", ")
          : "Not ranked: " + off.map(function (r, i) { return esc(r.player) + " (" + esc(why[i]) + ")"; }).join("; ")) + ".</p>";
      }
    }
    if ((spec.teams || []).length && !(spec.players || []).length && R.unratedTeam && R.unratedTeam.length) {
      var un = R.unratedTeam.filter(function (r) { return (r.v.MIN || 0) >= 15; }).sort(function (a, b) { return (b.v.MIN || 0) - (a.v.MIN || 0); }).slice(0, 4);
      if (un.length) cutNote += '<p class="ask-sub">Not rated yet, under half the team’s games or 10 minutes a game: ' + un.map(function (r) { return esc(r.player) + " (" + esc(r.ourNeed.short) + ")"; }).join(", ") + ".</p>";
    }
    return { html: await bars(items, inf, lower, { dots: true, avg: avg, league: lg }) + cutNote + (items.length ? minNote(man, R.sm) : ""), verdict: verdict, source: inf.page || "players.html", follow: barFollow(man, spec) };
  };
  // "where does Flagg rank in steals": his number and his rank among everyone who qualifies, never "he leads" a list of one
  async function namedBar(man, spec, R, q) {
    var st = spec.stat, inf = R.inf, list = R.named.slice().sort(function (a, b) { return R.lower ? a.v[st] - b.v[st] : b.v[st] - a.v[st]; });
    if (!list.length && R.unratedNamed && R.unratedNamed.length)
      return { html: R.unratedNamed.map(function (r) { var cur = !spec.season || spec.season === man.season; return "<p><b>" + esc(r.player) + "</b> " + (cur ? "isn’t rated yet" : "wasn’t rated in " + esc(spec.season)) + ": " + esc(r.ourNeed.long) + ".</p>"; }).join("") };
    if (!list.length && inf.needs)
      return { html: (spec.players || []).map(function (p) { return "<p><b>" + esc(p) + "</b> isn’t ranked in " + esc(lc(inf.label)) + " yet: it takes " + esc(inf.needs) + ".</p>"; }).join("") };
    if (!list.length) return { html: '<p class="ask-none">' + esc((spec.players || []).join(", ")) + ": no " + esc(lc(inf.label)) + " to show for that.</p>" };
    var place = function (r) { return R.ranks[r.player] ? ordinal(R.ranks[r.player]) + " of " + R.pool.length : null; };
    if (list.length === 1) {
      var r = list[0], page = (await pages())[fold(r.player)], what = esc(lc(inf.label)), v = esc(fmt(r.v[st], inf));
      var cur = !spec.season || spec.season === man.season;
      var line = place(r) ? "<b>" + esc(r.player) + "</b> ranks " + place(r) + " in " + what + ", at " + v + "." : "<b>" + esc(r.player) + "</b>: " + v + " in " + what + ", but " + esc(whyNot(man, R.sm, r)) + ".";
      // "is Wembanyama a good scorer?": yes / somewhat / no before the number (Muse, Dec 24), and for scoring, how efficiently
      if (place(r) && (intentOf(spec, q) === "yes_no" || /^\s*(is|are|was|has|does|can)\b/i.test(q))) {
        var k0 = R.ranks[r.player], f0 = k0 / R.pool.length;
        line = (k0 <= 5 ? "Yes, one of the best in the league at it. " : k0 <= 15 ? "Yes, among the best. " : k0 <= 40 || f0 <= 0.15 ? "Yes, a good one. " : f0 <= 0.4 ? "Somewhat: above average, not a standout. " : f0 <= 0.6 ? "About average. " : "Not really, by this number. ") + line;
        if (st === "PTS" && /scor|bucket/i.test(q)) { try {
          var T = await ranking(man, { chart: "player_bar", stat: "TS_PCT", players: [r.player], teams: [], filters: [], positions: [], leave_out: [] }), tr = T.ranks && T.ranks[r.player];
          if (tr) line += " Efficiency: " + ordinal(tr) + " of " + T.pool.length + " in true shooting" + (tr <= 25 ? ", so the points come cheap." : tr / T.pool.length > 0.6 ? ", so he needs a lot of shots to get there." : ".");
        } catch (e) {} }
      }
      return { verdict: line,
        html: minNote(man, R.sm), source: page ? page + (inf.tab && cur && spec.season_type !== "Playoffs" ? "#all-stats" : "") : "players.html",
        follow: [F("Who leads the league?", Object.assign({}, spec, { players: [], explanation: "", title: "" })), F(last(r.player) + "'s card", card(r.player))] };
    }
    var items = await Promise.all(list.map(async function (r) { return { name: r.player, team: r.team, v: r.v[st], n: R.ranks[r.player] || "–", link: await nameLink(r.player) }; }));
    var verdict = "<b>" + esc(list[0].player) + "</b> is ahead: " + esc(fmt(list[0].v[st], inf)) + " to " + esc(list[1].player) + "’s " + esc(fmt(list[1].v[st], inf)) + ".";
    return { verdict: verdict, html: await bars(items, inf, R.lower) + '<p class="ask-sub">The number beside each name is his league rank' + (list.some(function (r) { return !place(r); }) ? "; – means he isn’t ranked" : "") + ".</p>" + minNote(man, R.sm), source: "players.html" };
  }
  DRAW.player_scatter = async function (man, spec) {
    var season = spec.season || man.season, ix = info(man, spec.stat), iy = info(man, spec.stat_y), sm = siteMin(man, spec), sel = await selected(man, spec, [season], sm.cols);
    var list = onePer(sel.all.filter(function (r) { return r.season === season && sel.keep(r, true) && r.v[spec.stat] != null && r.v[spec.stat_y] != null && (sel.named || qualifies(r, sm, man)); }));
    // Muse Rockets #2/#4 (Dec 29): "best handler and best roll man" on one team: almost no one does both, so the scatter
    // said "No one matches that" (or showed 2 dots). With fewer than 5 who have both, each stat gets its own ranked list.
    if (list.length < 5 && spec.stat_y && spec.stat_y !== spec.stat && DRAW.player_bar) {
      var one = function (st) { return DRAW.player_bar(man, Object.assign({}, spec, { chart: "player_bar", stat: st, stat_y: null, top_n: spec.top_n || 8 })); };
      var A = await one(spec.stat), Bq = await one(spec.stat_y);
      var head = function (inf) { return '<p class="ask-sub" style="margin-top:12px"><b>' + esc(inf.label) + "</b></p>"; };
      return { html: '<p class="ask-sub">Few players have numbers for both, so here is each on its own.</p>' + head(ix) + A.html + head(iy) + Bq.html,
               verdict: [A.verdict, Bq.verdict].filter(Boolean).join(" "), source: A.source || "players.html" };
    }
    if (!list.length) return { html: '<p class="ask-none">No one matches that.</p>' };
    var score = function (r, c, i) { return i.lower_better ? -r.v[c] : r.v[c]; };
    var ranked = list.slice().sort(function (a, b) { return (score(b, spec.stat, ix) + 0) - (score(a, spec.stat, ix) + 0); });
    var top = {}; ranked.slice(0, 3).forEach(function (r) { top[r.player] = 1; });
    list.slice().sort(function (a, b) { return score(b, spec.stat_y, iy) - score(a, spec.stat_y, iy); }).slice(0, 3).forEach(function (r) { top[r.player] = 1; });
    var named = sel.named || {};
    var pts = list.map(function (r) { return { name: r.player, x: r.v[spec.stat], y: r.v[spec.stat_y], hl: !!(named[r.player] || top[r.player]) }; });
    // the best at both: highest combined percentile rank
    var rk = function (c, i) { var o = list.slice().sort(function (a, b) { return score(a, c, i) - score(b, c, i); }), m = {}; o.forEach(function (r, k) { m[r.player] = k / Math.max(1, o.length - 1); }); return m; };
    var rx = rk(spec.stat, ix), ry = rk(spec.stat_y, iy), both = list.slice().sort(function (a, b) { return (rx[b.player] + ry[b.player]) - (rx[a.player] + ry[a.player]); })[0];
    var verdict = '<b>' + esc(both.player) + "</b> is the best at both: " + esc(fmt(both.v[spec.stat], ix)) + " " + esc(ix.label) + ", " + esc(fmt(both.v[spec.stat_y], iy)) + " " + esc(iy.label) + ".";
    // 8. the labeled players as a table too, readable on a phone
    var hl = pts.filter(function (p) { return p.hl; }).sort(function (a, b) { return (rx[b.name] + ry[b.name]) - (rx[a.name] + ry[a.name]); }).slice(0, 6), body = [];
    for (var i = 0; i < hl.length; i++) body.push([await nameLink(hl[i].name), esc(fmt(hl[i].x, ix)), esc(fmt(hl[i].y, iy))]);
    if (spec.substitute) verdict = "";        // "best at both" only means something for the exact question
    return { html: scatter(pts, ix, iy) + '<p class="ask-sub">' + list.length + " players. Hover or tap a dot for its numbers. The labeled ones:</p>" + table(["Player", ix.label, iy.label], body, true) + (sel.named ? "" : minNote(man, sm)), verdict: verdict, source: "players.html" };
  };
  DRAW.player_trend_seasons = async function (man, spec) {
    var inf = info(man, spec.stat), from = spec.season_from || man.seasons[0];
    var seasons = man.seasons.filter(function (s) { return s >= from && (!spec.season || s <= spec.season); });
    var sel = await selected(man, spec, seasons);
    var list = onePer(sel.all.filter(function (r) { return sel.keep(r, false) && r.v[spec.stat] != null; }));
    var names = Object.keys(sel.named || {}).slice(0, 4), used = {};
    var series = names.map(function (n) { var p = {}; list.forEach(function (r) { if (r.player === n) { p[r.season] = r.v[spec.stat]; used[r.season] = 1; } }); return { name: n, pts: p }; });
    var shown = seasons.filter(function (s) { return used[s]; });
    var link = names.length === 1 ? (await pages())[fold(names[0])] : null, verdict = "";
    var per = /^(PTS|REB|AST|STL|BLK|TOV|MIN|FGM|FGA|FG3M|FG3A|FTM|FTA|OREB|DREB)$/.test(spec.stat) ? " " + lc(inf.label) + " a game" : "";
    if (series.length === 1) {
      var ks = Object.keys(series[0].pts).sort(function (a, b) { return inf.lower_better ? series[0].pts[a] - series[0].pts[b] : series[0].pts[b] - series[0].pts[a]; });
      if (ks.length) verdict = "<b>" + esc(names[0]) + "</b>’s best season: " + esc(ks[0]) + ", " + esc(fmt(series[0].pts[ks[0]], inf)) + esc(per) + ".";
    } else if (series.length > 1) {
      var latest = shown[shown.length - 1], have = series.filter(function (x) { return x.pts[latest] != null; });
      have.sort(function (a, b) { return inf.lower_better ? a.pts[latest] - b.pts[latest] : b.pts[latest] - a.pts[latest]; });
      if (have.length > 1) verdict = "In " + esc(latest) + ", <b>" + esc(have[0].name) + "</b> is ahead: " + esc(fmt(have[0].pts[latest], inf)) + " to " + esc(have[1].name) + "’s " + esc(fmt(have[1].pts[latest], inf)) + ".";
    }
    return { verdict: verdict, html: (per ? '<p class="ask-sub">' + esc(inf.label) + " a game, by season.</p>" : "") + lines(series, shown, inf), source: link || "players.html", follow: names.length === 1 ? [F(last(names[0]) + "'s contract", { fact: "contracts", players: [names[0]] }), F(last(names[0]) + "'s card", card(names[0]))] : [] };
  };
  DRAW.player_season_change = async function (man, spec) {
    var to = spec.season || man.season, from = spec.season_from, inf = info(man, spec.stat), sm = siteMin(man, spec);
    var sel = await selected(man, spec, [from, to], sm.cols), ok = function (r) { return sel.named || qualifies(r, sm, man); };
    var a = {}, b = {};
    onePer(sel.all.filter(function (r) { return sel.keep(r, false) && r.v[spec.stat] != null; })).forEach(function (r) { (r.season === from ? a : b)[r.player] = r; });
    var items = [];
    for (var n in b) if (a[n] && ok(a[n]) && ok(b[n]) && (spec.filters || []).every(function (f) { return passes(b[n], f) && passes(a[n], f); })) items.push({ name: n, team: b[n].team, from: a[n].v[spec.stat], to: b[n].v[spec.stat] });
    var lower = !!inf.lower_better, worse = spec.direction === "bottom";
    items.forEach(function (x) { x.v = (x.to - x.from) * (lower ? -1 : 1); });
    items.sort(function (p, q) { return worse ? p.v - q.v : q.v - p.v; });
    items = items.slice(0, Math.min(spec.top_n || 15, 25));
    for (var i = 0; i < items.length; i++) {
      items[i].link = await nameLink(items[i].name);
      items[i].label = fmt(items[i].from, inf) + " → " + fmt(items[i].to, inf);
    }
    var verdict = items.length ? "Biggest " + (worse ? "drop" : "jump") + ": <b>" + esc(items[0].name) + "</b>, " + esc(items[0].label) + "." : "";
    return { verdict: verdict, html: '<p class="ask-sub">' + esc(inf.label) + ", " + esc(from) + " → " + esc(to) + "</p>" + (await bars(items.map(function (x) { return Object.assign({}, x, { v: Math.abs(x.v) }); }), inf, false)) + (sel.named ? "" : minNote(man, sm)), source: "players.html" };
  };
  async function teamRows(man, cols) {
    var got = await Promise.all([get("t/cur/_rows.json")].concat(cols.map(function (c) { return get("t/cur/" + c + ".json"); })));
    return got[0].map(function (t, i) { var v = {}; cols.forEach(function (c, k) { v[c] = got[k + 1][i]; }); return { team: t, v: v }; });
  }
  function teamOnly(man, spec) { return spec.season && spec.season !== man.season ? '<p class="ask-sub">Team stats here are this season only, so this is ' + esc(man.season) + ".</p>" : ""; }
  DRAW.team_bar = async function (man, spec, extra) {
    var me = (spec.teams || []).length === 1 ? spec.teams[0] : null;      // one team named: the whole league, that team marked
    var inf = tinfo(man, spec.stat), list = (await teamRows(man, [spec.stat])).filter(function (r) { return r.v[spec.stat] != null && !outSet(spec)[r.team] && (me || !(spec.teams || []).length || spec.teams.indexOf(r.team) >= 0); });
    var lower = !!inf.lower_better, asc = lower !== (spec.direction === "bottom");
    list.sort(function (a, b) { return asc ? a.v[spec.stat] - b.v[spec.stat] : b.v[spec.stat] - a.v[spec.stat]; });
    var tavg = list.length ? list.reduce(function (t, r) { return t + r.v[spec.stat]; }, 0) / list.length : null;
    var items = list.slice(0, Math.min(spec.top_n || 30, 30)).map(function (r) { return { name: TEAMS[r.team] || r.team, link: '<a href="/' + TEAM_FILE(r.team) + '">' + esc(TEAMS[r.team] || r.team) + "</a>", v: r.v[spec.stat] }; });
    if (me) {
      var at = list.findIndex(function (r) { return r.team === me; });
      if (at >= 0) {
        var all = list.map(function (r, i) { return { name: TEAMS[r.team] || r.team, link: '<a href="/' + TEAM_FILE(r.team) + '">' + esc(TEAMS[r.team] || r.team) + "</a>", v: r.v[spec.stat], hl: i === at }; });
        // what to look at next, by kind of need: free buttons, drawn here (Dec 21)
        var tn = TEAMS[me] || me, shoot = /^(FG3_PCT|FG3M|FG3A|EFG_PCT|TS_PCT|FG_PCT)$/.test(spec.stat), size = /^(REB_PCT|OREB_PCT|DREB_PCT|REB|OREB|DREB|OPP_PTS_PAINT|BLK|OPP_REB|OPP_OREB_PCT|PTS_PAINT)$/.test(spec.stat);
        var P = function (q, st) { return F(q, { chart: "player_bar", stat: st, teams: [me], top_n: 10 }); }, T = function (q, st) { return F(q, { chart: "team_bar", stat: st, teams: [me] }); };
        var next = shoot ? [P(tn + " players: catch-and-shoot 3P%", "CATCH_SHOOT_FG3_PCT"), P(tn + " players: shooting gravity", "SKILL_GRAVITY")]
          : size ? [P(tn + "' rim protectors", "SKILL_RIM_PROTECTION"), spec.stat === "OPP_PTS_PAINT" ? T(tn + ": rebound %", "REB_PCT") : T(tn + ": paint points allowed", "OPP_PTS_PAINT")]
          : [T(tn + ": three-point %", "FG3_PCT"), T(tn + ": rebound %", "REB_PCT"), T(tn + ": defense", "DEF_RATING")];
        return { html: teamOnly(man, spec) + (await bars(all, inf, lower)), source: TEAM_FILE(me), follow: next.filter(function (f) { return f.spec.stat !== spec.stat; }),
          verdict: "The <b>" + esc(TEAMS[me] || me) + "</b> rank " + ordinal(at + 1) + " of " + list.length + " in " + esc(lc(inf.label)) + ", at " + esc(fmt(list[at].v[spec.stat], inf)) + "." };
      }
    }
    if (items.length) items[0] = Object.assign({}, items[0], { name: "The " + items[0].name });     // "The Celtics lead"
    // "...and does it help them win?" (Muse #3): the stat against win % across the league, in plain words
    var helps = "", q3 = String((extra && extra.question) || "");
    if (list.length >= 20 && /\b(help|matter|win|winning|work|good thing|correlat|lead to)\b/i.test(q3) && /\b(does|do|is|are|did)\b/i.test(q3)) { try {
      var stn = await get("f/standings.json"), wp = {}; stn.forEach(function (x) { if (x.W + x.L) wp[x.TEAM] = x.W / (x.W + x.L); });
      var xy = list.filter(function (r) { return wp[r.team] != null; }).map(function (r) { return [(lower ? -1 : 1) * r.v[spec.stat], wp[r.team]]; });     // "better" first: a lower defensive rating is better
      if (xy.length >= 20) {
        var mx = xy.reduce(function (t, a) { return t + a[0]; }, 0) / xy.length, my = xy.reduce(function (t, a) { return t + a[1]; }, 0) / xy.length;
        var sxy = 0, sxx = 0, syy = 0; xy.forEach(function (a) { sxy += (a[0] - mx) * (a[1] - my); sxx += (a[0] - mx) * (a[0] - mx); syy += (a[1] - my) * (a[1] - my); });
        var rr = sxy / Math.sqrt(sxx * syy), hiTop = xy.slice().sort(function (a, b) { return b[0] - a[0]; }), k3 = Math.max(5, Math.round(xy.length / 3));
        var avgW = function (a) { return a.reduce(function (t, x) { return t + x[1]; }, 0) / a.length; }, top3 = avgW(hiTop.slice(0, k3)), bot3 = avgW(hiTop.slice(-k3));
        var pct = function (x) { return (x * 100).toFixed(0) + "%"; }, sl = lc(inf.label), hiw = lower ? "best in " : "highest in ", tb = lower ? ["best ", "worst "] : ["top ", "bottom "];
        var gap = top3 - bot3, flat = Math.abs(rr) < 0.2 && Math.abs(gap) < 0.06, mag = Math.abs(rr) < 0.3 ? "a loose link" : Math.abs(rr) < 0.5 ? "a moderate link" : "a strong link";
        var word = flat ? "Not by itself, this season: " + sl + " shows almost no link to winning"
          : rr > 0 ? (rr >= 0.45 ? "Yes: the teams " + hiw + sl + " win clearly more" : "Somewhat: the teams " + hiw + sl + " have won a bit more")
          : (rr <= -0.45 ? "No, the opposite: the teams " + hiw + sl + " win clearly less" : "Not so far: if anything, the teams " + hiw + sl + " have won less");
        helps = " " + word + ". The " + tb[0] + k3 + " average " + pct(top3) + " wins, the " + tb[1] + k3 + " " + pct(bot3) + (flat ? "" : "; " + mag) + " (correlation " + rr.toFixed(2) + ", across all 30 teams).";
      } } catch (e) {} }
    return { html: teamOnly(man, spec) + (await bars(items, inf, lower, { dots: true, avg: tavg })), verdict: (items.length ? lead(items, inf, spec.direction === "bottom" ? (lower ? "have the highest" : "have the lowest") : "lead") : "") + helps, source: inf.page || "teams.html" };
  };
  DRAW.team_scatter = async function (man, spec) {
    var ix = tinfo(man, spec.stat), iy = tinfo(man, spec.stat_y), list = await teamRows(man, [spec.stat, spec.stat_y]);
    list = list.filter(function (r) { return r.v[spec.stat] != null && r.v[spec.stat_y] != null; });
    var named = (spec.teams || []).filter(function (t) { return list.some(function (r) { return r.team === t; }); });
    // Muse Rockets #1/#13 (Dec 29): every dot was "highlighted", so the named team's dot often went unlabeled, and there
    // was no answer in words. Now: the named teams are the labeled dots (else the top few on each axis), and a verdict
    // gives each named team's rank on both stats.
    var rank = function (c, inf, t) {
      var lower = !!inf.lower_better, vs = list.map(function (r) { return r.v[c]; }).sort(function (a, b) { return lower ? a - b : b - a; });
      var v = list.find(function (r) { return r.team === t; }).v[c]; return { n: vs.indexOf(v) + 1, v: v };
    };
    var top = {};
    if (!named.length) [[spec.stat, ix], [spec.stat_y, iy]].forEach(function (a) {
      list.slice().sort(function (p, q) { return a[1].lower_better ? p.v[a[0]] - q.v[a[0]] : q.v[a[0]] - p.v[a[0]]; }).slice(0, 3).forEach(function (r) { top[r.team] = 1; }); });
    var pts = list.map(function (r) {
      return { name: TEAMS[r.team] || r.team, x: r.v[spec.stat], y: r.v[spec.stat_y], hl: named.length ? named.indexOf(r.team) >= 0 : !!top[r.team] }; });
    pts.sort(function (a, b) { return a.hl - b.hl; });          // the marked dots drawn last, on top
    var tier = function (n) { return n <= 5 ? "near the top" : n <= 12 ? "above the middle" : n <= 18 ? "in the middle" : n <= 25 ? "below the middle" : "near the bottom"; };
    var verdict = named.slice(0, 3).map(function (t) {
      var a = rank(spec.stat, ix, t), b = rank(spec.stat_y, iy, t), tn = TEAMS[t] || t;
      var lower = function (inf) { return inf.lower_better ? ", lower is better" : ""; };
      var vol = (ix.fmt === "pct" || ix.fmt === "pct100") && /share|frequency/i.test(ix.label) && !/share|frequency/i.test(iy.label);
      var how = !vol ? "" : b.n <= 10 ? (a.n <= 10 ? " So it's not just volume: they run it a lot and it works." : a.n >= 21 ? " They don't run it much, but it works when they do."
                                                    : " It works: they're " + tier(b.n) + " in how well it goes.")
        : b.n >= 21 ? (a.n <= 10 ? " More volume than results: they run it a lot, but it doesn't work well." : " It hasn't worked well: they're " + tier(b.n) + " in how well it goes.") : "";
      return "The <b>" + esc(tn) + "</b> are " + ordinal(a.n) + " of " + list.length + " in " + esc(lc(ix.label)) + " (" + esc(fmt(a.v, ix)) + lower(ix) + ")"
        + " and " + ordinal(b.n) + " in " + esc(lc(iy.label)) + " (" + esc(fmt(b.v, iy)) + lower(iy) + ")." + how;
    }).join(" ");
    if (named.length === 1 && (spec.stat === "OPP_FG3_PCT" || spec.stat_y === "OPP_FG3_PCT") && man.team_columns.OPP_SHOT_WIDE_OPEN_SHARE) { try {
      var w = await teamRows(man, ["OPP_FG3_PCT", "OPP_SHOT_WIDE_OPEN_SHARE"]), ord = function (k) { return w.filter(function (r) { return r.v[k] != null; }).sort(function (a, b) { return a.v[k] - b.v[k]; }).map(function (r) { return r.team; }); };
      var o3 = ord("OPP_FG3_PCT"), ow = ord("OPP_SHOT_WIDE_OPEN_SHARE");
      verdict += threeLuck(o3.indexOf(named[0]) + 1, ow.indexOf(named[0]) + 1, ow.length); } catch (e) {} }
    var src = ix.page || iy.page || "teams.html";
    return { html: teamOnly(man, spec) + scatter(pts, ix, iy, { short: true }), verdict: verdict, source: src };
  };

  // ---------- facts ----------
  var FACT = {};
  function pick(list, key, spec) {       // the named players' rows, else everything
    var gone = outSet(spec); list = list.filter(function (r) { return !leftOut(gone, r.team || r.TEAM, r[key]); });
    if (!(spec.players || []).length) return list;
    var res = resolver(list.map(function (r) { return r[key]; })), want = {};
    spec.players.forEach(function (p) { var n = res(p); if (n) want[n] = 1; });
    return list.filter(function (r) { return want[r[key]]; });
  }
  function missing(spec, found, key, why) {
    var have = found.map(function (r) { return fold(r[key]); });
    var gone = (spec.players || []).filter(function (p) { var f = fold(p); return !have.some(function (h) { return h === f || (" " + h + " ").indexOf(" " + f + " ") >= 0; }); });
    return gone.length ? '<p class="ask-sub">' + (why ? esc(why) + ": " : "Not in this data: ") + esc(gone.join(", ")) + ".</p>" : "";
  }
  function byTeam(list, spec, key) { var t = spec.teams || [], gone = outSet(spec); list = list.filter(function (r) { return !gone[r[key || "team"]]; }); return t.length ? list.filter(function (r) { return t.indexOf(r[key || "team"]) >= 0; }) : list; }
  function stint(hist) {        // [["2020-21","MIA"],["2021-22","TOR"],...] -> "Heat 2020-21, Raptors 2021-23, ..."
    var out = [];
    (hist || []).forEach(function (h) { var o = out[out.length - 1]; if (o && o.t === h[1]) o.b = h[0]; else out.push({ t: h[1], a: h[0], b: h[0] }); });
    return out.map(function (o) { return (TEAMS[o.t] || o.t) + " " + (o.a === o.b ? o.a : o.a + " to " + o.b); }).join(", ");
  }
  var ASKED = [["Height", /\b(tall|height|weigh|weight|size|big is|lbs|pounds)\b/i], ["Age today", /\b(old|age|born|birthday)\b/i],
    ["Draft", /\b(draft|drafted|pick)\b/i], ["Before the NBA", /\b(college|school|university|before the nba|played before)\b/i], ["From", /\b(country|where .* from|from where|nationality)\b/i],
    ["Teams since 2015-16", /\b(teams?|played for|still on)\b/i], ["Position", /\b(position|play what)\b/i]];
  FACT.bio = async function (man, spec, extra) {
    var q = (extra && extra.question) || "", asked = (ASKED.filter(function (a) { return a[1].test(q); })[0] || [])[0];
    // a team's roster ("Wizards roster"): one line a player, best first by our ratings, with a way on. Dec 25: it was
    // four full bios (birthdays, colleges) for a question that wanted names
    var tms = spec.teams || [];
    if (tms.length === 1 && !(spec.players || []).length && !asked) {
      var T = tms[0], nick = TEAMS[T] || T, bios = (await get("f/bio.json")).filter(function (b) { return b.team === T; });
      if (bios.length) {
        var P = {}; (await get("f/players.json")).forEach(function (r) { if (r.TEAM === T) P[fold(r.Player)] = r; });
        var rows = bios.map(function (b) { return { b: b, p: P[fold(b.player)] || null }; });
        rows.sort(function (x, y) { var a = x.p && x.p.RANK, c = y.p && y.p.RANK; return a && c ? a - c : a ? -1 : c ? 1 : x.b.player.localeCompare(y.b.player); });
        var body = [];
        for (var k = 0; k < rows.length; k++) { var x = rows[k], pp = x.p;
          body.push([await nameLink(x.b.player), esc((x.b.position || "–").replace(/guard/g, "G").replace(/forward/g, "F").replace(/center/g, "C")), esc(x.b.age != null ? x.b.age : "–"),
            pp && pp.GP ? '<span class="num">' + (+pp.PTS).toFixed(1) + "</span>" : "–", pp && pp.RANK ? '<span class="num">' + ordinal(pp.RANK) + "</span>" : "–"]); }
        var top = rows.filter(function (x) { return x.p && x.p.RANK; });
        var vr = "The " + esc(nick) + " have " + rows.length + " players on the roster. " + (top.length ? "Their best by our numbers is <b>" + esc(top[0].b.player) + "</b> (" + ordinal(top[0].p.RANK) + " in the league)" + (top[1] ? ", then <b>" + esc(top[1].b.player) + "</b> (" + ordinal(top[1].p.RANK) + ")." : ".") : "");
        return { verdict: vr, html: '<p class="ask-sub">Best first by our player ratings this season. Points a game; rank among all players (– if he hasn\u2019t played enough to be ranked).</p>'
            + table(["Player", "Pos", "Age", "PTS", "Our rank"], body, true),
          source: TEAM_FILE(T), follow: [F("Will the " + nick + " make the playoffs?", { fact: "standings", teams: [T], intent: "chance" }),
            F("Best contracts on the " + nick, { fact: "contracts", teams: [T], top_n: 10, direction: "top" }),
            F("Where do the " + nick + " rank in contract value?", { fact: "contracts", teams: [T], top_n: 10, direction: "top" })] };
      }
    }
    var all = await get("f/bio.json"), list = pick(byTeam(all, spec), "player", spec).slice(0, 4);
    if (!list.length) return { html: missing(spec, [], "player") || '<p class="ask-none">No one matches that.</p>' };
    var html = "";
    for (var i = 0; i < list.length; i++) {
      var b = list[i], born = b.birthdate ? day(b.birthdate) + ", " + b.birthdate.slice(0, 4) : null;
      html += '<div class="acard"><b>' + (await nameLink(b.player)) + '</b> <span class="ab-tm">' + esc(TEAMS[b.team] || b.team) + "</span>" + kv(asked, [
        ["Age today", b.age != null ? esc(b.age) + (born ? ' <span class="ask-dim">(born ' + esc(born) + ")</span>" : "") : null],
        ["Height", b.height ? esc(b.height) + (b.weight ? ", " + esc(b.weight) + " lbs" : "") : null],
        ["Position", esc(b.position)], ["Draft", esc(b.draft)], ["Before the NBA", esc(b.college)], ["From", esc(b.country)],
        ["Teams since 2015-16", esc(stint(b.teams_since_2015_16))]]) + "</div>";
    }
    var p = list.length === 1 ? (await pages())[fold(list[0].player)] : null, verdict = "";
    if (asked && list.length === 1) {
      var o = list[0], val = { "Height": o.height ? o.height + (o.weight ? ", " + o.weight + " lbs" : "") : null, "Age today": o.age, "Draft": o.draft, "Before the NBA": o.college,
        "From": o.country, "Teams since 2015-16": TEAMS[o.team] ? "plays for the " + TEAMS[o.team] : null, "Position": o.position }[asked];
      if (val != null) verdict = "<b>" + esc(o.player) + "</b>" + (asked === "Height" ? " is " + esc(val) : asked === "Age today" ? " is " + esc(val) : asked === "Teams since 2015-16" ? " " + esc(val) : ": " + esc(val)) + ".";
      // eval M37/M36 (Dec 27): a birthday question gets the date; a teams question gets the teams, not just today's
      if (asked === "Age today" && o.birthdate && /birthday|born|birth ?date|date of birth/i.test(q)) verdict = "<b>" + esc(o.player) + "</b> was born " + esc(day(o.birthdate) + ", " + o.birthdate.slice(0, 4)) + (o.age != null ? " (he\u2019s " + esc(o.age) + ")" : "") + ".";
      if (asked === "Teams since 2015-16" && /\b(teams|played for|been on|career)\b/i.test(q) && o.teams_since_2015_16) verdict = "<b>" + esc(o.player) + "</b> has played for: " + esc(stint(o.teams_since_2015_16)) + " (our data starts in 2015-16).";
    }
    return { verdict: verdict, html: missing(spec, list, "player") + html, source: p || null, follow: list.length === 1 ? [F(last(list[0].player) + "'s contract", { fact: "contracts", players: [list[0].player] }), F(last(list[0].player) + " points by season", { chart: "player_trend_seasons", stat: "PTS", players: [list[0].player] })] : [] };
  };
  async function playerCard(man, r, total) {
    // the bare-name answer: rank, ratings, box line, strongest skills, injury status
    var html = '<div class="acard"><b>' + (await nameLink(r.Player)) + '</b> <span class="ab-tm">' + esc(TEAMS[r.TEAM] || r.TEAM) + "</span>";
    var skills = [];
    try {
      var sk = Object.keys(man.skill_columns || {}), got = await rows(man, [man.season], sk), me = got.filter(function (x) { return fold(x.player) === fold(r.Player); })[0];
      if (me) {     // skills are on different scales, so rank him in each among everyone graded, then keep his best three
        var cur = got.filter(function (x) { return x.season === man.season; });
        skills = sk.filter(function (c) { return me.v[c] != null; }).map(function (c) {
          var vals = cur.map(function (x) { return x.v[c]; }).filter(function (v) { return v != null; });
          return { c: c, rank: 1 + vals.filter(function (v) { return v > me.v[c]; }).length, n: vals.length };
        }).sort(function (a, b) { return a.rank / a.n - b.rank / b.n; }).slice(0, 3)
          .map(function (x) { return esc((man.skill_columns[x.c].label || x.c).replace(/ \(skill\)$/, "")) + ' <span class="ask-dim">' + ordinal(x.rank) + "</span>"; });
      }
    } catch (e) {}
    var inj = null;
    try { inj = ((await get("f/injuries.json")).out || []).filter(function (x) { return fold(x.player) === fold(r.Player); })[0]; } catch (e) {}
    html += kv([["Rank", esc(ordinal(+r.RANK)) + ' <span class="ask-dim">of ' + total + "</span>"],
      ["Rating", esc(r.RATING.toFixed(1)) + (r.O_RATING != null ? ' <span class="ask-dim">(offense ' + esc(r.O_RATING.toFixed(1)) + ", defense " + esc(r.D_RATING.toFixed(1)) + ")</span>" : "")],
      ["Wins added", esc(r.WINS.toFixed(1)) + (r.GP != null ? ' <span class="ask-dim">in ' + esc(r.GP) + " games</span>" : "")],
      ["Per game", r.PTS != null ? esc(r.PTS.toFixed(1)) + " pts, " + esc(r.REB.toFixed(1)) + " reb, " + esc(r.AST.toFixed(1)) + " ast" + (r.TS_PCT != null ? ", " + pct(r.TS_PCT) + " true shooting" : "") : null],
      ["Best skills", skills.length ? skills.join(" · ") : null],
      ["Injury", inj && inj.games_out ? (function (t) { return esc(t.charAt(0).toUpperCase() + t.slice(1)); })((inj.injury || "out").toLowerCase()) + ", expected to miss " + esc(inj.games_out) + " more game" + (+inj.games_out === 1 ? "" : "s") : null]]);
    return html + "</div>";
  }
  // a single player, said the way a fan would: a plain verdict first, then the numbers; a question about one side of
  // his game (defense, offense) is answered on that side (an Ask visitor, Dec 24: "Is Anthony Davis still a good defender"
  // got his overall rank and had to ask again)
  // the reasons behind a verdict: plain numbers with league ranks, so an answer doesn't ask you to take our rating
  // on trust (user, Dec 24: "the why is always just a player rating"). s: can be a strength; w: can be a weakness.
  var WHY_D = [
    { c: "SKILL_RIM_PROTECTION", say: "protecting the rim", s: 1 },
    { c: "BLK", say: "blocks", per: 1, s: 1 },
    { c: "STL", say: "steals", per: 1, s: 1 },
    { c: "DEFLECTIONS", say: "deflections", per: 1, s: 1 },
    { c: "SKILL_DEFENSIVE_PLAYMAKING", say: "forcing turnovers", s: 1, w: 1 },
    { c: "DREB_PCT", say: "defensive rebounding", val: 1, s: 1 },
    { c: "PCT_PLUSMINUS", say: "holding the players he guards below their usual shooting", pp: 1, s: 1, w: 1 },
    { c: "ONOFF_DEF_RATING", say: "team defense with him on the floor", onoff: "d", s: 1, w: 1 }];
  var WHY_O = [
    { c: "PTS", say: "scoring", per: 1, s: 1 },
    { c: "TS_PCT", say: "shooting efficiency", val: 1, s: 1, w: 1 },
    { c: "AST", say: "assists", per: 1, s: 1 },
    { c: "TOV", say: "turnovers", per: 1, w: 1 },
    { c: "ONOFF_OFF_RATING", say: "team offense with him on the floor", onoff: "o", s: 1, w: 1 }];
  async function evidence(man, name, list) {
    var out = [];
    for (var i = 0; i < list.length; i++) { try {
      var it = list[i], R = await ranking(man, { chart: "player_bar", stat: it.c, players: [name], teams: [], filters: [], positions: [], leave_out: [] });
      var r = R.ranks && R.ranks[name], me = (R.named || [])[0];
      if (r && me && me.v[it.c] != null) out.push({ it: it, r: r, n: R.pool.length, p: r / R.pool.length, v: me.v[it.c], inf: R.inf });
    } catch (e) {} }
    return out;
  }
  function whyBit(x, weak) {
    var it = x.it, v = x.v, tail = "";
    if (it.per) tail = " (" + fmt(v, x.inf) + " a game)";
    else if (it.val) tail = " (" + fmt(v, x.inf) + ")";
    else if (it.pp) tail = " (" + (v <= 0 ? Math.abs(v).toFixed(1) + " points of FG% below" : v.toFixed(1) + " points of FG% above") + " their usual)";
    else if (it.onoff === "d") tail = " (" + Math.abs(v).toFixed(1) + (v <= 0 ? " fewer" : " more") + " points allowed per 100 possessions with him on)";
    else if (it.onoff === "o") tail = " (" + (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(1) + " points per 100 possessions with him on)";
    if (it.c === "TOV" && weak) return "turnovers" + " (" + fmt(v, x.inf) + " a game, " + ordinal(x.n - x.r + 1) + " most of " + x.n + ")";
    return ordinal(x.r) + " of " + x.n + " in " + it.say + tail;
  }
  // tone: 0 good, 1 mixed, 2 bad. Good answers lead with what he does well, bad ones with what's missing.
  function whyLine(ev, tone) {
    var S = ev.filter(function (x) { return x.it.s && x.p <= 0.2; }).sort(function (a, b) { return a.p - b.p; });
    var W = ev.filter(function (x) { return x.it.w && x.p >= (x.it.c === "TOV" ? 0.9 : 0.7); }).sort(function (a, b) { return b.p - a.p; });
    var ns = tone === 0 ? 3 : tone === 1 ? 2 : 1, nw = tone === 2 ? 2 : 1;
    S = S.slice(0, ns).map(function (x) { return whyBit(x, false); }); W = W.slice(0, nw).map(function (x) { return whyBit(x, true); });
    var and = function (a) { return a.length < 2 ? a.join("") : a.slice(0, -1).join(", ") + " and " + a[a.length - 1]; };
    if (tone === 2 && !W.length) {      // the numbers you can see are kinder than the rating (Luka's defense): say so, don't paper over it
      var kind = ev.filter(function (x) { return x.p <= 0.35; }).sort(function (a, b) { return a.p - b.p; }).slice(0, 3).map(function (x) { return whyBit(x, false); });
      if (kind.length >= 2) return "It’s not a clear no, though: he’s " + and(kind) + ". Our rating is harsher on him than these numbers, so call this one close.";
    }
    if (tone === 2) return W.length ? "He’s " + and(W) + "." + (S.length ? " Where he does help: " + S[0] + "." : "") : (function () { var mid = ev.filter(function (x) { return x.it.w && x.it.c !== "TOV"; }).sort(function (a, b) { return b.p - a.p; }).slice(0, 2).map(function (x) { return whyBit(x, true); });
      return (S.length ? "He does help in one way: " + S[0] + ". " : "") + (mid.length ? (S.length ? "The rest is middling: " : "Nothing he does stands out: ") + and(mid) + "." : ""); })();
    if (!S.length) return W.length ? "No number here stands out as a strength, and he’s " + W[0] + "." : "No one number stands out, good or bad; he’s solid across the board.";
    return "He’s " + and(S) + "." + (W.length ? " Working against him: " + W[0] + "." : "");
  }
  var SKILL_SAY = { SKILL_FINISHING: "finishing at the rim", SKILL_TRANSITION: "scoring in transition", SKILL_GRAVITY: "gravity (pulling defenders toward him)",
    SKILL_DRIVES: "scoring on drives", SKILL_ISOLATION: "isolation scoring", SKILL_PICK_AND_ROLL: "scoring as the pick-and-roll ball handler",
    SKILL_ROLL_MAN: "scoring as the roll man in pick-and-roll", SKILL_POST_UPS: "post scoring", SKILL_CUTTING: "scoring on cuts" };
  async function bestOffSkill(man, name) {
    var sk = Object.keys(man.skill_columns || {}).filter(function (c) { return c !== "SKILL_RIM_PROTECTION" && c !== "SKILL_DEFENSIVE_PLAYMAKING"; });
    var ev = await evidence(man, name, sk.map(function (c) { return { c: c, say: SKILL_SAY[c] || lc(((man.skill_columns[c] || {}).label || c).replace(/ \(.*\)$/, "")), s: 1 }; }));
    return ev.sort(function (a, b) { return a.p - b.p; }).slice(0, 1);
  }

  // what kind of answer the question wants. The model labels it (spec.intent, Dec 24); same-day cached specs from
  // before that have none, so the wording is the fallback.
  var INTENTS = { why: 1, chance: 1, what_it_takes: 1, yes_no: 1, compare: 1, rank: 1, lookup: 1 };
  function intentOf(spec, q) {
    if (spec && INTENTS[spec.intent]) return spec.intent;
    q = q || "";
    if (/^\s*why\b|how come|what.s wrong|reason/i.test(q)) return "why";
    if (/what (would|will|does) it take|need(s)? to (happen|do)|how (can|could|do(es)?) .* (win|make|get)/i.test(q)) return "what_it_takes";
    if (/chance|odds|probab|likely|will .* win/i.test(q)) return "chance";
    if (/^\s*(is|are|was|has|does|do|can)\b/i.test(q)) return "yes_no";
    return "lookup";
  }
  async function talk(man, one, all, q) {
    var n = poolN(all), nm = "<b>" + esc(one.Shown || one.Player) + "</b>", rk = function (k) { return all.filter(function (r) { return r[k] > one[k]; }).length + 1; };
    var band = function (r) { return r <= 10 ? 0 : r <= 30 ? 1 : r <= 75 ? 2 : r <= 150 ? 3 : 4; };
    var d = /defen[cs]|defender|\bd\b|rim protect|block|stopper|lockdown/i.test(q), o = !d && /offen[cs]|scor|shoot|bucket|playmak|passer|creator/i.test(q);
    if (d || o) {
      var k = d ? "D_RATING" : "O_RATING", r = rk(k), side = d ? "defense" : "offense", b = r <= 10 ? 0 : r <= 30 ? 1 : r <= 75 ? 2 : r <= 125 ? 3 : r <= 210 ? 4 : 5;
      var say = ["Yes, one of the best in the league on " + side, "Yes, a really good " + (d ? "defender" : "offensive player"), "Yes, a good one", "Somewhat. He’s above average on " + side + ", not a standout", "About average on " + side, "Not really, by our numbers"][b];
      var out = say + ". " + nm + " is " + ordinal(r) + " of " + n + " on " + side + " (" + (one[k] >= 0 ? "+" : "") + one[k].toFixed(1) + " points per 100 possessions).";
      if (d) { try {
        var R = await ranking(man, { chart: "player_bar", stat: "DEF_RIM_FG_PCT", players: [one.Player], teams: [], filters: [], positions: [], leave_out: [] }), rr = R.ranks && R.ranks[one.Player];
        if (rr && rr <= 10 && b >= 3) out = "Somewhat. He’s one of the best rim protectors (" + ordinal(rr) + " of " + R.pool.length + "), but only " + (b === 3 ? "above average" : b === 4 ? "about average" : "below average") + " on defense overall. " + nm + " is " + ordinal(r) + " of " + n + " on defense (" + (one[k] >= 0 ? "+" : "") + one[k].toFixed(1) + " points per 100 possessions).";
        else if (rr) out += rr <= 20 && b >= 2 ? " Where he still helps: protecting the rim, " + ordinal(rr) + " of " + R.pool.length + "." : "";     // a top defender: the skill line below gives his rim protection (points saved, eval M04), not this opponent-FG% rank
      } catch (e) {} }
      var other = d ? rk("O_RATING") : rk("D_RATING");
      if (band(other) < Math.min(b, 4)) out += " His " + (d ? "offense" : "defense") + " carries more of his value (" + ordinal(other) + ").";
      var ev = await evidence(man, one.Player, d ? WHY_D : WHY_O);
      if (/rim protect/.test(out)) ev = ev.filter(function (x) { return x.it.c !== "SKILL_RIM_PROTECTION"; });     // one rim number per answer, not two that disagree
      if (o) ev = ev.concat(await bestOffSkill(man, one.Player));
      return { verdict: out, why: whyLine(ev, b <= 2 ? 0 : b <= 3 ? 1 : 2) };
    }
    var R0 = +one.RANK, tone = ["is one of the best players in the league this season", "is having an All-Star-level season", "is having a strong season", "is a solid rotation player this season", "is below average so far this season"][band(R0)];
    var ev = (await evidence(man, one.Player, WHY_O.concat(WHY_D))).concat(await bestOffSkill(man, one.Player));
    return { verdict: nm + " " + tone + ": " + ordinal(R0) + " of " + n + " on our player ratings, " + (+one.WINS).toFixed(1) + " wins added in " + one.GP + " games.",
      why: whyLine(ev, band(R0) <= 2 ? 0 : band(R0) === 3 ? 1 : 2) };
  }

  FACT.players = async function (man, spec, extra) {
    var all = await get("f/players.json"), list = pick(byTeam(all, spec, "TEAM"), "Player", spec);
    if ((spec.players || []).length === 1 && !list.length) {      // on a roster but not in the rankings: say so, and show what we have
      var bio = await get("f/bio.json"), want = fold(spec.players[0]), b = bio.filter(function (x) { return fold(x.player) === want || fold(last(x.player)) === want; })[0];
      if (b) {
        var inj = null;
        try { inj = ((await get("f/injuries.json")).out || []).filter(function (x) { return fold(x.player) === fold(b.player); })[0]; } catch (e) {}
        var nm2 = last(b.player), pg = (await pages())[fold(b.player)];
        // say why (Dec 27, Muse: "why aint he ranked, is he hurt"): the rankings need half his team's games, 10+ minutes
        var why0 = "";
        try {
          var R0 = await get("p/cur/_rows.json"), G0 = await get("p/cur/GP.json"), ST0 = await get("f/standings.json"), gp0 = null;
          R0.forEach(function (r, i) { if (r[1] === 0 && fold(r[2]) === fold(b.player)) gp0 = G0[i]; });
          var tr0 = ST0.filter(function (x) { return x.TEAM === b.team; })[0], tg0 = tr0 ? tr0.W + tr0.L : null;
          if (gp0 != null && tg0) why0 = gp0 * 2 < tg0 ? " He\u2019s played " + gp0 + " of the " + esc(TEAMS[b.team] || b.team) + "\u2019 " + tg0 + " games, and the rankings need half of his team\u2019s games." + (inj ? "" : " He isn\u2019t on the injury report now, so he should qualify once he\u2019s played enough.")
            : " He\u2019s played " + gp0 + " of " + tg0 + " games, but not enough minutes a game to rate.";
          else if (gp0 == null) why0 = " He hasn\u2019t played this season.";
        } catch (e) {}
        return { verdict: "<b>" + esc(b.player) + "</b> isn’t in our rankings this season." + why0,
          html: '<p class="ask-sub">The rankings cover rotation players once they have enough minutes to rate.' + (inj ? " He’s out: " + esc(String(inj.injury || "injured").toLowerCase()) + (inj.games_out ? ", expected to miss " + esc(inj.games_out) + " more games." : ".") : "") + "</p>"
            + '<div class="acard"><b>' + (await nameLink(b.player)) + '</b> <span class="ab-tm">' + esc(TEAMS[b.team] || b.team) + "</span>"
            + kv([["Age", esc(b.age)], ["Height", esc(b.height) + (b.weight ? ", " + esc(b.weight) + " lbs" : "")], ["Position", esc(b.position || "")]]) + "</div>",
          source: pg || "players.html", follow: [F(nm2 + "'s contract", { fact: "contracts", players: [b.player] }), F(nm2 + " points by season", { chart: "player_trend_seasons", stat: "PTS", players: [b.player] })] };
      }
    }
    if ((spec.players || []).length > 1) {      // a comparison with someone too few minutes to rank: this season's averages for everyone
      var RR = await get("f/recent.json"), rs = resolver(Object.keys(RR.players)), who = [], un = [];
      spec.players.forEach(function (p) { var n = rs(p); if (n && who.indexOf(n) < 0) { who.push(n); if (!all.some(function (r) { return fold(r.Player) === fold(n); })) un.push(n); } });
      if (un.length && who.length > 1) {
        var hurt = []; try { hurt = (await get("f/injuries.json")).out || []; } catch (e) {}
        var rowsC = [], lines = [], ranked = list.slice().sort(function (a, b) { return a.RANK - b.RANK; });
        for (var c = 0; c < who.length; c++) { var s0 = rsum(RR.box, RR.players[who[c]].g); rowsC.push([await nameLink(who[c]), esc(s0.G)].concat(["PTS", "REB", "AST", "TS_PCT"].map(function (k) { return rfmt(rval(s0, k), k); }))); }
        un.forEach(function (n) { var g0 = RR.players[n].g.length, h = hurt.filter(function (x) { return fold(x.player) === fold(n); })[0];
          lines.push(esc(n) + " has played " + g0 + " game" + (g0 === 1 ? "" : "s") + ", not enough to rank" + (h && h.games_out ? ", and is expected to miss " + esc(h.games_out) + " more" : "") + "."); });
        return { own: true, verdict: (ranked.length ? "<b>" + esc(ranked[0].Player) + "</b> ranks " + ordinal(+ranked[0].RANK) + " of " + poolN(all) + " on our player ratings. " : "") + lines.join(" "),
          html: '<p class="ask-sub">This season, per game:</p>' + table(["Player", "Games", "Pts", "Reb", "Ast", "True shooting"], rowsC), source: "players.html" };
      }
    }
    if ((spec.players || []).length && list.length === 1) {
      var one = list[0], nm = last(one.Player), page = (await pages())[fold(one.Player)];
      var typed = spec.players[0]; one = Object.assign({}, one, { Shown: fold(typed) === fold(one.Player) && typed !== one.Player ? typed : one.Player });
      var said = await talk(man, one, all, (extra || {}).question || "");
      // "where does he rank on the Nuggets" (Dec 26): his place on his own team, not only the league
      if ((spec.teams || []).length === 1 && spec.teams[0] === one.TEAM) {
        var mates = all.filter(function (r) { return r.TEAM === one.TEAM; }).sort(function (a, b) { return a.RANK - b.RANK; }), tr = mates.indexOf(list[0]) + 1;
        if (tr > 0) said.verdict = "On the " + esc(TEAMS[one.TEAM] || one.TEAM) + ", <b>" + esc(one.Player) + "</b> ranks " + ordinal(tr) + " of " + mates.length + " on our player ratings. " + said.verdict;
      }
      return { verdict: said.verdict, why: said.why,
        html: missing(spec, list, "Player", "Not in our rankings this season (they cover rotation players with enough minutes)") + (await playerCard(man, one, poolN(all))) + '<p class="ask-sub">Rating: points per 100 possessions he adds over an average player, from our model.</p>',
        source: page || "players.html", follow: [F(nm + "'s contract", { fact: "contracts", players: [one.Player] }), F(nm + " points by season", { chart: "player_trend_seasons", stat: "PTS", players: [one.Player] }),
          F(nm + "'s height and age", { fact: "bio", players: [one.Player] })] };
    }
    if (spec.direction === "bottom") list = list.slice().reverse();
    list = list.slice(0, (spec.players || []).length ? 4 : Math.min(spec.top_n || 15, 25));
    var body = [];
    for (var i = 0; i < list.length; i++) { var r = list[i]; body.push([esc(r.RANK), await nameLink(r.Player), esc(r.TEAM), esc(r.RATING.toFixed(1)), esc(r.WINS.toFixed(1)), esc(r.GP != null ? r.GP : "—")]); }
    var named = (spec.players || []).length, verdict = "";
    if (named && list.length >= 2) {      // a comparison: who's ahead, and games played (wins added depends on them)
      var s2 = list.slice().sort(function (a, b) { return a.RANK - b.RANK; });
      verdict = "<b>" + esc(s2[0].Player) + "</b> ranks " + ordinal(+s2[0].RANK) + ", " + s2.slice(1).map(function (x) { return esc(x.Player) + " " + ordinal(+x.RANK); }).join(", ") + ".";
      var hi = s2.slice().sort(function (a, b) { return b.RATING - a.RATING; })[0];
      if (hi !== s2[0]) verdict += " " + esc(hi.Player) + " rates higher per possession (" + hi.RATING.toFixed(1) + ") but has added fewer wins in " + esc(hi.GP) + " games.";
    } else if (list.length && !named && spec.direction !== "bottom") {
      // one team (Dec 27, Muse: "first on our player ratings" over a list ordered by wins added read as a rating order):
      // say the order is wins added, and name the next few
      verdict = (spec.teams || []).length === 1
        ? "Ranked by wins added, which counts minutes and games as well as how well he plays: <b>" + esc(list[0].Player) + "</b> " + ((spec.leave_out || []).length ? "leads the rest" : "leads") + " (" + esc(list[0].WINS.toFixed(1)) + ")"
          + (list.length > 1 ? ", then " + list.slice(1, 4).map(function (x) { return esc(x.Player) + " (" + x.WINS.toFixed(1) + ")"; }).join(", ") : "") + "."
        : "<b>" + esc(list[0].Player) + "</b> is " + ((spec.leave_out || []).length ? "the highest of the rest" : "first") + " on our player ratings.";
      // one team's list is ranked by wins added, which counts minutes: say so when a bench player rates higher per possession
      var top = list.slice(0, 8).slice().sort(function (a, b) { return b.RATING - a.RATING; })[0];
      if ((spec.teams || []).length === 1 && top && top !== list[0] && top.RATING - list[0].RATING >= 0.3)
        verdict += " " + esc(top.Player) + " rates higher per possession (" + esc(top.RATING.toFixed(1)) + " to " + esc(list[0].RATING.toFixed(1)) + ")" +
          (top.MIN != null ? " in " + esc(Math.round(top.MIN)) + " minutes a game, so he has added fewer wins." : ", but has added fewer wins.");
    }
    // one team: its regulars who've played too few games to rank (Haliburton, hurt): say who, or the list reads as the whole story
    var unranked = "";
    if ((spec.teams || []).length === 1 && !named) {
      try {
        var RC = (await get("f/recent.json")).players || {}, IJ = (await get("f/injuries.json")).out || [], ranked = {}, extra = [];
        all.forEach(function (x) { ranked[fold(x.Player)] = 1; });
        Object.keys(RC).forEach(function (nm) {
          var g = RC[nm].g || [], lastT = g.length ? g[g.length - 1][1] : null;
          if (lastT !== spec.teams[0] || ranked[fold(nm)] || g.length < 3) return;
          var mpg = g.reduce(function (a, r) { return a + (r[2] || 0); }, 0) / g.length;
          if (mpg < 24) return;
          var hurt = IJ.filter(function (q) { return fold(q.player) === fold(nm); })[0];
          extra.push(esc(nm) + " (" + g.length + " games, " + Math.round(mpg) + " minutes a game" + (hurt ? "; out" + (hurt.games_out ? ", about " + esc(hurt.games_out) + " more games" : "") : "") + ")");
        });
        if (extra.length) {
          unranked = '<p class="ask-sub"><b>Not ranked yet, too few games:</b> ' + extra.join(", ") + ". Our rankings need a share of the team\u2019s games, so a regular who\u2019s been hurt doesn\u2019t show above.</p>";
          verdict += " Not ranked yet: " + extra.map(function (x) { return x.replace(/ \(.*$/, ""); }).join(", ") + (extra.length === 1 ? ", who has played too few games." : ", who have played too few games.");
        }
      } catch (e) {}
    }
    return { verdict: verdict, html: missing(spec, list, "Player", "Not in our rankings this season (they cover rotation players with enough minutes)") + unranked + table([(spec.teams || []).length === 1 ? "League rank" : "Rank", "Player", "Team", "Rating", "Wins added", "Games"], body) + '<p class="ask-sub">Rating: points per 100 possessions he adds over an average player, from our model. Ranked by wins added, which counts games played. Of ' + all.length + " ranked.</p>", source: "players.html" };
  };
  FACT.contracts = async function (man, spec, extra) {
    // which way the question leans, so the yes/no opener fits it (Dec 25: "Is JJJ worth his contract?" got "Yes, the worst")
    var q0 = String((extra && extra.question) || ""), yn = /(^|[?.!]\s*)(is|are|was|does|do|has)\b/i.test(q0),
        askBad = yn && /\b(bad|worst|overpaid|terrible|awful|albatross|negative|over ?paid)\b/i.test(q0),
        askGood = yn && !askBad && /\b(worth|good|fair|fairly|great|best|underpaid|bargain|steal|value)\b/i.test(q0);
    var plain = function (s) { return s.replace(/^Yes, the worst/, "It’s the worst contract").replace(/^Yes, one of/, "It’s one of").replace(/^Yes, it’s/, "It’s"); };
    // "Is he THE best/worst?" is a narrower question than "good/bad": only first or last is a plain yes (Dec 25, LaMelo)
    var askBest = yn && /\bthe best\b|\bbest (contract|deal|value)\b/i.test(q0), askWorst = yn && /\bthe worst\b|\bworst (contract|deal)\b/i.test(q0);
    var neg = function (s, last) { if (askWorst) return last ? s : "Not the worst, but " + plain(s).replace(/^It’s /, "it’s "); if (askBad) return s; if (askGood || askBest) return /^Yes/.test(s) ? "No. " + plain(s) : s; return plain(s); };
    var pos = function (s, first) { if (askBest) return first ? "Yes. " + s : "No, not the best. " + s; return askBad || askWorst ? "No. " + s : askGood ? "Yes. " + s : s; };
    // teams' contracts added up ("Which team has the best contracts?", "Where do the Grizzlies rank?"), as the
    // Contracts page's team picker shows them (Dec 25: asked four times, Ask showed players instead)
    var tq = spec.teams || [], teamQ = !(spec.players || []).length && (tq.length !== 1
      ? /\b(teams?|franchises?|which team|what team)\b/i.test(q0) || (/\b(total|overall|combined|add up|altogether)\b/i.test(q0) && !tq.length)
      // "where do the grizzlies rank" is the team total; "rank the celtics contracts" is their list (Dec 25)
      : /\b(ranks|ranked|among|total|overall|combined|add up|compare)\b|\b(where|how)\b.*\brank\b|\brank\b.*\b(in|among|league|nba|teams?)\b/i.test(q0) && !/^\s*(rank|list|sort|order|show)\b/i.test(q0));
    if (teamQ) {
      spec.substitute = false; spec.explanation = "";   // the model may have flagged it as a stand-in (no team totals before Dec 25)
      // "without rookie deals" (Dec 26: asked twice overnight): add up the team totals again from contracts.json,
      // leaving out (or keeping only) the deals the Contracts page's "Hide rookie deals" box hides
      var rf = (spec.filters || []).filter(function (f) { return f.column === "ROOKIE"; }), base = await get("f/contract_teams.json");
      if (rf.length) {
        var agg = {};
        (await get("f/contracts.json")).forEach(function (r) {
          if (r.VALUE_M == null || !r.TEAM || !rf.every(function (f) { return passes({ v: r }, f); })) return;
          var a = agg[r.TEAM] = agg[r.TEAM] || { TEAM: r.TEAM, VALUE_M: 0, N: 0 }; a.VALUE_M += r.VALUE_M; a.N++;
        });
        base = Object.keys(agg).map(function (k) { agg[k].VALUE_M = Math.round(agg[k].VALUE_M); return agg[k]; }).sort(function (a, b) { return b.VALUE_M - a.VALUE_M; });
      }
      var noRook = rf.some(function (f) { return f.op === "==" && f.value === 0 || f.op === "<" && f.value === 1 || f.op === "!=" && f.value === 1; });
      var TT = base.slice(), worst = spec.direction === "bottom" || /\bworst\b/i.test(q0);
      if (worst) TT.reverse();
      var cap = function (x) { return x.charAt(0).toUpperCase() + x.slice(1); };
      var pos = {}; base.forEach(function (r, i) { pos[r.TEAM] = i + 1; });   // rank, best first
      var sg = function (v) { return (v >= 0 ? "+$" : "−$") + Math.abs(v).toLocaleString() + "M"; };
      var nm = function (code) { return "the " + (TEAMS[code] || code); };
      var shown = tq.length > 1 ? TT.filter(function (r) { return tq.indexOf(r.TEAM) >= 0; }) : TT.slice(0, tq.length === 1 ? 30 : Math.min(spec.top_n || 10, 30));
      var items2 = shown.map(function (r) { return { name: TEAMS[r.TEAM] || r.TEAM, team: "", sub: r.N + " contracts", link: "/" + TEAM_FILE(r.TEAM), v: r.VALUE_M, label: sg(r.VALUE_M) }; });
      var vt;
      if (tq.length === 1) { var me = TT.filter(function (r) { return r.TEAM === tq[0]; })[0];
        vt = me ? "<b>" + esc(TEAMS[me.TEAM] || me.TEAM) + "</b> contracts add up to " + sg(me.VALUE_M) + ", " + ordinal(pos[me.TEAM]) + " of 30. " + esc(cap(nm(TT[0].TEAM))) + (worst ? " are last" : " lead") + " at " + sg(TT[0].VALUE_M) + "." : "";
      } else vt = esc(cap(nm(TT[0].TEAM))) + (worst ? " have the least contract value at " : " have the most contract value at ") + sg(TT[0].VALUE_M) + ", then " + esc(nm(TT[1].TEAM)) + " at " + sg(TT[1].VALUE_M) + ".";
      return { verdict: vt, html: '<p class="ask-sub">Every contract on the team added up: what each player\u2019s play is worth over the rest of his deal minus what he\u2019s owed, as on the Contracts page. ' + (!rf.length ? "Rookie deals count, which is why young teams rank high." : noRook ? "Rookie deals left out, as with the Contracts page\u2019s \u201cHide rookie deals\u201d box." : "Rookie deals only.") + '</p>' + (await bars(items2, { fmt: "num" }, false)), source: "contracts.html" };
    }
    var all = await get("f/contracts.json"), list = pick(byTeam(all, spec, "TEAM"), "Player", spec);
    // "who should the Pacers build around": the next three seasons, aging included, pay aside (team/trade_value.py)
    if (spec.stat === "CORE_WINS_3" && !(spec.players || []).length) {
      var core = list.filter(function (r) { return r.CORE_WINS_3 != null; }).sort(function (a, b) { return b.CORE_WINS_3 - a.CORE_WINS_3; }).slice(0, 8);
      if (core.length) {
        var rowsK = [];
        for (var q = 0; q < core.length; q++) { var c = core[q]; rowsK.push([await nameLink(c.Player), esc(c.AGE != null ? Math.round(c.AGE) : "—"), esc(c.CORE_WINS_3.toFixed(1)), esc(c.RATING_IN_3 != null ? (c.RATING_IN_3 > 0 ? "+" : "") + c.RATING_IN_3.toFixed(1) : "—")]); }
        var who = (spec.teams || []).length === 1 ? "for the " + esc(TEAMS[spec.teams[0]] || spec.teams[0]) : "of any player";
        var k2 = core[1];
        return { verdict: "<b>" + esc(core[0].Player) + "</b> projects to add the most wins " + who + " over the next three seasons (" + esc(core[0].CORE_WINS_3.toFixed(1)) + ")" +
            (k2 ? ", then " + esc(k2.Player) + " (" + esc(k2.CORE_WINS_3.toFixed(1)) + ")" : "") + ".",
          html: table(["Player", "Age", "Wins, next 3 yrs", "Rating, 3 yrs on"], rowsK) +
            '<p class="ask-sub">Ask doesn\u2019t make roster calls. This is our contracts model\u2019s outlook: each player\u2019s level, how players his age tend to change, his likely minutes and how often he plays, over the next three seasons. Pay and contract length are left out; injured players count at their usual level. Rating, 3 yrs on: the points per 100 possessions he\u2019s projected to add over an average player three seasons from now (0 is average).</p>',
          source: "contracts.html", own: true };
      }
    }
    var cf = (spec.filters || []).filter(function (f) { return all.length && f.column in all[0]; });      // "past his rookie deal": SALARY_NOW_M >= 20
    if (cf.length) list = list.filter(function (r) { return cf.every(function (f) { return passes({ v: r }, f); }); });
    var named = (spec.players || []).length;
    if (!named && spec.season && /^\d{4}-\d\d$/.test(spec.season) && spec.season > man.season) {
      // "who's paid through 2028-29": every deal that runs at least that long, the ones ending that season first
      var thru = list.filter(function (r) { return r.THROUGH >= spec.season; });
      thru.sort(function (a, b) { return a.THROUGH < b.THROUGH ? -1 : a.THROUGH > b.THROUGH ? 1 : (b.VALUE_M || 0) - (a.VALUE_M || 0); });
      thru = thru.slice(0, 25);
      var ends = thru.filter(function (r) { return r.THROUGH === spec.season; }), who = (spec.teams || []).length === 1 ? (TEAMS[spec.teams[0]] || spec.teams[0]) + " players" : "players";
      var its = [];
      for (var j = 0; j < thru.length; j++) its.push({ name: thru[j].Player, team: thru[j].TEAM, sub: "Through " + thru[j].THROUGH, link: await nameLink(thru[j].Player),
        v: thru[j].SALARY_NOW_M || 0, label: money(thru[j].SALARY_NOW_M) + " now" });
      var vd = thru.length ? "<b>" + thru.length + "</b> " + esc(who) + " are under contract through " + esc(spec.season) + " or later"
        + (ends.length ? "; " + ends.length + " of those deals end that season (" + ends.slice(0, 5).map(function (r) { return esc(r.Player); }).join(", ") + (ends.length > 5 ? " and " + (ends.length - 5) + " more" : "") + ")." : ".") : "";
      return { html: '<p class="ask-sub">Each deal’s last season is under the name; the number is his salary this season. End years as on the Contracts page.</p>' + (await bars(its, { fmt: "num" }, false)),
        verdict: vd, source: "contracts.html" };
    }
    // "who's the most perfectly paid", "fairest contracts" (Dec 25): the deals closest to what the play is worth.
    // Big deals only (owed $50M+, $20M+ for one team), or minimum deals worth about their pay would fill the list
    if (!named && FAIR.test(q0)) {
      spec.substitute = false; spec.explanation = "";
      var floor = (spec.teams || []).length === 1 ? 20 : 50;
      var fair = list.filter(function (r) { return !r.NOT_VALUED && r.OWED_M >= floor; })
        .sort(function (a, b) { return Math.abs(a.VALUE_M) - Math.abs(b.VALUE_M); }).slice(0, Math.min(spec.top_n || 10, 15));
      if (fair.length) {
        var gap = function (v) { return Math.abs(v) < 0.5 ? "even" : (v > 0 ? "+$" : "−$") + Math.abs(Math.round(v)) + "M"; };
        var rowsF = [];
        for (var f = 0; f < fair.length; f++) rowsF.push([await nameLink(fair[f].Player), esc(fair[f].TEAM), esc("$" + Math.round(fair[f].OWED_M) + "M"), esc("$" + Math.round(fair[f].WORTH_M) + "M"), esc(gap(fair[f].VALUE_M))]);
        var f0 = fair[0], f1 = fair[1];
        return { verdict: "<b>" + esc(f0.Player) + "</b> is paid closest to what his play is worth: owed $" + Math.round(f0.OWED_M) + "M, worth about $" + Math.round(f0.WORTH_M) + "M" +
            (f1 ? ". Then " + esc(f1.Player) + " ($" + Math.round(f1.OWED_M) + "M owed, $" + Math.round(f1.WORTH_M) + "M worth)." : "."),
          html: table(["Player", "Team", "Owed", "Worth", "Gap"], rowsF) +
            '<p class="ask-sub">The fairest deals among contracts with $' + floor + 'M+ still owed: owed vs what our model expects his play to be worth over the rest of the deal, as on the Contracts page.</p>',
          source: "contracts.html", follow: [F("Best contracts in the NBA", { chart: "fact", fact: "contracts", direction: "top", top_n: 10 }), F("Worst contracts in the NBA", { chart: "fact", fact: "contracts", direction: "bottom", top_n: 10 })] };
      }
    }
    // one team's list also says where its contracts rank added up (Dec 25: "Lakers" asked right after the team-totals post)
    var teamTotal = async function () {
      if ((spec.teams || []).length !== 1) return "";
      var TT2 = await get("f/contract_teams.json"), at2 = -1;
      TT2.forEach(function (r, i) { if (r.TEAM === spec.teams[0]) at2 = i; });
      if (at2 < 0) return "";
      var v2 = TT2[at2].VALUE_M;
      return " Added up, " + esc(TEAMS[spec.teams[0]] || spec.teams[0]) + " contracts come to " + (v2 >= 0 ? "+$" : "−$") + Math.abs(v2).toLocaleString() + "M, " + ordinal(at2 + 1) + " of 30 in contract value.";
    };
    if (!named) {
      var valued = list.filter(function (r) { return !r.NOT_VALUED; });
      valued.sort(function (a, b) { return spec.direction === "bottom" ? a.VALUE_M - b.VALUE_M : b.VALUE_M - a.VALUE_M; });
      // "but all the other wizards are positive?" / "is anyone on the kings negative?": answer that first (Dec 27, a Wizards fan's run)
      var allQ = "";
      if ((spec.teams || []).length === 1 && /\b(positive|negative|plus|minus|in the (?:green|red)|under ?water|overpaid|underpaid)\b/i.test(q0) && /\b(all|every|everyone|everybody|any|anyone|anybody|rest|others?|whole)\b/i.test(q0)) {
        var negs = valued.filter(function (r) { return r.VALUE_M < 0; }).sort(function (a, b) { return a.VALUE_M - b.VALUE_M; }), tnm = esc(TEAMS[spec.teams[0]] || spec.teams[0]);
        var askNeg = /\b(negative|minus|in the red|under ?water|overpaid)\b/i.test(q0) && !/\b(positive|plus|green|underpaid)\b/i.test(q0);
        var nm = function (r) { return "<b>" + esc(r.Player) + "</b> (" + money(r.VALUE_M) + ")"; };
        allQ = !negs.length ? (askNeg ? "No. " : "Yes. ") + "Every valued " + tnm + " contract is positive by our numbers. "
          : (askNeg ? "Yes: " : "No: ") + negs.length + " of " + valued.length + " " + tnm + " contracts are negative by our numbers, "
            + (negs.length === 1 ? "" : "the biggest ") + nm(negs[0]) + (negs.length > 1 ? ", then " + negs.slice(1, 3).map(nm).join(" and ") : "") + ". ";
      }
      list = valued.slice(0, Math.min(spec.top_n || 10, 25));
      // both ends (Dec 27, Muse: "who we overpaying the most and who is the biggest steal" showed only the steals)
      var bothQ = spec.direction === "both" || /\b(overpa|worst|negative)/i.test(q0) && /\b(steal|best|bargain|underpa|value)/i.test(q0);
      var bothLead = "";
      if (bothQ && valued.length > 1) {
        var hi = valued.slice().sort(function (a, b) { return b.VALUE_M - a.VALUE_M; }), lo = hi.slice().reverse();
        var k2 = Math.min(5, Math.ceil(hi.length / 2));
        list = hi.slice(0, k2).concat(lo.slice(0, Math.min(3, hi.length - k2)).reverse());
        var neg2 = lo.filter(function (r) { return r.VALUE_M < 0; });
        bothLead = "Biggest steal: <b>" + esc(hi[0].Player) + "</b> (" + money(hi[0].VALUE_M).replace(/^\$/, "+$") + "). Most overpaid: <b>" + esc(lo[0].Player) + "</b> (" + money(lo[0].VALUE_M).replace(/^\$/, "+$") + ")"
          + (neg2.length ? (neg2.length === 1 ? ", the only negative contract on the team. " : ", one of " + neg2.length + " negative contracts. ") : ", and even he isn\u2019t negative. ");
      }
      // one team's worst (Dec 27, Muse: "who is overpaid" read "Jerami Grant at -$47M, then Isaiah Stewart at +$0.0M"):
      // name only the negative ones as overpaid, and say when the rest are worth their pay
      var lowLead = "";
      if (!bothLead && !allQ && spec.direction === "bottom" && (spec.teams || []).length === 1 && list.length > 1) {
        var negL = valued.filter(function (r) { return r.VALUE_M < 0; }).sort(function (a, b) { return a.VALUE_M - b.VALUE_M; }), tn2 = esc(TEAMS[spec.teams[0]] || spec.teams[0]);
        var nmL = function (r) { return "<b>" + esc(r.Player) + "</b> (" + money(r.VALUE_M) + ")"; };
        lowLead = !negL.length ? "None, by our numbers: every valued " + tn2 + " contract is worth at least what he’s paid. Closest to even: " + nmL(valued.slice().sort(function (a, b) { return a.VALUE_M - b.VALUE_M; })[0]) + ". "
          : negL.length === 1 ? "Only one " + tn2 + " contract is overpaid by our numbers: " + nmL(negL[0]) + ". Everyone else is worth at least what he’s paid. "
          : negL.length + " " + tn2 + " contracts are overpaid by our numbers: " + negL.slice(0, 3).map(nmL).join(", ") + (negL.length > 3 ? " and " + (negL.length - 3) + " more" : "") + ". ";
      }
      var items = [];
      for (var i = 0; i < list.length; i++) items.push({ name: list[i].Player, team: list[i].TEAM, sub: "Through " + list[i].THROUGH, link: await nameLink(list[i].Player), v: list[i].VALUE_M, label: money(list[i].VALUE_M).replace(/^\$/, "+$") });
      return { html: '<p class="ask-sub">Value: what his play is worth over the rest of the deal (our estimate) minus what he’s owed, as on the Contracts page.</p>' + (await bars(items, { fmt: "num" }, false)),
        verdict: allQ + (bothLead ? bothLead : lowLead ? lowLead : items.length ? lead(items, {}, spec.direction === "bottom" ? "is the worst value" : "is the best value") : "") + (await teamTotal()), source: "contracts.html" };
    }
    var html = "", ranked = all.filter(function (r) { return !r.NOT_VALUED; }).sort(function (a, b) { return b.VALUE_M - a.VALUE_M; });
    var rankOf = function (r) { return ranked.indexOf(r) + 1; }, verdict = "";
    if (list.length === 1) {
      var o = list[0];
      // the answer first, then the numbers (Muse, Dec 24: "Is Zion a bad contract?" opened with his salary)
      if (o.NOT_VALUED) verdict = "Too early to say. <b>" + esc(o.Player) + "</b> is paid " + money(o.SALARY_NOW_M) + " this season, through " + esc(o.THROUGH) + ", but hasn’t played enough minutes this season for us to value the deal.";
      else {
        var r1 = rankOf(o), n = ranked.length, low = n - r1 + 1, gap = money(Math.abs(o.VALUE_M));
        // owed, worth and the gap in one sentence (Dec 24: the answer said the same money twice)
        var core = "<b>" + esc(o.Player) + "</b> is owed " + money(o.OWED_M) + " over " + (o.YEARS === 1 ? "this season" : o.YEARS + " seasons, through " + esc(o.THROUGH)) + ", and we expect his play to be worth " + money(o.WORTH_M);
        // inside the model's typical yearly miss, the contract's fine either way (user, Dec 26: Jamal Murray's −$3M on $161M
        // read as "overpaid"). The miss: the backtest's median absolute error on one season's contract value, about $6M
        // (user, Dec 26: the $9M mean is pulled up by players who got hurt)
        // (team/backtest.py, 2,405 past contracts). It adds up over a deal ($15M over 2, $26M over 3: a player who beats his
        // projection tends to beat it every year), so the per-year value is held to it.
        // "The contract’s fine", not a bare "Fine", which reads as a reply to the person
        var whyNeg = /\b(negative|minus|in the red|under ?water)\b/i.test(q0) && /\b(why|how come|is|are)\b/i.test(q0);
        var negLead = !whyNeg ? "" : o.VALUE_M >= 0 ? "He isn\u2019t negative by our numbers now: he\u2019s " + money(o.VALUE_M).replace(/^\$/, "+$") + ". "
          : Math.abs(o.VALUE_M) / Math.max(o.YEARS, 1) < 6 ? "Only barely: he\u2019s " + gap + " short of what he\u2019s owed, basically even. " : "";
        if (Math.abs(o.VALUE_M) / Math.max(o.YEARS, 1) < 6) verdict = negLead + (askBest ? "No, not the best. " : askWorst ? "No, not the worst. " : "") + "The contract\u2019s fine. " + core
          + (Math.abs(o.VALUE_M) < 1 ? ", about even." : ": " + gap + (o.VALUE_M < 0 ? " less" : " more") + (o.YEARS > 1 ? " (" + money(Math.abs(o.VALUE_M) / o.YEARS) + " a year)" : "") + ", close to even."
          + (o.VALUE_M < 0 && whyNeg ? " That\u2019s why it shows a small negative." : ""));
        else if (o.VALUE_M < 0) verdict = neg(low === 1 ? "Yes, the worst in the league by our numbers. " : low <= 10 ? "Yes, one of the 10 worst. " : low <= 40 ? "Yes, it’s a bad one. " : (askGood || askBest ? "No. " : "") + "He’s overpaid, but it’s not one of the worst. ", low === 1)
          + core + ": " + gap + " less" + (low === 1 ? ", last of " + n : low <= 40 ? ", " + ordinal(low) + "-worst of " + n : ", worse value than " + Math.round(100 * (n - low) / n) + "% of the league’s contracts") + "." + (low > 1 && low <= 40 ? " (" + esc(ranked[n - 1].Player) + " is last.)" : "");
        else verdict = pos(r1 === 1 ? "It’s the best contract in the league by our numbers. " : r1 <= 10 ? "It’s one of the 10 best. " : r1 <= 40 ? "It’s a great deal. " : "It’s a good deal. ", r1 === 1)
          + core + ": " + gap + " more" + (r1 <= 40 ? ", " + ordinal(r1) + "-best of " + n : ", better value than " + Math.round(100 * (n - r1) / n) + "% of the league’s contracts") + ".";
        // a pick-one question ("undervalued, overvalued, or neutral?", Dec 27 visitor): open with one of their options, in their words
        var OPT = /\b(undervalued|overvalued|underpaid|overpaid|neutral|fair(?:ly paid)?|about right|bargain)\b/gi, said = (q0.match(OPT) || []).map(function (x) { return x.toLowerCase(); });
        if (/\bor\b/i.test(q0) && said.length >= 2) {
          var paid = said.some(function (x) { return /paid/.test(x); }) && !said.some(function (x) { return /valued/.test(x); });
          var up = paid ? "underpaid" : "undervalued", dn = paid ? "overpaid" : "overvalued", mid = said.filter(function (x) { return /neutral|fair|about right/.test(x); })[0] || "fair";
          var per = Math.abs(o.VALUE_M) / Math.max(o.YEARS, 1), cap1 = function (x) { return x.charAt(0).toUpperCase() + x.slice(1); };
          var chosen = per < 6 ? cap1(mid) + (Math.abs(o.VALUE_M) >= 5 ? ", leaning " + (o.VALUE_M > 0 ? up : dn) : "") : cap1(o.VALUE_M > 0 ? up : dn);
          var rest = verdict.replace(/^(Yes|No)[,.:]?\s*/, ""); verdict = chosen + ". " + rest.charAt(0).toUpperCase() + rest.slice(1);
        }
      }
    }
    var why = "";
    if (list.length === 1 && !list[0].NOT_VALUED) { try {
      var o2 = list[0], P = (await get("f/players.json")).filter(function (x) { return fold(x.Player) === fold(o2.Player); })[0];
      var st = (await get("f/standings.json")).filter(function (x) { return x.TEAM === o2.TEAM; })[0], tg = st ? st.W + st.L : null;
      why = "";
      var AP = await get("f/players.json"), ork = function (k) { return 1 + AP.filter(function (x) { return x[k] > P[k]; }).length; };
      if (!P) why += "He hasn’t played enough this season to be in our player ratings, so the projection leans on past seasons.";
      if (P) {
        why += "This season he’s " + ordinal(+P.RANK) + " of " + poolN(AP) + " on our player ratings (" + ordinal(ork("O_RATING")) + " on offense, " + ordinal(ork("D_RATING")) + " on defense)";
        why += tg && P.GP < 0.75 * tg ? ", and he’s played only " + P.GP + " of the " + esc(TEAMS[o2.TEAM] || o2.TEAM) + "’ " + tg + " games." : ".";
        var dr = o2.RATING_IN_3 - P.RATING;
        if (o2.YEARS >= 2 && dr <= -0.7) why += o2.AGE < 28 ? " We expect him to come back a little from this season\u2019s level over the deal, as most players do after their best year."   // not "decline" at 23 (Dec 26)
          : " At " + Math.floor(o2.AGE) + ", we expect him to decline over the deal.";
        else if (o2.YEARS >= 2 && dr >= 0.7) why += " At " + Math.floor(o2.AGE) + ", we expect him to keep improving, which adds to his worth.";
      }
      if (o2.AVAILABILITY != null && o2.AVAILABILITY <= 0.8) why += " We expect him to play about " + Math.round(o2.AVAILABILITY * 100) + "% of games, from how much he’s played recently.";
      if (o2.AVAILABILITY != null && o2.AVAILABILITY <= HEALTHY - 0.15 && (o2.MPG || 0) >= 20) {
        // what if he stays healthy (Dec 26, a visitor asked why Edwards is so negative): worth grows with games played,
        // so at a healthy starter's 90% it's roughly worth x 0.9 / availability (rough: the title share isn't exactly linear)
        var hw = o2.WORTH_M * HEALTHY / o2.AVAILABILITY, hv = hw - o2.OWED_M;
        why += " If he stayed healthy (" + Math.round(HEALTHY * 100) + "% of games), he\u2019d be worth about " + money(Math.round(hw)) + ", "
          + (Math.abs(hv) < 5 ? "about what he\u2019s owed." : money(Math.round(Math.abs(hv))) + (hv > 0 ? " more" : " less") + " than he\u2019s owed.");
      }
      if (o2.ROOKIE) why += " He\u2019s on a rookie deal, which the Contracts page\u2019s \u201cHide rookie deals\u201d box leaves out.";
      // against his position (Dec 26: "Christian Braun vs other players at his position, factor in the contract")
      if ((spec.positions || []).length || /\b(position|postion|positon|guards?|wings?|forwards?|centers?|bigs?)\b/i.test(String((extra && extra.question) || ""))) {
        var pb = await get("f/bio.json"), pos = {}; pb.forEach(function (x) { pos[fold(x.player)] = String(x.position || "").split("-")[0]; });
        var mine2 = pos[fold(o2.Player)];
        if (mine2) {
          var same = ranked.filter(function (r) { return pos[fold(r.Player)] === mine2; }), at = same.indexOf(o2) + 1;
          if (at > 0) why += " Among " + same.length + " " + mine2 + "s with contracts we value, his is " + (at <= same.length / 2 ? ordinal(at) + "-best" : ordinal(same.length - at + 1) + "-worst") + ".";
          try {
            var pl2 = (await get("f/players.json")).filter(function (r) { return pos[fold(r.Player)] === mine2; }).sort(function (a, b) { return a.RANK - b.RANK; });
            var pr = pl2.findIndex(function (r) { return fold(r.Player) === fold(o2.Player); }) + 1;
            if (pr > 0) why += " As a player he\u2019s " + ordinal(pr) + " of " + pl2.length + " " + mine2 + "s on our ratings this season.";
          } catch (e) {}
        }
      }
    } catch (e) { why = ""; } }
    for (var k = 0; k < Math.min(list.length, 4); k++) {
      var r = list[k];
      html += '<div class="acard"><b>' + (await nameLink(r.Player)) + '</b> <span class="ab-tm">' + esc(TEAMS[r.TEAM] || r.TEAM) + "</span>" + kv([
        ["Paid this season", money(r.SALARY_NOW_M)], ["Through", esc(r.THROUGH) + " (" + r.YEARS + " season" + (r.YEARS > 1 ? "s" : "") + ")"],
        ["Owed", r.NOT_VALUED ? null : money(r.OWED_M)], ["Worth", r.NOT_VALUED ? null : money(r.WORTH_M)],
        ["Value", r.NOT_VALUED ? '<span class="ask-dim">not valued yet: not enough minutes this season</span>' : (r.VALUE_M >= 0 ? "+" : "") + money(r.VALUE_M) + ' <span class="ask-dim">(' + ordinal(rankOf(r)) + " of " + ranked.length + ")</span>"],["Value per year", r.NOT_VALUED || r.YEARS < 2 ? null : (r.VALUE_M >= 0 ? "+" : "\u2212") + money(Math.abs(r.VALUE_M / r.YEARS))],]) + "</div>";
    }
    html = html.replace(/<\/div>$/, "") + (list.length === 1 && list[0].NOTE ? '<p class="ask-sub"><b>Note:</b> ' + esc(list[0].NOTE) + "</p></div>" : "</div>");
    // years left, said out loud (user, Dec 26: a visitor asked why Ausar Thompson is worth more than Luka Dončić): a long
    // cheap deal can out-total a short great one, so when the per-year order flips, say why
    var pv = list.filter(function (r) { return !r.NOT_VALUED && r.YEARS > 0; });
    if (pv.length >= 2 && pv[0].YEARS !== pv[1].YEARS) {
      var x0 = pv[0], x1 = pv[1], y0v = x0.VALUE_M / x0.YEARS, y1v = x1.VALUE_M / x1.YEARS, sy = function (n) { return n + " season" + (n > 1 ? "s" : ""); };
      var pm = function (v) { return (v >= 0 ? "+" : "\u2212") + money(Math.abs(v)); };
      var hi = x0.VALUE_M >= x1.VALUE_M ? x0 : x1, lo = hi === x0 ? x1 : x0;
      html += (hi.VALUE_M / hi.YEARS < lo.VALUE_M / lo.YEARS)
        ? '<p class="ask-sub"><b>Per year it flips:</b> ' + esc(lo.Player) + " is " + pm(lo.VALUE_M / lo.YEARS) + " a year over his salary, " + esc(hi.Player) + " " + pm(hi.VALUE_M / hi.YEARS)
          + ". " + esc(hi.Player) + "\u2019s total is bigger because his deal has " + sy(hi.YEARS) + " left to " + esc(lo.Player) + "\u2019s " + sy(lo.YEARS) + ". Value counts every year left, so it isn\u2019t a ranking of who\u2019s better.</p>"
        : '<p class="ask-sub">Years left matter: ' + esc(x0.Player) + " has " + sy(x0.YEARS) + ", " + esc(x1.Player) + " " + sy(x1.YEARS) + ". Per year: " + pm(y0v) + " and " + pm(y1v) + ".</p>";
    }
    var def = list.some(function (r) { return !r.NOT_VALUED; }) ? '<p class="ask-sub">Owed: salary left on the deal. Worth: his projected wins over those seasons, priced at what teams pay for a win (our estimate). Value: worth minus owed, every season of the deal counted whole. Trade answers use trade value instead (the Trade machine\u2019s: only the games left, plus the edge of holding his rights), so the two can differ.</p>' : "";
    return { verdict: verdict, why: why, html: missing(spec, list, "Player", "Not in our rankings this season (they cover rotation players with enough minutes)") + html + def, source: "contracts.html" };
  };
  // ---------- trades (Dec 26: the user OK'd grading a visitor's trade, and offering our own ideas, said to be ours) ----------
  // Values are the trade machine's own: each player's TRADE_VALUE_M, what his contract is worth to an average team from
  // today on (team/trade_value.py). Salaries go through the machine's own cap rules (cbaRules, from ask/f/cba.json), and
  // every answer links to the machine with the trade loaded.
  // a player his team only got this season (offseason or midseason) isn't flipped right away (user, Dec 26: Denver just
  // traded for Hachimura and is winning with the new depth): from the bio, last season on another team
  async function newHereSet() {
    var b = await get("f/bio.json"), out = {};
    b.forEach(function (x) { var l = x.teams_since_2015_16 || [], n = l.length; if (n >= 2 && l[n - 1][1] === x.team && l[n - 2][1] !== x.team) out[fold(x.player)] = 1; });
    return out;
  }
  // where a team stands (user, Dec 26): a winning team doesn't dump players just to save money; a losing one sells
  // veterans for an expiring deal or younger players. Top 10 by record or over .550 = contending; bottom 8 = rebuilding.
  async function standing() {
    var st = await get("f/standings.json"), wp = {}, rec = {};
    st.forEach(function (x) { wp[x.TEAM] = x.W / Math.max(1, x.W + x.L); rec[x.TEAM] = x.W + "\u2013" + x.L; });
    var order = Object.keys(wp).sort(function (a, b) { return wp[b] - wp[a]; });
    return { contend: function (t) { var i = order.indexOf(t); return i >= 0 && (i < 10 || wp[t] > 0.55); }, rebuild: function (t) { var i = order.indexOf(t); return i >= order.length - 8; }, rec: rec };
  }
  var HEALTHY = 0.82;     // the most the contract model projects for anyone (a player who played every game lately): "healthy"
  var T_EVEN = 5;
  function tSum(l, k) { return l.reduce(function (s, r) { return s + (+r[k] || 0); }, 0); }
  // this season's wins from a trade, the Trade machine's way (trade.html delta()): a player who leaves hands his minutes
  // to his old team's bench, one who arrives takes them from his new team's bench (Dec 29: summing three-season wins let
  // two lesser players "replace" one starter). Returns wins for team a and team b; null without the data.
  var TWD = null;
  async function tWinsData() { if (TWD === null) { try { TWD = await get("f/tradewins.json"); } catch (e) { TWD = false; } } return TWD || null; }
  function tWins(W, a, b, ga, gb) {
    if (!W) return null;
    var idx = {}; Object.keys(W.p).forEach(function (n) { idx[fold(n)] = W.p[n]; });
    var s = {}; s[a] = 0; s[b] = 0;
    var move = function (r, src, dst) {
      var p = idx[fold(r.Player)], S = W.t[src], D = W.t[dst];
      if (!p || !S || !D) return;
      var eff = S[1] ? Math.max(S[1] - (p[2] || 0), 0) / S[1] : 0;
      s[src] += 5 * p[1] * (S[0] - p[0]) / 240 * S[1] * eff;
      s[dst] += 5 * p[1] * (p[0] - D[0]) / 240 * D[1] * eff;
    };
    ga.forEach(function (r) { move(r, a, b); }); gb.forEach(function (r) { move(r, b, a); });
    var o = {}; o[a] = W.k * s[a]; o[b] = W.k * s[b]; return o;
  }
  function wTxt(v) { return (v >= 0 ? "+" : "\u2212") + Math.abs(v).toFixed(1); }
  // the Trade machine's cap rules for players (trade.html fits/cbaCheck, ported Dec 26 so Ask and the machine agree):
  // matching room by apron, traded player exceptions, hard caps, and no combining salaries over the 2nd apron
  function cbaRules(C, con) {
    var pay = function (t) { return C.pay[t] != null ? C.pay[t] : con.filter(function (r) { return r.TEAM === t; }).reduce(function (a, r) { return a + (+r.SALARY_NOW_M || 0); }, 0); };
    var apr = function (t) { return pay(t) + (C.extra[t] || 0); };
    var hardLimit = function (t) { return Math.max(C.hard[t] === "second" ? C.apron2 : C.apron1, apr(t)); };
    var room = function (out, ap) { return ap > C.apron1 ? out : Math.max(Math.min(2 * out + 0.25, out + C.band), 1.25 * out + 0.25); };
    var bon = function (r) { return (C.bon || {})[(T_BIO[fold(r.Player)] || r.Player) + "|" + r.TEAM] || 0; };
    var absorbed = function (t, ins, ap) {
      if (ap > C.apron1 + 1e-6 || !(C.tpe[t] || []).length) return 0;
      var free = C.tpe[t].slice(), a = 0;
      ins.slice().sort(function (x, y) { return y - x; }).forEach(function (s) {
        var j = free.map(function (e, i) { return [e[0], i]; }).filter(function (e) { return e[0] >= s - 1e-6; }).sort(function (x, y) { return x[0] - y[0]; })[0];
        if (j) { a += s; free.splice(j[1], 1); }
      });
      return a;
    };
    var tier = function (x, ap) { return ap > C.apron2 ? "over the 2nd apron" : ap > C.apron1 ? "over the 1st apron" : x > C.tax ? "over the tax" : x > C.cap ? "over the cap" : "under the cap"; };
    // why team t can't do it (empty: it can), sending `give` and getting `get` (contract rows)
    return function (t, give, get) {
      var out = tSum(give, "SALARY_NOW_M"), inn = tSum(get, "SALARY_NOW_M"), why = [], name = "The " + (TEAMS[t] || t);
      var after = pay(t) - out + inn, ap = apr(t) - out + inn + get.reduce(function (s, r) { return s + bon(r); }, 0) - give.reduce(function (s, r) { return s + bon(r); }, 0);
      var ins = get.map(function (r) { return +r.SALARY_NOW_M || 0; }), outs = give.map(function (r) { return +r.SALARY_NOW_M || 0; });
      if (after > C.cap && inn > out + 1e-6 && inn > room(out, ap) + 1e-6) {
        var a = absorbed(t, ins, ap);
        if (inn - a > out + 1e-6 && inn - a > room(out, ap) + 1e-6)
          why.push(ap > C.apron1 ? name + " would end " + tier(after, ap) + ", where a team can\u2019t take back more salary than it sends (" + money(inn) + " in, " + money(out) + " out)."
            : name + " can take back at most " + money(room(out, ap)) + " for " + money(out) + " sent, and this brings in " + money(inn - a) + ".");
      }
      if (C.hard[t] && ap > hardLimit(t) + 1e-6) why.push(name + " are hard-capped at the " + C.hard[t] + " apron this season, and this would put them over it.");
      if (ap > C.apron2 && outs.length > 1 && Math.max.apply(null, [0].concat(ins)) > Math.max.apply(null, [0].concat(outs)) + 1e-6)
        why.push(name + " would end over the 2nd apron, where a team can\u2019t combine players\u2019 salaries to bring in a bigger one.");
      return why;
    };
  }
  // the Trade machine spells names as the bio does ("Luka Dončić"); the contract data drops accents ("Luka Doncic")
  var T_BIO = {};
  async function tSpell() { if (!Object.keys(T_BIO).length) (await get("f/bio.json")).forEach(function (b) { T_BIO[fold(b.player)] = b.player; }); }
  function tLink(a, b, ga, gb) {
    var tok = function (l) { return l.map(function (r) { return "P:" + (T_BIO[fold(r.Player)] || r.Player); }).join("|"); };
    return "trade.html?" + new URLSearchParams({ a: a, b: b, ga: tok(ga), gb: tok(gb) }).toString();
  }
  function tNames(l) { var n = l.map(function (r) { return T_BIO[fold(r.Player)] || r.Player; }); return n.length < 3 ? n.join(" and ") : n.slice(0, -1).join(", ") + " and " + n[n.length - 1]; }
  async function tSides(a, b, ga, gb) {       // what each team gets, as cards
    var side = async function (t, get) {
      var rows = [];
      for (var i = 0; i < get.length; i++) rows.push([await nameLink(T_BIO[fold(get[i].Player)] || get[i].Player), money(get[i].TRADE_VALUE_M), money(get[i].SALARY_NOW_M) + (get[i].THROUGH ? '<div class="ask-sub">this season, deal thru ' + esc(String(get[i].THROUGH).replace(/^20(\d\d)-(\d\d)$/, "\u2019$2")) + "</div>" : "")]);
      return '<div class="acard"><b>The ' + esc(TEAMS[t] || t) + " get</b>" + table(["Player", "Value", "Salary now"], rows, true) + "</div>";
    };
    return (await side(a, gb)) + (await side(b, ga));
  }
  function tSalary(rules, a, b, ga, gb) {      // the cap check, both ways: [] when it works
    return rules(a, ga, gb).concat(rules(b, gb, ga));
  }
  var T_FOOT = "Picks named in the question count the way the Trade machine counts them by default: at what teams have actually paid for picks in real trades, about " + "10% of what our pick model says they\u2019re worth. A \u201cfirst\u201d means the team\u2019s earliest first-round pick that isn\u2019t heavily protected. Trade value: what the contract is worth to an average team from today on, as in the Trade machine: only the games left, in today\u2019s cap dollars, plus the edge of holding his rights after the deal. That\u2019s why it differs from the contract value on the Contracts page, which counts every season of the deal whole, the way contracts are quoted. It doesn\u2019t know fit, need or timeline. Salaries are checked with the Trade machine\u2019s cap rules, for players only (not trade bonuses, recent signings, no-trade clauses or roster spots).";
  // picks said in a trade question (Dec 26, a blind test: "rui + a first for herb jones" was graded without the pick).
  // Each comma/plus/and part of a side that reads as a pick: "a first", "two 2nds", "2029 first round pick", "a protected first"
  var PICK_PART = /^(?:(a|an|one|two|three|four|five|2|3|4|5|20[2-3]\d)\s+)?(?:(?:un|lottery[- ]|top[- ]\d+[- ])?protected\s+|future\s+|swap\s+)*(first|1st|second|2nd)s?(?:[- ]round(?:ers?)?)?(?:\s+(?:round\s+)?(?:picks?|swaps?))?$/;
  function pickParts(seg) {
    var out = [];
    String(seg || "").toLowerCase().replace(/[?!.]/g, " ").split(/\s*(?:,|\band\b|&|\+|\bplus\b|\bwith\b)\s*/).forEach(function (x) {
      var m = x.trim().replace(/^(?:the|and|plus)\s+/, "").match(PICK_PART); if (!m) return;
      var n = m[1], yr = n && /^20/.test(n) ? +n : null, k = !n || yr ? 1 : ({ a: 1, an: 1, one: 1, two: 2, "2": 2, three: 3, "3": 3, four: 4, "4": 4, five: 5, "5": 5 })[n] || 1;
      out.push({ n: k, year: yr, round: /^(first|1st)$/.test(m[2]) ? 1 : 2 });
    });
    return out;
  }
  // the team's picks a fan most likely means: its earliest of that round worth something (a 1-4 protected pick isn't "a first")
  function choosePicks(list, want, used) {
    var got = [];
    var rnd = (list || []).filter(function (p) { return p[3] === want.round && used.indexOf(p[0]) < 0; });
    var top = Math.max.apply(null, rnd.map(function (p) { return p[1]; }).concat([0]));
    var ok = rnd.filter(function (p) { return (want.year ? p[2] === want.year : true) && p[1] >= 0.25 * top && !/: \w{3} 1-\d+$/.test(p[0]); }).sort(function (a, b) { return a[2] - b[2] || b[1] - a[1]; });
    for (var i = 0; i < ok.length && got.length < want.n; i++) { got.push(ok[i]); used.push(ok[i][0]); }
    return got;
  }
  FACT.trade = async function (man, spec, extra) {
    await tSpell();
    var con = await get("f/contracts.json"), want = spec.players || [], rules = cbaRules(await get("f/cba.json"), con);
    // a player the fan wants to keep ("would they have to give up Draymond to get one of those guys", Muse, Dec 29):
    // left out of every package, never the one moving
    var keepOut = outSet(spec), wantF = want.map(fold);
    if (Object.keys(keepOut).length) con = con.filter(function (r) { var f = fold(r.Player); return !keepOut[f] || wantF.indexOf(f) >= 0; });
    var find = function (n) { var f = fold(n); return con.filter(function (r) { return r.TEAM && fold(r.Player) === f; })[0]; };
    var rows = want.map(find), none = want.filter(function (n, i) { return !rows[i]; }), unval = rows.filter(function (r) { return r && r.TRADE_VALUE_M == null; });
    if (none.length) return { html: '<p class="ask-none">No contract for ' + esc(none.join(", ")) + " in our data, so Ask can\u2019t value that trade.</p>", source: "trade.html" };
    if (unval.length) return { html: '<p class="ask-none">' + esc(tNames(unval)) + (unval.length > 1 ? " haven\u2019t" : " hasn\u2019t") + " played enough for a trade value yet, so Ask can\u2019t grade that one.</p>", source: "trade.html" };
    var teams = []; rows.forEach(function (r) { if (teams.indexOf(r.TEAM) < 0) teams.push(r.TEAM); });
    if (spec.intent === "suggest" && teams.length > 1) {    // one idea per player's team, starting with the first named
      var r0 = rows.filter(function (r) { return r.TEAM === teams[0]; }), rest = rows.filter(function (r) { return r.TEAM !== teams[0]; });
      var one = await tIdea(con, rules, r0, teams[0], (spec.teams || []).filter(function (t) { return t !== teams[0] && TEAMS[t]; }), spec.stat === "UPGRADE", want);
      one.verdict = esc(tNames(r0)) + " and " + esc(tNames(rest)) + " are on different teams, so this is " + esc(tNames(r0)) + " first; ask again for " + esc(tNames(rest)) + ". " + (one.verdict || "");
      return one;
    }
    if (spec.intent === "suggest" || teams.length === 1) return tIdea(con, rules, rows, teams[0], (spec.teams || []).filter(function (t) { return t !== teams[0] && TEAMS[t]; }), spec.stat === "UPGRADE", want);
    if (teams.length > 2) return { html: '<p class="ask-none">Ask grades two-team trades. For three teams, build it in the <a href="trade.html">Trade machine</a>.</p>', source: "trade.html" };
    var a = teams[0], b = teams[1], ga = rows.filter(function (r) { return r.TEAM === a; }), gb = rows.filter(function (r) { return r.TEAM === b; });
    // picks, counted the way the Trade machine counts them by default ("as teams trade them")
    var ql = String((extra && extra.question) || "").toLowerCase(), cut = ql.search(/\bfor\b/), PK = null;
    try { PK = await get("f/picks.json"); } catch (e) { PK = null; }
    var segL = cut >= 0 ? ql.slice(0, cut) : "", segR = cut >= 0 ? ql.slice(cut + 3) : ql;
    var inSeg = function (g, seg) { return g.some(function (r) { return seg.indexOf(fold(last(r.Player))) >= 0; }); };
    var sideL = inSeg(gb, segL) && !inSeg(ga, segL) ? b : a, sideR = sideL === a ? b : a;
    var pw = PK ? PK.pick_w : 0, pkA = [], pkB = [], used = [], short = [];
    if (PK) [[segL, sideL], [segR, sideR]].forEach(function (x) {
      pickParts(x[0]).forEach(function (w) {
        var got = choosePicks(PK.picks[x[1]], w, used);
        if (got.length < w.n) short.push("the " + (TEAMS[x[1]] || x[1]) + " don\u2019t have " + (w.n > 1 ? w.n + " " : "a ") + (w.year ? w.year + " " : "") + (w.round === 1 ? "first" : "second") + (w.n > 1 ? "s" : "") + " to trade" + (got.length ? " (we used " + got.length + ")" : ""));
        (x[1] === a ? pkA : pkB).push.apply(x[1] === a ? pkA : pkB, got);
      });
    });
    var pv = function (l) { return l.reduce(function (t, p) { return t + p[1] * pw; }, 0); };
    var netA = tSum(gb, "TRADE_VALUE_M") + pv(pkB) - tSum(ga, "TRADE_VALUE_M") - pv(pkA), by = Math.abs(netA), win = netA >= 0 ? a : b;
    var bad = tSalary(rules, a, b, ga, gb), even = by < T_EVEN, wn = esc(TEAMS[win] || win);
    var verdict = bad.length
      ? '<span style="color:#F6AD55">This trade doesn\u2019t work under the CBA.</span> ' + esc(bad.join(" ")) + (even ? " If it were allowed, it\u2019d be about even on value." : " If it were allowed, the " + wn + " would win it by " + money(by) + " of value.")
      : even ? "About even: neither side gains more than " + (by < 1 ? "$1M" : money(by)) + " of value. We call anything under $5M a toss-up. It works under the cap rules."
      : "The <b>" + wn + "</b> win it by " + money(by) + " of value. It works under the cap rules.";
    var lose = netA >= 0 ? b : a;      // who says no (Muse, Dec 26: "who says no" got only the cap answer)
    if (!even) verdict += " The " + esc(TEAMS[lose] || lose) + " would " + (by > 50 ? "say no" : "likely say no") + ": they\u2019d give up " + money(by) + " more value than they get back" + (by > 50 ? "." : ", unless picks make up the gap.");
    // and wins this season (Dec 29, the user: Brunson for Clowney + Murphy was "about even" for a Knicks team trying to win)
    var WW = tWins(await tWinsData(), a, b, ga, gb);
    if (WW && !bad.length) {
      // the same teams the trade ideas protect: a contender, or a team that isn't rebuilding sending one of its three best
      var SDg = await standing(), best3 = function (t) { return con.filter(function (r) { return r.TEAM === t; }).sort(function (x, y) { return (y.CORE_WINS_3 || 0) - (x.CORE_WINS_3 || 0); }).slice(0, 3).map(function (r) { return r.Player; }); };
      var sends = function (t) { var b3 = best3(t); return (t === a ? ga : gb).filter(function (r) { return b3.indexOf(r.Player) >= 0; }); };
      var sayNo = [a, b].filter(function (t) { return WW[t] <= -1 && (SDg.contend(t) || (sends(t).length && !SDg.rebuild(t))); });
      verdict += " This season, by the Trade machine\u2019s estimate: the " + esc(TEAMS[a] || a) + " " + wTxt(WW[a]) + " wins, the " + esc(TEAMS[b] || b) + " " + wTxt(WW[b]) + ".";
      sayNo.forEach(function (t) { if (t !== lose || even) verdict += " The <b>" + esc(TEAMS[t] || t) + "</b> (" + SDg.rec[t] + ") would likely say no: " + (SDg.contend(t) ? "they\u2019re trying to win now" : esc(tNames(sends(t))) + (sends(t).length > 1 ? " are" : " is") + " one of their three best players") + ", and this costs them about " + Math.abs(WW[t]).toFixed(1) + " wins this season."; });
    }
    var pkHtml = "";
    if (pkA.length || pkB.length) {
      var prow = function (t, p) { return [esc(TEAMS[t] || t), esc(p[0]), money(p[1] * pw), money(p[1])]; };
      pkHtml = table(["Sent by", "Pick", "As teams trade them", "Our model"], pkA.map(function (p) { return prow(a, p); }).concat(pkB.map(function (p) { return prow(b, p); })), true);
      verdict += " That counts " + esc(pkA.concat(pkB).map(function (p) { return p[0].replace(/:.*/, "") + (p[0].indexOf(":") > 0 ? " (" + p[0].split(": ")[1] + ")" : ""); }).join(" and ")) + " the way real trades have priced picks.";
    }
    if (short.length) verdict += " Note: " + esc(short.join("; ")) + ".";
    // "what picks would make it fair": the winner's fewest picks that close the gap, as teams trade them
    if (!even && /\bpicks?\b/.test(ql) && /\b(fair|even|balance|make up|close|worth it|enough)\b/.test(ql)) {
      var lose2 = netA >= 0 ? b : a, give2 = (PK && PK.picks[win] || []).filter(function (p) { return used.indexOf(p[0]) < 0; }).sort(function (x, y) { return y[1] - x[1]; }), add = [], s2 = 0;
      for (var gi = 0; gi < give2.length && add.length < 3 && s2 < by; gi++) { add.push(give2[gi]); s2 += give2[gi][1] * pw; }
      verdict += s2 >= by
        ? " To even it, the " + esc(TEAMS[win] || win) + " would add " + esc(add.map(function (p) { return p[0]; }).join(" and ")) + " (" + money(s2) + " the way teams trade picks)."
        : " Picks alone can\u2019t close that: " + (add.length ? "even the " + esc(TEAMS[win] || win) + "\u2019 " + (add.length > 1 ? add.length + " best picks add" : "best pick adds") + " only " + money(s2) + " the way teams trade picks (our model would call them " + money(add.reduce(function (t, p) { return t + p[1]; }, 0)) + "), against a " + money(by) + " gap." : "the " + esc(TEAMS[win] || win) + " have no picks left to add.");
    }
    var link = tLink(a, b, ga, gb);
    return { verdict: verdict, html: (await tSides(a, b, ga, gb)) + pkHtml
      + '<p class="ask-sub"><a href="' + esc(link) + '">Open this trade in the Trade machine</a> to see how it moves each team\u2019s wins, or add picks.</p><p class="ask-sub">' + esc(T_FOOT) + "</p>", source: link };
  };
  // our own idea: the named player(s) go from their team for a package from the other side, salaries roughly
  // matched and value as close to even as we can get it (fewest players when it's close). Said plainly to be ours.
  // up = "who should the Warriors get using Porzingis' salary" (Dec 26): the best player coming back (this season's
  // wins per 82 games), among deals the other team doesn't lose more than T_UP of value on; else the closest-value deal
  var T_FAIR = 5;    // $M: the most one side of a trade idea can come out behind (user, Dec 27: was 15; at 5, 53 of 60 upgrade questions still find a deal vs 55)
  var T_UP = 0;   // the other team must come out even or ahead: "the trade has to make sense for both teams" (user, Dec 26)
  async function tIdea(con, rules, give, from, partners, up, named) {
    // trading his team's best player (user, Dec 28: "0% chance the Warriors trade Curry for Grayson Allen, Coby White and
    // Royce O'Neale"): a team moving its star wants one real player back, not three role players, so rank by the best one
    var mine3 = con.filter(function (r) { return r.TEAM === from && r.CORE_WINS_3 != null; }).sort(function (a, b) { return b.CORE_WINS_3 - a.CORE_WINS_3; }).slice(0, 2).map(function (r) { return fold(r.Player); });
    var star = !up && give.some(function (g) { return mine3.indexOf(fold(g.Player)) >= 0; });
    var pr = {}; if (up || star) (await get("f/players.json")).forEach(function (r) { pr[fold(r.Player)] = r; });
    var good = function (pkg) { return Math.max.apply(null, pkg.map(function (r) { var x = pr[fold(r.Player)]; return x && x.GP >= 10 ? x.WINS_82 : -99; })); };
    var pool = con.filter(function (r) { return r.TEAM && r.TEAM !== from && r.TRADE_VALUE_M != null && (!partners.length || partners.indexOf(r.TEAM) >= 0) });
    var gs = tSum(give, "SALARY_NOW_M"), gv = tSum(give, "TRADE_VALUE_M"), best = {}, byTeam = {};
    pool.forEach(function (r) { (byTeam[r.TEAM] = byTeam[r.TEAM] || []).push(r); });
    // it has to make sense for them too (user, Dec 26: no "Lillard for an expiring", no "Brandon Miller for an expiring"):
    // a team doesn't give up its young core (under 25) or its two best players for salary relief
    // what makes sense for both (user, Dec 26): a player who isn't playing (Porziņģis, stepped away) is salary to clear:
    // nothing back runs more than a season past his deal (user loosened it, Dec 26; the team keeps most of its cap space), and a player who isn't playing (Porziņģis, stepped away) is only salary, so the other side's reason is saving money:
    // they send close to his salary back (within T_BUY: what he'd give back in a buyout makes up the rest) and lose no
    // more than T_EVEN of value. Otherwise they must come out even or ahead on value.
    var C = await get("f/cba.json"), thru = function (r) { return +String(r.THROUGH || "0").slice(0, 4); };
    var lastOut = Math.max.apply(null, give.map(thru)), chip = up && good(give) <= -99;
    var T_BUY = 3, taxed = function (t) { return (C.pay[t] || 0) + (C.extra && C.extra[t] || 0) > C.tax; }, SD = await standing();
    // who takes him: a team over the tax that isn't contending saves money; a rebuilding team sheds a veteran's
    // longer deal for his expiring one (the Clippers and Aaron Gordon, user's example)
    var dumpWhy = function (t, pkg) {
      if (taxed(t) && !SD.contend(t)) return "money";
      if (SD.rebuild(t) && pkg.every(function (r) { return r.AGE != null && r.AGE >= 28 && thru(r) > lastOut; })) return "rebuild";
      return null;
    };
    // and only a team in a money crunch takes him (user, Dec 26: "teams under the tax have no need to weaken their team"):
    // it has to be over the luxury tax and send back at least his salary, so his buyout is money saved
    var top2Of = {};
    if (up) Object.keys(byTeam).forEach(function (t) {
      var top2 = top2Of[t] = byTeam[t].map(function (r) { return pr[fold(r.Player)]; }).filter(Boolean).sort(function (a, b) { return a.RANK - b.RANK; }).slice(0, 2).map(function (x) { return fold(x.Player); });
      byTeam[t] = byTeam[t].filter(function (r) { return !(r.AGE != null && r.AGE < 25) && top2.indexOf(fold(r.Player)) < 0; });
    });
    // nobody offers the players they're built around (user, Dec 27: "Warriors send Stephen Curry to the Wizards for Will
    // Riley and Anthony Davis"): a team that isn't rebuilding keeps its two best by wins over the next three seasons, a
    // rebuilding one keeps its young core (under 25 among its three best). Unless the question names him.
    var SD0 = await standing(); named = (named || []).map(fold);
    Object.keys(byTeam).forEach(function (t) {
      var all = con.filter(function (r) { return r.TEAM === t && r.CORE_WINS_3 != null; }).sort(function (a, b) { return b.CORE_WINS_3 - a.CORE_WINS_3; });
      var keep = (SD0.rebuild(t) ? all.slice(0, 3).filter(function (r) { return r.AGE != null && r.AGE < 25; }) : all.slice(0, 2)).map(function (r) { return fold(r.Player); });
      byTeam[t] = byTeam[t].filter(function (r) { var f = fold(r.Player); return keep.indexOf(f) < 0 || named.indexOf(f) >= 0; });
    });
    // a salary dump can be paired with another salary for a bigger target (user, Dec 26): one more of our players,
    // never one of our three best or a young one, and the cap rules decide whether we can aggregate
    var gives = [give];
    if (chip) {
      var ours = con.filter(function (r) { return r.TEAM === from && r.TRADE_VALUE_M != null && give.every(function (g) { return fold(g.Player) !== fold(r.Player); }); });
      var core = ours.filter(function (r) { return r.CORE_WINS_3 != null; }).sort(function (a, b) { return b.CORE_WINS_3 - a.CORE_WINS_3; }).slice(0, 3).map(function (r) { return fold(r.Player); });
      ours.forEach(function (r) { if (core.indexOf(fold(r.Player)) < 0 && !(r.AGE != null && r.AGE < 25) && r.SALARY_NOW_M >= 2) gives.push(give.concat([r])); });
    }
    gives.forEach(function (G) {
      var gs2 = tSum(G, "SALARY_NOW_M"), gv2 = tSum(G, "TRADE_VALUE_M"), extra = G.length > give.length;
      Object.keys(byTeam).forEach(function (t) {
        var l = byTeam[t], n = l.length, i, j, k;
        var tryIt = function (pkg) {
          var ps = tSum(pkg, "SALARY_NOW_M");
          if (rules(from, G, pkg).length || rules(t, pkg, G).length) return;
          var gap = tSum(pkg, "TRADE_VALUE_M") - gv2, score = Math.abs(gap) + 3 * (pkg.length - 1) + (star ? 3 * (pkg.length - 1) - 1.5 * good(pkg) : 0);
          if (up) { if (pkg.length > 2 || good(pkg) <= good(G) || (chip && pkg.some(function (r) { return thru(r) > lastOut + 1; }))) return;
            if (chip ? !dumpWhy(t, pkg) || (dumpWhy(t, pkg) === "money" && ps < gs2 - 1e-6) || gap > T_EVEN : gap > T_UP) return; score = -good(pkg) + 0.5 * (pkg.length - 1) + (extra ? 0.5 : 0); }   // and it has to help them: a better player back
          if (!best[t] || score < best[t].score) best[t] = { t: t, pkg: pkg, score: score, give: G };
        };
        for (i = 0; i < n; i++) { tryIt([l[i]]); for (j = i + 1; j < n; j++) { tryIt([l[i], l[j]]); if (!chip) for (k = j + 1; k < n; k++) tryIt([l[i], l[j], l[k]]); } }
      });
    });
    var ideas = Object.keys(best).map(function (t) { return best[t]; }).sort(function (x, y) { return x.score - y.score; });
    // a winning team doesn't trade a top player for a cheaper contract that plays worse (Dec 26, a retest: Brunson for
    // Tidjane Salaun alone was "about even" on trade value, which ignores wins). For a team in the top 10, an idea must
    // keep its next three seasons' wins within 2 of what it sends out.
    var W3 = function (g) { return g.reduce(function (t, r) { return t + (r.CORE_WINS_3 || 0); }, 0); }, cut0 = ideas.length;
    // the same for any team that isn't rebuilding when one of its three best (next three seasons' wins) is in the deal:
    // the 15-16 Knicks wouldn't move Brunson for Salaun either
    var top3 = con.filter(function (r) { return r.TEAM === from; }).sort(function (a, b) { return (b.CORE_WINS_3 || 0) - (a.CORE_WINS_3 || 0); }).slice(0, 3).map(function (r) { return r.Player; });
    var core3 = give.some(function (r) { return top3.indexOf(r.Player) >= 0; });
    // and this season's wins, the Trade machine's way: no more than 1 lost (three-season sums let two lesser players
    // stand in for one starter: Brunson for Clowney + Murphy, Dec 29)
    var TW0 = await tWinsData();
    var nowW = function (x) { var w = tWins(TW0, from, x.t, x.give || give, x.pkg); return w ? w[from] : 0; };
    // and no star for a lesser player plus filler (Dec 29, the user: "Brunson for Okongwu & Finney-Smith can't pass"):
    // the best player coming back must rate within max(0.25, 15%) of the best one going out (this season's rating)
    var rt = function (r) { var p = TW0 && TW0.p[r.Player]; if (!p && TW0) { var f = fold(r.Player); Object.keys(TW0.p).some(function (n) { if (fold(n) === f) { p = TW0.p[n]; return true; } }); } return p ? p[0] : null; };
    var bestR = function (g) { var v = g.map(rt).filter(function (x) { return x != null; }); return v.length ? Math.max.apply(null, v) : null; };
    var closeR = function (x) { var o = bestR(x.give || give), i = bestR(x.pkg); return o == null || i == null || i >= o - Math.max(0.25, 0.15 * Math.abs(o)); };
    if (SD.contend(from) || (core3 && !SD.rebuild(from))) ideas = ideas.filter(function (x) { return W3(x.pkg) >= W3(x.give || give) - 2 && nowW(x) >= -1 && (!core3 || closeR(x)); });
    var winsCut = cut0 > 0 && !ideas.length;
    // both teams have to come out close (user: "both teams must benefit"; blind test Dec 26: a Herb Jones idea left the
    // Lakers $40M behind, and a scan on Dec 27 found 43 of 404 ideas more than $15M apart, Wembanyama for a Grizzlies
    // package $181M short). An idea more than T_FAIR apart either way is no idea.
    var unfair = !winsCut && ideas.length > 0;
    ideas = ideas.filter(function (x) { return Math.abs(tSum(x.give || give, "TRADE_VALUE_M") - tSum(x.pkg, "TRADE_VALUE_M")) <= T_FAIR; });
    unfair = unfair && !ideas.length;
    // the plausible ones and why each would or wouldn't work (user, Dec 26: "have Ask list plausible trades and why
    // they wouldn't work, and let people push back"): the best-rated players paid near his salary, one row each
    var close = "";
    if (chip) {
      var why = function (r) {
        var t = r.TEAM, R = rules(from, give, [r]).concat(rules(t, [r], give)), nm = TEAMS[t] || t, pre = "";
        if (R.length) {     // legal if we pair him with another salary? then the reason is the other team's
          var pair = gives.slice(1).filter(function (G) { return !rules(from, G, [r]).length && !rules(t, [r], G).length; })[0];
          if (!pair) return String(R[0]).split(/(?<=\.)\s/)[0];
          pre = "Works under the cap if the " + (TEAMS[from] || from) + " add " + tNames(pair.slice(give.length)) + ", but ";
        }
        var why0 = whyNot(t, r, nm);
        return pre ? pre + why0.charAt(0).toLowerCase() + why0.slice(1) : why0;
      };
      var whyNot = function (t, r, nm) {
        if (taxed(t) && SD.contend(t) && !SD.rebuild(t)) return "The " + nm + " are " + SD.rec[t] + " and trying to win, so they won\u2019t move him just to save money.";
        if (!taxed(t) && !(SD.rebuild(t) && r.AGE >= 28 && thru(r) > lastOut)) return "The " + nm + " are under the tax and " + (SD.rebuild(t) ? "he\u2019s not a veteran on a longer deal they\u2019d want off the books." : "not rebuilding, so they have no reason to move him.");
        if (r.AGE != null && r.AGE < 25) return "He\u2019s part of the " + nm + "\u2019 young core.";
        if ((top2Of[t] || []).indexOf(fold(r.Player)) >= 0) return "He\u2019s one of the " + nm + "\u2019 two best players.";
        if (thru(r) > lastOut + 1) return "Signed through " + thru(r) + "-" + String(thru(r) + 1).slice(2) + ": it eats the Warriors\u2019 cap space.";
        if (r.SALARY_NOW_M < gs) return "The " + nm + " would take on salary, not save it.";
        return "Could work on paper.";
      };
      var cand = pool.filter(function (r) { var x = pr[fold(r.Player)]; return x && x.GP >= 10 && Math.abs(r.SALARY_NOW_M - gs) <= 6 && !(r.AGE != null && r.AGE < 25) && (top2Of[r.TEAM] || []).indexOf(fold(r.Player)) < 0; })
        .sort(function (a, b) { return good([b]) - good([a]); }).slice(0, 6);
      if (cand.length) close = '<p class="ask-sub"><b>The close calls</b>: the best players paid near his ' + money(gs) + " (leaving out each team\u2019s young core and two best players), and what stops each deal. Think one could work? Ask about it, like \u201c" + esc(give[0].Player.split(" ").pop()) + " for " + esc(cand[0].Player) + "\u201d.</p>"
        + table(["Player", "Salary", "What stops it"], cand.map(function (r) { return [esc(r.Player) + '<div class="ask-sub">' + esc(TEAMS[r.TEAM] || r.TEAM) + "</div>", money(r.SALARY_NOW_M) + '<div class="ask-sub">thru \u2019' + String(thru(r) + 1).slice(2) + "</div>", esc(why(r))]; }), true);
    }
    if (!ideas.length && chip) {
      var over = Object.keys(TEAMS).filter(function (t) { return t !== from && taxed(t); }).map(function (t) { return TEAMS[t]; });
      return { verdict: "We couldn\u2019t find a deal that makes sense for both sides. " + esc(tNames(give)) + " isn\u2019t playing, so the team taking him should be saving money (over the tax and not contending) or rebuilding and shedding a veteran\u2019s longer deal, and nothing coming back should run much past this season. " + ((C.pay[from] || 0) + (C.extra && C.extra[from] || 0) > C.apron2 - 2 ? " The " + esc(TEAMS[from] || from) + " are at the 2nd apron, so they can\u2019t take back more than his " + money(gs) + ", which leaves almost no room." : "")
        + " A pick sweetener or a third team could change that.",
        html: close + '<p class="ask-sub"><a href="trade.html?a=' + esc(from) + '">Try one in the Trade machine</a>.</p>', source: "trade.html" };
    }
    if (!ideas.length && up) return tIdea(con, rules, give, from, partners, false, named);
    if (unfair) return { ideas: [], up: !!up, verdict: "No fair deal we could find. Every package that works under the cap rules leaves one team more than " + money(T_FAIR) + " behind on value, so one side would say no. A bigger package, picks or a third team could change that.",
      html: close + '<p class="ask-sub"><a href="trade.html?a=' + esc(from) + '">Try one in the Trade machine</a>, where you can add picks.</p>', source: "trade.html" };
    if (winsCut) return { ideas: [], up: !!up, verdict: "No deal we found makes sense for the " + esc(TEAMS[from] || from) + " (" + SD.rec[from] + "). Every package that works under the cap rules and gives the other team a reason sends back players who\u2019d add fewer wins over the next three seasons than " + esc(tNames(give)) + ", and a winning team won\u2019t take that just because the contract is cheaper.", html: '<p class="ask-sub"><a href="trade.html?a=' + esc(from) + '">Try your own in the Trade machine</a>, which shows how a deal moves each team\u2019s wins.</p>', source: "trade.html?a=" + from };   // no clear upgrade that works for both: the closest even deal
    if (!ideas.length) return { html: '<p class="ask-none">We couldn\u2019t find players ' + (partners.length ? "on the " + esc(partners.map(function (t) { return TEAMS[t] || t; }).join(" or ")) + " " : "") + "whose salaries match " + esc(tNames(give)) + "\u2019s. Try a bigger package or picks in the <a href=\"trade.html?a=" + esc(from) + "\">Trade machine</a>.</p>", source: "trade.html" };
    var top = ideas[0], gb = top.pkg, net = tSum(top.give || give, "TRADE_VALUE_M") - tSum(gb, "TRADE_VALUE_M"), by = Math.abs(net), them = TEAMS[top.t] || top.t, us = TEAMS[from] || from;
    var how = by < T_EVEN ? "It\u2019s about even on value (within " + (by < 1 ? "$1M" : money(by)) + ")."
      : "The " + (net > 0 ? them : us) + " come out " + money(by) + " ahead on value" + (by > 20 ? ", so the " + (net > 0 ? us : them) + " would want picks to make up the rest." : ".");
    var star = up && pr[fold(gb.slice().sort(function (a, b) { return good([b]) - good([a]); })[0].Player)];
    // a salary dump leads as the closest call, not a confident pick (user, Dec 26: Denver just traded for Hachimura)
    var G0 = top.give || give;
    var verdict = (chip ? "<b>Closest on paper</b> (our numbers, not a rumor or a report): the " : "<b>Our idea, from the numbers</b> (not a rumor or a report): the ") + esc(us) + " send " + esc(tNames(G0)) + " to the " + esc(them) + " for " + esc(tNames(gb)) + ". "
      + (star && chip ? "Why it could work for both: " + esc(tNames(G0)) + " isn\u2019t playing, so for the " + esc(them) + " (" + SD.rec[top.t] + ") this is about " + (dumpWhy(top.t, gb) === "rebuild" ? "getting a veteran\u2019s longer deal off the books for an expiring one" : "money: they send back " + money(tSum(gb, "SALARY_NOW_M")) + " for his " + money(tSum(G0, "SALARY_NOW_M")) + " and can buy him out") + ", while the " + esc(us) + " get " + esc(star.Player) + " (" + ordinal(star.RANK) + " in our player ratings this season) " + (Math.max.apply(null, gb.map(thru)) <= lastOut ? "on a deal that ends this season, so they keep their cap space. " : "with nothing running past " + (Math.max.apply(null, gb.map(thru)) + 1) + ", so most of their cap space stays. ")
        : star ? esc(star.Player) + " is the best player we found who comes back for " + esc(tNames(G0)) + "\u2019s salary in a deal the " + esc(them) + " come out ahead on, without giving up their young core or best players: " + ordinal(star.RANK) + " in our player ratings this season. " : "")
      + esc(how) + " It works under the cap rules.";
    var more = ideas.slice(1, 4).map(function (x) { var add = (x.give || give).slice(give.length); return "the " + (TEAMS[x.t] || x.t) + " for " + tNames(x.pkg) + (add.length ? " (adding " + tNames(add) + ")" : ""); });
    var link = tLink(from, top.t, G0, gb);
    return { ideas: ideas, up: !!up, verdict: verdict, html: (await tSides(from, top.t, G0, gb)) + close
      + (more.length && !partners.length ? '<p class="ask-sub">Other close ones: ' + esc(more.join("; ").replace(/\.$/, "")) + ".</p>" : "")
      + '<p class="ask-sub"><a href="' + esc(link) + '">Open this idea in the Trade machine</a> to see how it moves each team\u2019s wins, add picks, or change it.</p><p class="ask-sub">' + esc(T_FOOT) + "</p>", source: link };
  }
  // ---------- a team's draft picks (Dec 26, a blind test: "what draft picks do we actually have left that we can trade?") ----------
  // ---------- bench vs starters (Dec 27, a blind-test leftover): a starter is anyone who started at least half the games he
  // played for his team (B-Ref starts); everyone else on the Players page's list is bench. Ranked by wins added, which
  // counts minutes and games, so a bench that plays a lot and plays well ranks high. ----------
  FACT.bench = async function (man, spec, extra) {
    var P = await get("f/players.json"), st = await get("f/standings.json"), gp = {};
    st.forEach(function (x) { gp[x.TEAM] = x.W + x.L; });
    // starters: the five with the most starts for the team (Dec 27, the user: "why do we say a team has 6 starters?";
    // "started half his games" let six through on teams with injuries). Ties go to minutes a game.
    var T = {};
    P.forEach(function (r) { if (r.GS == null || !r.TEAM) return; (T[r.TEAM] = T[r.TEAM] || { team: r.TEAM, all: [] }).all.push(r); });
    Object.keys(T).forEach(function (k) {
      var t = T[k], o = t.all.slice().sort(function (x, y) { return (y.GS - x.GS) || ((y.MIN || 0) - (x.MIN || 0)); });
      t.s = o.slice(0, 5).filter(function (r) { return r.GS > 0; }); t.b = o.filter(function (r) { return t.s.indexOf(r) < 0; });
    });
    var sg = function (x) { return (x < 0 ? "\u2212" : "+") + Math.abs(x).toFixed(1); };
    var sum = function (l, k) { return l.reduce(function (a, r) { return a + (r[k] || 0); }, 0); };
    var ppg = function (l, tm) { return sum(l.map(function (r) { return { x: (r.PTS || 0) * (r.GP || 0) }; }), "x") / Math.max(1, gp[tm] || 1); };
    var teams = Object.keys(T).map(function (k) { var t = T[k]; t.bw = sum(t.b, "WINS"); t.sw = sum(t.s, "WINS"); t.bp = ppg(t.b, k); t.sp = ppg(t.s, k); return t; });
    var byB = teams.slice().sort(function (a, b) { return b.bw - a.bw; }), byS = teams.slice().sort(function (a, b) { return b.sw - a.sw; });
    var note = '<p class="ask-sub">Starters: the five players with the most starts for the team (Basketball-Reference). Bench: everyone else on our Players list (players with too few games aren\u2019t counted). Wins added counts minutes and games, as on the Players page.</p>';
    var me = (spec.teams || [])[0];
    var thru = me ? await brefThrough(me, P) : "";
    if (thru) note = note.replace("(Basketball-Reference)", "(Basketball-Reference, through " + thru + "; it can run a night behind)");
    if (!me || !T[me]) {
      var worst = spec.direction === "bottom", L = worst ? byB.slice().reverse() : byB, k = Math.min(spec.top_n || 10, 30);
      var items = L.slice(0, k).map(function (t) { return { name: TEAMS[t.team] || t.team, team: t.team, v: +t.bw.toFixed(1), label: sg(t.bw) + " wins", sub: Math.round(t.bp) + " bench points a game" }; });
      return { verdict: "The <b>" + esc(items[0].name) + "</b> have the " + (worst ? "least" : "most") + " productive bench by our numbers, " + items[0].label + " added, then the " + esc(items[1].name) + " (" + items[1].label + ").",
        html: (await bars(items, { fmt: "num" }, false)) + note, source: "players.html" };
    }
    var t = T[me], tn = TEAMS[me] || me, rb = byB.indexOf(t) + 1, rs = byS.indexOf(t) + 1;
    var top = function (l) { return l.slice().sort(function (a, b) { return (b.WINS || 0) - (a.WINS || 0); }); };
    var bl = top(t.b), sl = top(t.s), shape = rb <= 8 && rs > 15 ? " Their bench ranks higher league-wide than their starters do." : rs <= 8 && rb > 22 ? " The starters carry them; the bench adds little." : rb <= 10 && rs <= 10 ? " Good on both ends of the rotation." : rb > 22 && rs > 22 ? " Weak in both groups." : "";
    var verdict = "The <b>" + esc(tn) + "</b>\u2019 bench ranks <b>" + ordinal(rb) + " of 30</b> by wins added (" + sg(t.bw) + "), and their starters rank " + ordinal(rs) + " (" + sg(t.sw) + ")."
      + shape + (sl.length ? " Starters (the five with the most starts): " + sl.map(function (r) { return esc(last(r.Player)); }).join(", ") + "."
        + (/\b(why|mid|bad|weak|struggl|starters)\b/i.test(String((extra && extra.question) || "")) ? (function () { var w = sl.slice().sort(function (x, y) { return (x.RATING || 0) - (y.RATING || 0); }).filter(function (r) { return r.RATING < 0; }).slice(0, 2); return w.length ? " Holding the starters back: " + w.map(function (r) { return esc(r.Player) + " (" + sg(+r.RATING) + " rating" + (r.GP < 0.75 * (r.G_S || r.GP) ? "" : "") + ")"; }).join(" and ") + ", below average on our ratings." : " Every starter rates above average; they rank lower because of fewer minutes or games."; })() : "") : "")
      + (await (async function () {   // the current five and opening night, from the play-by-play (Dec 27, the user)
          try {
            var SF = (await get("f/starters.json"))[me]; if (!SF || !SF.recent) return "";
            var ln = function (a) { return a.map(last).join(", "); }, same = SF.recent.slice().sort().join() === (SF.opening || []).slice().sort().join();
            var risers = SF.recent.filter(function (n) { var r = P.filter(function (x) { return fold(x.Player) === fold(n); })[0]; return r && r.G_S && r.GS * 2 < r.G_S; });
            return " Starting lately (" + SF.recent.map(function (n) { return esc(last(n)) + " " + SF.recent_starts[n] + " of " + SF.last_n; }).join(", ") + ")."
              + (same ? " The same five as opening night." : " Opening night: " + esc(ln(SF.opening)) + ".")
              + (risers.length ? " " + esc(risers.map(function (n) { return n; }).join(" and ")) + (risers.length > 1 ? " have" : " has") + " moved into the starting five lately, so the season split still counts him mostly as bench." : "");
          } catch (e) { return ""; }
        })())
      + (bl.length ? " Best off the bench: " + bl.slice(0, 2).map(function (r) { return esc(r.Player) + " (" + sg(+r.WINS) + ")"; }).join(", ") + "." : "");
    var row = function (r, role) { return [esc(r.Player), role, r.GS + " of " + r.G_S, (+r.MIN).toFixed(1), sg(+r.RATING), sg(+r.WINS)]; };
    var html = table(["Player", "Role", thru ? "Starts (through " + thru + ")" : "Starts", "Min", "Rating", "Wins added"], sl.map(function (r) { return row(r, "Starter"); }).concat(bl.map(function (r) { return row(r, "Bench"); })), true)
      + '<p class="ask-sub">Points a game: starters ' + Math.round(t.sp) + ", bench " + Math.round(t.bp) + ". Rating: points per 100 possessions he adds over an average player.</p>" + note;
    return { verdict: verdict, html: html, source: "players.html" };
  };
  FACT.picks = async function (man, spec, extra) {
    var me = (spec.teams || [])[0], tn = TEAMS[me] || me, PK = null;
    try { PK = await get("f/picks.json"); } catch (e) { PK = null; }
    if (!me || !PK) return { html: '<p class="ask-none">Name a team, like \u201cwhat picks do the Knicks have?\u201d</p>', source: "trade.html" };
    var L = (PK.picks[me] || []).slice().sort(function (a, b) { return a[2] - b[2] || a[3] - b[3]; }), pw = PK.pick_w;
    var F1 = L.filter(function (p) { return p[3] === 1; }), f = F1.length, sec = L.length - f;
    // where that stands (Dec 27, Muse: "we set for the future or nah" got counts and no answer)
    var cnt = Object.keys(PK.picks).map(function (t) { return (PK.picks[t] || []).filter(function (p) { return p[3] === 1; }).length; });
    var more = cnt.filter(function (c) { return c > f; }).length, nT = cnt.length;
    var stand = more === 0 ? " That\u2019s the most firsts in the league" + (cnt.filter(function (c) { return c === f; }).length > 1 ? " (tied)" : "") + ": set for the future, by picks."
      : more < 5 ? " That\u2019s " + ordinal(more + 1) + "-most in the league: well stocked for the future."
      : more >= nT - 5 ? " That\u2019s among the fewest in the league: thin on future picks."
      : " That\u2019s around the middle of the league (" + ordinal(more + 1) + " of " + nT + ").";
    var verdict = "The <b>" + esc(tn) + "</b> own " + f + " first-round pick" + (f === 1 ? "" : "s") + " and " + sec + " second" + (sec === 1 ? "" : "s") + " in the next seven drafts, counting picks they hold from other teams." + stand + " "
      + (f ? "The way teams have traded picks, their firsts are worth about " + money(F1.reduce(function (t, p) { return t + p[1] * pw; }, 0)) + " together in a trade: picks help close a gap, but rarely land a star on their own." : "They have no firsts to offer.");
    // one pick asked about ("what is the lakers 2028 first worth"): its trade price first (Dec 27)
    var q1 = String((extra && extra.question) || "").toLowerCase(), yr = (q1.match(/\b(20\d\d)\b/) || [])[1], rd = /\b(2nd|second)\b/.test(q1) ? 2 : /\b(1st|first)\b/.test(q1) ? 1 : 0;
    if (yr) {
      var hit = L.filter(function (p) { return String(p[2]) === yr && (!rd || p[3] === rd); });
      verdict = (hit.length ? hit.map(function (p) { return "Their <b>" + esc(p[0]) + "</b> is worth about " + money(p[1] * pw) + " in a trade, the way teams have paid for picks (" + money(p[1]) + " on our pick model)."; }).join(" ")
        : "The " + esc(tn) + " don\u2019t own a " + yr + (rd === 2 ? " second" : rd === 1 ? " first" : " pick") + ": it\u2019s been traded.") + " " + verdict;
    }
    var html = table(["Pick", "As teams trade them", "Our model"], L.map(function (p) { return [esc(p[0]), money(p[1] * pw), money(p[1])]; }), true)
      + '<p class="ask-sub">\u201cAs teams trade them\u201d: what real trades have paid for picks, about 10% of our pick model\u2019s value, as in the Trade machine. Protections and swaps are in each pick\u2019s name. Ask counts these when you name picks in a trade, like \u201cHart and a first for Herbert Jones\u201d.</p>';
    return { verdict: verdict, html: html + '<p class="ask-sub"><a href="trade.html?a=' + esc(me) + '">Add them to a deal in the Trade machine</a>.</p>', source: "trade.html?a=" + me };
  };
  // ---------- "is X untouchable?" (Dec 26, a blind test: "is kessler untouchable or would u move him for a proper wing";
  // the user: answer yes or no, show options, and let the options decide the answer) ----------
  FACT.untouchable = async function (man, spec, extra) {
    await tSpell();
    var con = await get("f/contracts.json"), rules = cbaRules(await get("f/cba.json"), con), n0 = (spec.players || [])[0];
    var P = con.filter(function (r) { return r.TEAM && fold(r.Player) === fold(n0 || ""); })[0];
    if (!P) return { html: '<p class="ask-none">No contract for ' + esc(n0 || "that player") + " in our data.</p>", source: "contracts.html" };
    var T = P.TEAM, tn = TEAMS[T] || T, w3 = function (g) { return g.reduce(function (t, r) { return t + (r.CORE_WINS_3 || 0); }, 0); };
    var mates = con.filter(function (r) { return r.TEAM === T; }).sort(function (a, b) { return (b.CORE_WINS_3 || 0) - (a.CORE_WINS_3 || 0); });
    var rk = mates.indexOf(P) + 1, mine = P.CORE_WINS_3 || 0, SD = await standing();
    var res = P.TRADE_VALUE_M == null ? { ideas: [] } : await tIdea(con, rules, [P], T, [], true);
    var opts = (res.ideas || []).slice(0, 4).map(function (x) {
      var out = x.give || [P], inW = w3(x.pkg), outW = w3(out);
      return { t: x.t, pkg: x.pkg, out: out, gain: inW - outW, inW: inW, outW: outW, val: tSum(x.pkg, "TRADE_VALUE_M") - tSum(out, "TRADE_VALUE_M") };
    });
    // a deal beats keeping him only if it adds wins without giving up value, and without stacking three players' wins for
    // one (their minutes don't add up: Wembanyama for three Grizzlies rookies "added" 1.4 wins and cost $189M of value)
    var TWu = await tWinsData();
    opts.forEach(function (o) { var w = tWins(TWu, T, o.t, o.out, o.pkg); o.now = w ? w[T] : null; });
    var better = opts.filter(function (o) { return o.gain >= 1 && o.val >= -T_EVEN && o.pkg.length <= o.out.length + 1 && !(o.now != null && o.now < 0); }).sort(function (a, b) { return b.gain - a.gain; });
    var who = esc(P.Player), core = "He\u2019s the " + esc(tn) + "\u2019 " + (rk === 1 ? "most valuable player" : ordinal(rk) + " most valuable player") + " over the next three seasons by our numbers (" + mine.toFixed(1) + " wins)" + (P.AGE < 25 ? ", and he\u2019s " + P.AGE : "") + ".";
    var verdict;
    var star = rk === 1 && (P.AGE < 27 || mine >= 20);
    if (star && !better.length) verdict = "<b>Yes, untouchable by our numbers.</b> " + core + " No deal we found brings back as much: the closest cost the " + esc(tn) + " value or wins.";
    else if (!opts.length) verdict = "<b>Not untouchable, just hard to move.</b> " + core + " We couldn\u2019t find a deal under the cap rules that another team would take, so keeping him is the only option right now.";
    else if (!better.length) verdict = "<b>Yes, for now.</b> " + core + " None of the deals we found for his salary bring back more wins over the next three seasons without costing value, so keeping him beats every option below.";
    else {
      var b = better[0];
      verdict = "<b>No, not untouchable.</b> " + core + " Our idea, from the numbers (not a rumor or a report): sending " + esc(tNames(b.out)) + " to the " + esc(TEAMS[b.t] || b.t) + " for " + esc(tNames(b.pkg)) + " would add about " + b.gain.toFixed(1) + " wins over the next three seasons (" + b.inW.toFixed(1) + " vs " + b.outW.toFixed(1) + ").";
    }
    var html = opts.length ? table(["Deal", "Wins, next 3 seasons", "Value"], opts.map(function (o) {
      return [esc(tNames(o.pkg)) + '<div class="ask-sub">from the ' + esc(TEAMS[o.t] || o.t) + (o.out.length > 1 ? ", adding " + esc(tNames(o.out.slice(1))) : "") + "</div>",
        o.inW.toFixed(1) + " vs " + o.outW.toFixed(1) + '<div class="ask-sub">' + (o.gain >= 1 ? "more" : o.gain <= -1 ? "fewer" : "about the same") + "</div>",
        money(o.val, true)];
    }), true) + '<p class="ask-sub">' + (better.length ? "" : "These are the best offers we found, and each is worse for the " + esc(tn) + " than keeping him. ") + 'Each deal works under the cap rules and gives the other team a reason (value, money or a rebuild), without its young core or best players. Wins: what the players project to add over the next three seasons. Value: what the ' + esc(tn) + " gain or give up in contract value. Our idea, not a report.</p>" : "";
    // picks offered for him (Muse, Dec 29: "would the Hawks trade Jalen Johnson for 3 first round picks?" never priced
    // the picks): an average team's picks, counted the Trade machine's two ways, against his trade value
    var qx = String((extra && extra.question) || ""), km = qx.match(/\b(?:for|offered|offers?|getting|get|giving|give)\b\s*/i);
    var want = km ? pickParts(qx.slice(km.index + km[0].length)) : [];
    if (want.length && P.TRADE_VALUE_M != null) { try {
      var PK = await get("f/picks.json"), all = [];
      Object.keys(PK.picks).forEach(function (t) { PK.picks[t].forEach(function (x) { all.push(x); }); });
      var med = function (r) { var v = all.filter(function (x) { return x[3] === r && !/: \w{3} 1-\d+$/.test(x[0]); }).map(function (x) { return x[1]; }).sort(function (a, b) { return a - b; }); return v.length ? v[Math.floor(v.length / 2)] : 0; };
      var model = 0, words = [];
      want.forEach(function (w) { model += w.n * med(w.round); words.push((w.n > 1 ? w.n + " " : "a ") + (w.round === 1 ? "first" : "second") + (w.n > 1 ? "s" : "")); });
      var traded = model * PK.pick_w, tv = P.TRADE_VALUE_M, said = words.join(" and ");
      var line = " <b>On the picks:</b> " + esc(said) + " from an average team " + (want.reduce(function (t, w) { return t + w.n; }, 0) > 1 ? "come" : "comes") + " to about " + money(traded) + " the way teams actually trade picks (the Trade machine\u2019s default), or " + money(model) + " by our pick model, which values the player each pick should become. " + esc(P.Player) + "\u2019s trade value is " + money(tv, true) + ". ";
      line += tv <= 0 ? "He\u2019s paid more than he\u2019s worth to a trade partner, so for the " + esc(tn) + " any picks back would be a win." : tv <= traded ? "So even counted as teams trade them, the picks cover him." : tv <= model ? "So the picks cover him only if you value them at their full projected worth, more than teams usually pay for picks." : "So the picks fall short either way: he\u2019s worth more than they\u2019re projected to become.";
      // picks carry no salary, so the team getting him has to fit his salary without sending any back (user, Dec 29):
      // cap room for all of it, or a trade exception that big (using one hard-caps them at the first apron)
      var CB = await get("f/cba.json"), sal = +P.SALARY_NOW_M || 0, fits = [];
      Object.keys(CB.pay).forEach(function (t) {
        if (t === T) return;
        var pay = CB.pay[t], ap = pay + ((CB.extra || {})[t] || 0);
        var byRoom = pay + sal <= CB.cap + 1e-6;
        var byTpe = (CB.tpe[t] || []).some(function (x) { return x[0] >= sal - 1e-6; }) && ap + sal <= CB.apron1 + 1e-6;
        if (byRoom || byTpe) fits.push(t);
      });
      line += !fits.length ? " <b>But picks alone can\u2019t work under the cap rules:</b> no team has the cap room or a trade exception to take his " + money(sal) + " salary without sending salary back, so a real offer would have to include players."
        : " Picks alone only work for a team that can take his " + money(sal) + " salary without sending any back (cap room or a trade exception): " + (fits.length <= 4 ? fits.map(function (t) { return "the " + esc(TEAMS[t] || t); }).join(", ") : fits.length + " teams") + ". Anyone else would have to add salary.";
      verdict += line;
    } catch (e) {} }
    return { verdict: verdict, html: html + '<p class="ask-sub"><a href="trade.html?a=' + esc(T) + '">Try your own in the Trade machine</a>.</p>', source: "trade.html?a=" + T };
  };
  // ---------- team needs (Dec 26: a Hawks fan asked "what are the Hawks' weaknesses" and "who should the Hawks get") ----------
  // each area: the team stat it's ranked on, and the player stat that fills it
  var NEEDS = [
    { k: "FG3_PCT", label: "3-point shooting", who: "shooters", p: "SKILL_CATCH_AND_SHOOT" },
    { k: "DEF_RATING", label: "defense", who: "defenders", p: "D_RATING" },
    { k: "OFF_RATING", label: "offense", who: "scorers", p: "O_RATING" },
    { k: "REB_PCT", label: "rebounding", who: "rebounders", p: "SKILL_OFFENSIVE_REBOUNDING" },
    { k: "OPP_PTS_PAINT", label: "protecting the paint", who: "rim protectors", p: "SKILL_RIM_PROTECTION" },
    { k: "TM_TOV_PCT", label: "taking care of the ball", who: "ball handlers", p: "SKILL_PICK_AND_ROLL" },
    { k: "FTA_RATE", label: "getting to the line", who: "slashers", p: "SKILL_DRIVES" }
  ];
  // a team's cap picture (Muse, Dec 26: "are we capped out or do we have room to do anything this summer")
  var capTeam = async function (man, spec) {
    var me = (spec.teams || [])[0], tn = TEAMS[me] || me;
    if (!me) return { html: '<p class="ask-none">Name a team, like \u201care the Lakers capped out?\u201d</p>', source: "trade.html" };
    var C = await get("f/cba.json"), con = await get("f/contracts.json");
    var pay = (C.pay[me] || 0) + (C.extra && C.extra[me] || 0), y0 = +man.season.slice(0, 4);
    var line = pay > C.apron2 ? ["over the second apron", "the strictest trade rules: they can\u2019t take back more salary than they send or combine salaries in a trade"]
      : pay > C.apron1 ? ["over the first apron", "they can\u2019t take back more salary than they send in a trade, or sign a player who was bought out"]
      : pay > C.tax ? ["over the luxury tax", "every dollar over costs them $1.50 or more in tax"]
      : pay > C.cap ? ["over the salary cap but under the tax", "they can trade and use exceptions, but have no cap room to sign free agents outright"]
      : ["under the salary cap", "they have room to sign or absorb players"];
    var verdict = "The <b>" + esc(tn) + "</b> are " + line[0] + ": a payroll of " + money(pay) + " this season, " + line[1] + "."
      + (C.hard && C.hard[me] ? " They\u2019re hard-capped at the " + esc(C.hard[me]) + " apron this season, so they can\u2019t go over it at all." : "");
    var mine = con.filter(function (r) { return r.TEAM === me && r.THROUGH; });
    var next = mine.filter(function (r) { return +String(r.THROUGH).slice(0, 4) > y0; });
    verdict += " For next season, " + next.length + " of their " + mine.length + " contracts are still on the books" + (next.length ? ", led by " + esc(next.slice().sort(function (a, b) { return b.SALARY_NOW_M - a.SALARY_NOW_M; }).slice(0, 3).map(function (r) { return r.Player + " (" + money(r.SALARY_NOW_M) + " now)"; }).join(", ")) : "") + ".";
    var rows = [["Payroll this season", money(pay)], ["Salary cap", money(C.cap)], ["Luxury tax line", money(C.tax)], ["First apron", money(C.apron1)], ["Second apron", money(C.apron2)]];
    var html = table(["", ""], rows.map(function (r) { return [esc(r[0]), r[1]]; }), true)
      + '<p class="ask-sub">Next season\u2019s exact cap and their future salaries aren\u2019t in Ask yet; each contract\u2019s season-by-season pay is on the <a href="/contracts.html">Contracts page</a> (hover Owed). Cap lines are this season\u2019s, as in the Trade machine.</p>';
    return { verdict: verdict, html: html, source: "contracts.html" };
  };
  // "why is our defense only 10th, what's dragging it down" (Muse Rockets #6, Dec 29): the parts of a team's defense,
  // each ranked, instead of the general strengths-and-weaknesses list
  var DEF_PARTS = [
    { k: "OPP_EFG_PCT", label: "opponents' shooting (effective FG%)" }, { k: "OPP_FG3_PCT", label: "opponents' three-point %" },
    { k: "OPP_SHOT_RIM_FG_PCT", label: "opponents' FG% at the rim" }, { k: "OPP_TOV_PCT", label: "forcing turnovers" },
    { k: "DREB_PCT", label: "defensive rebounding" }, { k: "OPP_FTA_RATE", label: "keeping opponents off the line" },
    { k: "OPP_PTS_FB", label: "fast-break points allowed" }, { k: "OPP_PTS_2ND_CHANCE", label: "second-chance points allowed" }];
  // opponents' three-point % is the least steady part of a defense: earned (few open looks) or the shots just missing?
  function threeLuck(r3, rw, of) {
    var hi3 = r3 <= 8, lo3 = r3 > of - 8;
    if (!hi3 && !lo3) return "";
    if (hi3) return rw <= 10 ? " The low opponent three-point % looks earned: they allow the " + ordinal(rw) + "-fewest wide-open shots."
      : rw > of - 10 ? " Some of the low opponent three-point % may be luck: they allow the " + ordinal(of + 1 - rw) + "-most wide-open shots, and shooting on open looks tends to even out."
      : " The low opponent three-point % is part defense, part shots missing: they're " + ordinal(rw) + " in fewest wide-open shots allowed.";
    return rw <= 10 ? " The high opponent three-point % looks like bad luck: they allow the " + ordinal(rw) + "-fewest wide-open shots, so it should come down."
      : rw > of - 10 ? " The high opponent three-point % is earned: they allow the " + ordinal(of + 1 - rw) + "-most wide-open shots." : "";
  }
  async function defenseParts(man, me, tn) {
    var have = DEF_PARTS.filter(function (n) { return man.team_columns[n.k]; }), cols = ["DEF_RATING"].concat(have.map(function (n) { return n.k; }));
    if (man.team_columns.OPP_SHOT_WIDE_OPEN_SHARE) cols.push("OPP_SHOT_WIDE_OPEN_SHARE");
    var rows = await teamRows(man, cols);
    var rk = function (k, lower) { var l = rows.filter(function (r) { return r.v[k] != null; }).sort(function (a, b) { return lower ? a.v[k] - b.v[k] : b.v[k] - a.v[k]; });
      var at = l.findIndex(function (r) { return r.team === me; }); return at < 0 ? null : { rank: at + 1, of: l.length, v: l[at].v[k] }; };
    var dr = rk("DEF_RATING", true);
    if (!dr) return null;
    var parts = have.map(function (n) { var inf = tinfo(man, n.k), r = rk(n.k, !!inf.lower_better); return r && Object.assign({ n: n, inf: inf }, r); }).filter(Boolean);
    var bad = parts.filter(function (a) { return a.rank > 15; }).sort(function (a, b) { return b.rank - a.rank; }).slice(0, 3);
    var good = parts.filter(function (a) { return a.rank <= 10; }).sort(function (a, b) { return a.rank - b.rank; }).slice(0, 3);
    var say = function (l) { return l.map(function (a) { return esc(a.n.label) + " (" + ordinal(a.rank) + ")"; }).join(", "); };
    var verdict = "The <b>" + esc(tn) + "</b> are " + ordinal(dr.rank) + " of " + dr.of + " in defensive rating (" + esc(fmt(dr.v, tinfo(man, "DEF_RATING"))) + ")."
      + (bad.length ? " Dragging it down: " + say(bad) + "." : " Nothing we track is below average.") + (good.length ? " Holding it up: " + say(good) + "." : "");
    // three-point defense is the least steady part: is it earned (few open looks) or the shots just missing?
    var f3 = parts.filter(function (a) { return a.n.k === "OPP_FG3_PCT"; })[0], wo = man.team_columns.OPP_SHOT_WIDE_OPEN_SHARE ? rk("OPP_SHOT_WIDE_OPEN_SHARE", true) : null;
    if (f3 && wo) verdict += threeLuck(f3.rank, wo.rank, wo.of);
    var html = table(["Part of the defense", "Rank", ""], parts.map(function (a) { return [esc(a.n.label), ordinal(a.rank) + " of " + a.of, esc(fmt(a.v, a.inf))]; }), true);
    return { verdict: verdict, html: html, source: TEAM_FILE(me) };
  }
  // Dec 30: careers (regular season). Totals since 2003-04 from saved season totals + this season's box scores (f/career.json);
  // all-time ranks from NBA.com's all-time leaders (its top 250), with each complete career's total brought up to date from ours.
  var CAR_STATS = [["PTS", "points"], ["REB", "rebounds"], ["AST", "assists"], ["STL", "steals"], ["BLK", "blocks"], ["FG3M", "threes made"],
    ["GP", "games"], ["FGM", "field goals made"], ["FTM", "free throws made"], ["TOV", "turnovers"]];
  var carWord = function (k) { var x = CAR_STATS.filter(function (c) { return c[0] === k; })[0]; return x ? x[1] : k; };
  var carStat = function (spec, q) {
    var k = String(spec.stat || "").toUpperCase().replace(/_PER36$|_PG$/, "");
    if ({ FG3M: 1, "3PM": 1 }[k]) return "FG3M";
    if (CAR_STATS.some(function (c) { return c[0] === k; })) return k;
    var m = [[/\brebound/i, "REB"], [/\bassist/i, "AST"], [/\bsteal/i, "STL"], [/\bblock/i, "BLK"], [/\bthree|3-?pointer|\b3s\b|3pm/i, "FG3M"], [/\bgames\b/i, "GP"], [/\bturnover/i, "TOV"], [/\bfree throw/i, "FTM"]];
    for (var i = 0; i < m.length; i++) if (m[i][0].test(q)) return m[i][1];
    return "PTS";
  };
  FACT.career = async function (man, spec, extra) {
    var q = String((extra && extra.question) || ""), C = await get("f/career.json");
    if (!C || !C.players) return { html: '<p class="ask-none">Career numbers aren\u2019t loaded yet.</p>', source: "players.html" };
    var col = {}; C.cols.forEach(function (c, i) { col[c] = i; });
    var byId = {}, byName = {};
    C.players.forEach(function (r) { byId[r[col.id]] = r; byName[fold(r[col.name])] = r; });
    var perGame = /\bper game\b|\bppg\b|\brpg\b|\bapg\b|\baverage|\ba game\b/i.test(q), st = carStat(spec, q), mode = perGame && st !== "GP" ? "PerGame" : "Totals";
    var big = function (x) { return Math.round(x).toLocaleString("en-US"); };
    var val = function (r, k) { var v = r[col[k]]; return mode === "PerGame" ? (r[col.GP] ? v / r[col.GP] : null) : v; };
    var show = function (v) { return mode === "PerGame" ? v.toFixed(1) : big(v); };
    // the all-time list with our up-to-date numbers for complete careers (active players' grid values are a few days old)
    var board = function (k) {
      var L = ((C.alltime || {})[mode] || {})[k];
      if (!L) return null;
      var m = {}; L.forEach(function (x) { m[x[0]] = { id: x[0], name: x[1], v: x[2], active: !!x[3] }; });
      C.players.forEach(function (r) {
        if (r[col.partial]) return;
        var v = val(r, k); if (v == null) return;
        if (m[r[col.id]]) { m[r[col.id]].v = v; m[r[col.id]].active = !!r[col.active]; }
        else if (mode === "Totals" && v > L[L.length - 1][2]) m[r[col.id]] = { id: r[col.id], name: r[col.name], v: v, active: !!r[col.active] };
      });
      var out = Object.keys(m).map(function (i) { return m[i]; }).sort(function (a, b) { return b.v - a.v; });
      return { list: out.slice(0, L.length), floor: L[L.length - 1][2], n: L.length };
    };
    var thru = C.through ? " Through " + esc(C.through.slice(5).replace("-", "/")) + "." : "";
    var foot = '<p class="ask-sub">Regular season. Career totals from our saved season totals since ' + esc(C.since) + " plus this season\u2019s box scores"
      + (C.alltime ? "; all-time ranks from " + esc(C.alltime_source || "NBA.com") + "\u2019s all-time leaders (top " + ((C.alltime.Totals || {}).PTS || []).length + ", as of " + esc(C.alltime_date || "") + "), with current players\u2019 totals brought up to date." : ". The all-time list isn\u2019t loaded yet, so no all-time ranks.")
      + (mode === "PerGame" ? " The per-game list has a games minimum." : "") + "</p>";
    var names = (spec.players || []).map(function (n) { return byName[fold(n)] || null; });
    if (names.length && names.every(function (x) { return !x; })) return { html: '<p class="ask-none">No career line for ' + esc(spec.players.join(", ")) + " in our data (it covers players since " + esc(C.since) + ").</p>", source: "players.html" };
    if (names.length) {
      var rows = names.filter(Boolean), r = rows[0], nm = r[col.name];
      var rankOf = function (k, who) {
        var b = board(k); if (!b) return null;
        var at = b.list.findIndex(function (x) { return x.id === who[col.id]; });
        return at >= 0 ? { rank: at + 1, n: b.n } : { rank: null, n: b.n };
      };
      if (rows.length > 1) {      // two or more players side by side
        var head = ["Career"].concat(rows.map(function (x) { return esc(x[col.name]); }));
        var body = CAR_STATS.filter(function (c) { return c[0] !== "FGM" && c[0] !== "FTM"; }).map(function (c) {
          return [esc(c[1].charAt(0).toUpperCase() + c[1].slice(1))].concat(rows.map(function (x) { var v = val(x, c[0]), rk = c[0] !== "GP" ? rankOf(c[0], x) : null;
            return (v == null ? "\u2013" : show(v)) + (rk && rk.rank ? '<div class="ask-sub">' + ordinal(rk.rank) + " all-time</div>" : ""); }));
        });
        var partialN = rows.filter(function (x) { return x[col.partial]; });
        return { verdict: rows.map(function (x) { return "<b>" + esc(x[col.name]) + "</b> " + show(val(x, st)) + " " + carWord(st) + (mode === "PerGame" ? " a game" : ""); }).join(", ") + " in their careers." + thru,
          html: table(head, body, true) + (partialN.length ? '<p class="ask-sub">' + partialN.map(function (x) { return esc(x[col.name]); }).join(", ") + " started before " + esc(C.since) + ", so those totals are only from " + esc(C.since) + " on.</p>" : "") + foot, source: "players.html" };
      }
      var rk = rankOf(st, r), part = !!r[col.partial], v = val(r, st);
      var verdict;
      if (part) {
        var b0 = board(st), g = b0 && b0.list.filter(function (x) { return x.id === r[col.id]; })[0];
        verdict = g ? "<b>" + esc(nm) + "</b> has " + show(g.v) + " career " + carWord(st) + (mode === "PerGame" ? " a game" : "") + ", " + ordinal(b0.list.indexOf(g) + 1) + " all-time (NBA.com\u2019s list)."
          : "<b>" + esc(nm) + "</b>\u2019s career started before " + esc(C.since) + ", before our season-by-season data, " + (b0 ? "and he isn\u2019t in NBA.com\u2019s all-time top " + b0.n + " in " + carWord(st) : "so we can\u2019t give his full career total yet") + ". From " + esc(C.since) + " on: " + show(v) + ".";
      } else {
        verdict = "<b>" + esc(nm) + "</b> has " + show(v) + " career " + carWord(st) + (mode === "PerGame" ? " a game" : "") + " in " + r[col.seasons] + (r[col.seasons] === 1 ? " season" : " seasons")
          + (rk ? (rk.rank ? ", " + ordinal(rk.rank) + " all-time." : (mode === "PerGame" ? ". He isn\u2019t on NBA.com\u2019s all-time per-game list (it has a games minimum)." : ", outside the all-time top " + rk.n + ".")) : ".") + thru;
      }
      var list = CAR_STATS.filter(function (c) { return c[0] !== "FGM" && c[0] !== "FTM"; }).map(function (c) {
        var tv = r[col[c[0]]], pg = r[col.GP] ? tv / r[col.GP] : null, kk = mode; mode = "Totals"; var rr = c[0] !== "GP" ? rankOf(c[0], r) : null; mode = kk;
        return [esc(c[1].charAt(0).toUpperCase() + c[1].slice(1)), part ? "\u2013" : big(tv), c[0] === "GP" || pg == null ? "" : pg.toFixed(1), rr && rr.rank && !part ? ordinal(rr.rank) : ""];
      });
      return { verdict: verdict, html: (part ? "" : table(["Career", "Total", "Per game", "All-time"], list, true)) + foot, source: "players.html",
        follow: [F("Who has the most career " + carWord(st) + "?", { chart: "fact", fact: "career", stat: st })] };
    }
    // no player: the all-time leaders
    var b = board(st);
    if (!b) {   // no NBA.com list yet: leaders since 2003-04 from ours, labeled
      var mine = C.players.filter(function (r) { return mode === "Totals" || r[col.GP] >= 400; }).map(function (r) { return { name: r[col.name], v: val(r, st), active: !!r[col.active], part: !!r[col.partial] }; })
        .sort(function (a, c) { return c.v - a.v; }).slice(0, Math.min(spec.top_n || 10, 25));
      return { verdict: "Most " + carWord(st) + (mode === "PerGame" ? " a game" : "") + " since " + esc(C.since) + " (NBA.com\u2019s all-time list isn\u2019t loaded yet)." + thru,
        html: table(["Player", mode === "PerGame" ? "Per game" : "Total"], mine.map(function (x) { return [esc(x.name) + (x.active ? ' <span class="ask-sub">active</span>' : "") + (x.part ? ' <span class="ask-sub">since ' + esc(C.since) + "</span>" : ""), show(x.v)]; }), true) + foot, source: "players.html" };
    }
    var top = b.list.slice(0, Math.min(spec.top_n || 10, 50));
    var act = b.list.filter(function (x) { return x.active; })[0];
    return { verdict: "All-time " + carWord(st) + (mode === "PerGame" ? " per game" : "") + " leaders: <b>" + esc(top[0].name) + "</b> is 1st with " + show(top[0].v) + "."
        + (act ? " Top active player: " + esc(act.name) + ", " + ordinal(b.list.indexOf(act) + 1) + " (" + show(act.v) + ")." : "") + thru,
      html: table(["", "Player", mode === "PerGame" ? "Per game" : "Total"], top.map(function (x, i) { return [String(i + 1), esc(x.name) + (x.active ? ' <span class="ask-sub">active</span>' : ""), show(x.v)]; }), true) + foot,
      source: "players.html", follow: [F("Where does LeBron James rank all-time in " + carWord(st) + "?", { chart: "fact", fact: "career", players: ["LeBron James"], stat: st })] };
  };
  // Dec 30: a team's play types ranked against the league (the Play Types page), or every team's best play.
  // Only plays that are at least PT_MIN of a team's plays can be its "best" (a 3%-of-plays post-up rank isn't who they are).
  var PT_TYPES = [["TRANSITION", "Transition"], ["ISOLATION", "Isolation"], ["PNR_HANDLER", "Pick-and-roll ball handler"],
    ["PNR_ROLL_MAN", "Pick-and-roll roll man"], ["POST_UP", "Post-ups"], ["SPOT_UP", "Spot-ups"], ["HANDOFF", "Handoffs"],
    ["CUT", "Cuts"], ["OFF_SCREEN", "Off screens"], ["PUTBACK", "Putbacks"]], PT_MIN = 0.05;
  // the best players of a calendar year (Dec 31, 2026: the "best players of 2026" card): pipeline/year_ranking.py blends
  // each player's two season ratings by his games in the year (Jan-Apr the end of one season, Oct-Dec the start of the next)
  FACT.year = async function (man, spec, extra) {
    var q = String((extra && extra.question) || ""), ym = q.match(/\b(20\d\d)\b/), yr = ym ? +ym[1] : 2026;
    if (yr !== 2026) return { html: '<p class="ask-none">Ask has the calendar-year ranking for 2026 only so far. For one season, ask like \u201cbest players in 2024-25\u201d.</p>', source: "players.html" };
    var Y = await get("f/year2026.json");
    if (!Y || !Y.players) return { html: '<p class="ask-none">The 2026 ranking isn\u2019t loaded yet.</p>', source: "players.html" };
    var col = {}; Y.cols.forEach(function (c, i) { col[c] = i; });
    var rows = Y.players.map(function (r) { var o = {}; Y.cols.forEach(function (c) { o[c] = r[col[c]]; }); return o; });
    var byName = {}; rows.forEach(function (r) { byName[fold(r.name)] = r; });
    var rt = function (v) { return v == null ? "\u2013" : (+v).toFixed(1); };
    var foot = '<p class="ask-sub">Calendar year ' + Y.year + ", games through " + esc(day(Y.through)) + ". Each player\u2019s " + esc(Y.seasons[0]) + " and " + esc(Y.seasons[1])
      + (Y.cols.indexOf("g_po") >= 0 ? " ratings and his " + Y.year + " playoffs" : " ratings") + " (points per 100 possessions he adds over an average player, from our model), weighted by his games in " + Y.year
      + ". Ranked: " + Y.min_games + "+ regular-season games" + (Y.min_mpg ? " and " + Y.min_mpg + "+ minutes a game" : "") + " (" + Y.ranked + " players)." + (Y.cols.indexOf("g_po") >= 0 ? " Each playoff game counts like a regular-season game, rated against how the whole playoff field held up (4+ games to be rated)." : " Playoffs left out.") + "</p>";
    var named = (spec.players || []).map(function (n) { return byName[fold(n)] || { missing: n }; });
    if (named.length) {
      var miss = named.filter(function (r) { return r.missing; }), got = named.filter(function (r) { return !r.missing; });
      if (!got.length) return { html: '<p class="ask-none">' + esc(miss.map(function (r) { return r.missing; }).join(", ")) + " didn\u2019t play enough in " + Y.year + " to be rated.</p>", source: "players.html" };
      var say = function (r) {
        var first = r.g_prev ? r.g_prev + " games in " + Y.seasons[0] + (r.r_prev != null ? " (rating " + rt(r.r_prev) + ")" : " (too few to be rated that season)") : "";
        var second = r.g_cur ? r.g_cur + " in " + Y.seasons[1] + (r.r_cur != null ? " (" + rt(r.r_cur) + ")" : " (too few to be rated)") : "";
        var third = r.g_po ? r.g_po + " in the " + Y.year + " playoffs" + (r.r_po != null ? " (" + rt(r.r_po) + ")" : " (too few to be rated)") : "";
        var parts = [first, second, third].filter(Boolean); parts = parts.length > 1 ? parts.slice(0, -1).join(", ") + " and " + parts[parts.length - 1] : parts.join("");
        if (r.rank) return "<b>" + esc(r.name) + "</b> ranks <b>" + ordinal(r.rank) + "</b> of " + Y.ranked + " in the " + Y.year + " calendar year, with a rating of " + rt(r.rating) + " over " + r.games + " games: " + parts + ".";
        var would = rows.filter(function (x) { return x.rank && x.rating > r.rating; }).length + 1;
        var rg = r.g_prev + r.g_cur;
        var why = rg < Y.min_games ? "played " + rg + " regular-season games in " + Y.year + ", under the " + Y.min_games + "-game minimum"
          : "played " + r.mpg + " minutes a game in " + Y.year + ", under the " + Y.min_mpg + "-minute minimum";
        return "<b>" + esc(r.name) + "</b> " + why + ", so he isn\u2019t ranked. His rating, " + rt(r.rating) + ", would put him about " + ordinal(would) + ". " + parts.charAt(0).toUpperCase() + parts.slice(1) + ".";
      };
      var verdict = got.map(say).join(" ") + (miss.length ? " " + esc(miss.map(function (r) { return r.missing; }).join(", ")) + " didn\u2019t play enough in " + Y.year + " to be rated." : "");
      var body = [];
      for (var i = 0; i < got.length; i++) { var r = got[i]; body.push([r.rank ? ordinal(r.rank) : "\u2013", await nameLink(r.name), esc(r.team || ""), rt(r.rating), String(r.games)]); }
      return { verdict: verdict, html: (got.length > 1 ? table(["Rank", "Player", "Team", "Rating", "Games"], body, true) : "") + foot, source: "players.html",
        follow: [F("Who were the best players of " + Y.year + "?", { chart: "fact", fact: "year", top_n: 20 }), F("Where did " + got[0].name + " rank in " + Y.seasons[0] + "?", { chart: "player_bar", stat: "OUR_RATING", season: Y.seasons[0], players: [got[0].name] }),
                 F("Where does " + got[0].name + " rank this season?", null)] };
    }
    var team = (spec.teams || [])[0], pool = rows.filter(function (r) { return r.rank && (!team || r.team === team); });
    if (!pool.length) return { html: '<p class="ask-none">No ranked players' + (team ? " on the " + esc(TEAMS[team] || team) : "") + " in " + Y.year + ".</p>", source: "players.html" };
    var n = Math.min(Math.max(spec.top_n || 20, 5), 50);
    if (spec.direction === "bottom") pool = pool.slice().reverse();
    var list = pool.slice(0, n), a = list[0], b = list[1], body2 = [];
    for (var j = 0; j < list.length; j++) { var x = list[j]; body2.push([ordinal(x.rank), await nameLink(x.name), esc(x.team || ""), rt(x.rating), String(x.games)]); }
    var verdict2 = (team ? "The <b>" + esc(TEAMS[team] || team) + "</b>\u2019 best player of " + Y.year + " was <b>" + esc(a.name) + "</b> (" + ordinal(a.rank) + " in the league)"
      : "In the " + Y.year + " calendar year (January to December), <b>" + esc(a.name) + "</b> was the best player by our ratings, at " + rt(a.rating) + (b ? ", then " + esc(b.name) + " at " + rt(b.rating) : "")) + ".";
    return { verdict: verdict2, html: '<p class="ask-sub">Ask where any player ranked, like \u201cwhere did Jalen Brunson rank in ' + Y.year + '?\u201d</p>' + table(["Rank", "Player", "Team", "Rating", "Games"], body2) + foot, source: "players.html",
      follow: [F("Meant the " + Y.seasons[0] + " season? Best players of " + Y.seasons[0], { chart: "player_bar", stat: "OUR_RATING", season: Y.seasons[0], top_n: 20 }), F("Who are the best players this season?", null), F("Who were the best players of " + Y.year + " on the Lakers?", { chart: "fact", fact: "year", teams: ["LAL"], top_n: 10 })] };
  };
  // market inefficiencies (pipeline/market.py -> f/market.json, Jan 1, 2027): what teams pay for vs what wins. First
  // entry: offense vs defense ("are defenders underpaid", "does defense get paid", "most underpaid defenders")
  FACT.market = async function (man, spec, extra) {
    var M = await get("f/market.json"), od = M && M.offense_defense;
    if (!od) return { html: '<p class="ask-none">The market numbers aren\u2019t loaded yet.</p>', source: "contracts.html" };
    var col = {}; od.cols.forEach(function (c, i) { col[c] = i; });
    var rows = od.defenders.map(function (r) { var o = {}; od.cols.forEach(function (c) { o[c] = r[col[c]]; }); return o; });
    var df = rows.filter(function (r) { return r.type === "defense-first"; }), pos = df.filter(function (r) { return r.value_m > 0; }).length;
    var team = (spec.teams || [])[0], money = function (v) { return (v < 0 ? "\u2212$" : "+$") + Math.abs(Math.round(v)) + "M"; };
    var G = od.groups || {}, g = function (t) { return G[t] ? (G[t].median_value_m >= 0 ? "+$" : "\u2212$") + Math.abs(G[t].median_value_m).toFixed(1) + "M" : "\u2013"; };
    var named = (spec.players || []).map(function (n) { return rows.filter(function (r) { return fold(r.name) === fold(n); })[0] || { missing: n }; });
    var verdict = "Yes, by our numbers: teams pay for scoring, not defense. Each point of our offense rating comes with about <b>$" + od.per_point_m.offense.toFixed(1)
      + "M</b> more salary; each point of defense, about <b>$" + od.per_point_m.defense.toFixed(1) + "M</b>. Salary tracks offense (correlation " + od.corr.offense.toFixed(2)
      + ") and barely tracks defense (" + od.corr.defense.toFixed(2) + "). So defense is where the bargains are: " + (od.top_underpaid != null ? od.top_underpaid : pos) + " of the " + od.top_d
      + " best defenders are worth more than they\u2019re paid. Players better at defense than offense are worth a median " + g("defense-first") + " more than they\u2019re owed, vs " + g("offense-first") + " for scorers.";
    var list = team ? rows.filter(function (r) { return r.team === team; }) : df;
    if (named.length) {
      var got = named.filter(function (r) { return !r.missing; });
      verdict = got.map(function (r) { return "<b>" + esc(r.name) + "</b> is No. " + r.d_rank + " of " + od.n + " on defense (" + (r.d_rating >= 0 ? "+" : "") + r.d_rating.toFixed(1)
        + "), paid $" + r.salary_m.toFixed(1) + "M this season, and worth " + money(r.value_m) + " vs what he\u2019s owed through " + esc(r.through) + "."; }).join(" ")
        + (named.length > got.length ? " " + esc(named.filter(function (r) { return r.missing; }).map(function (r) { return r.missing; }).join(", ")) + " isn\u2019t among the top " + od.top_d + " defenders (veterans, 15+ minutes)." : "");
      list = got;
    } else if (team) {
      var tn = TEAMS[team] || team, tp = esc(tn) + (/s$/.test(tn) ? "\u2019" : "\u2019s");
      verdict = list.length ? "The " + tp + " top-" + od.top_d + " defenders: " + list.map(function (r) { return esc(r.name) + " (" + money(r.value_m) + ")"; }).join(", ") + ". " + verdict.replace(/^Yes, by our numbers: /, "League-wide, ")
        : "The " + esc(TEAMS[team] || team) + " have no one among the top " + od.top_d + " defenders (veterans, 15+ minutes). " + verdict.replace(/^Yes, by our numbers: /, "League-wide, ");
    }
    var body = [];
    for (var i = 0; i < Math.min(list.length, 12); i++) { var r = list[i]; body.push([await nameLink(r.name), esc(r.team), (r.d_rating >= 0 ? "+" : "") + r.d_rating.toFixed(1) + " (No. " + r.d_rank + ")", "$" + r.salary_m.toFixed(1) + "M", esc(r.through), money(r.value_m)]); }
    var foot = '<p class="ask-sub">Per point: this season\u2019s salary vs our offense and defense ratings (points per 100 possessions over an average player), ' + od.n
      + " veterans (no rookie deals) with " + od.min_mpg + "+ minutes a game. Defense-first: defense rating " + od.gap + "+ above offense. Worth vs pay: what we expect his play to be worth over the rest of his contract minus what he\u2019s owed. Our model counts a point of defense like a point of offense, so \u201cunderpaid\u201d is by our model; the salary split stands on its own.</p>";
    return { verdict: verdict, html: (body.length ? '<p class="ask-sub">' + (named.length ? "" : team ? "" : "The best-value defensive specialists (top " + od.top_d + " on defense, better at defense than offense):") + "</p>" + table(["Player", "Team", "Defense", "Salary now", "Through", "Worth vs pay"], body) : "") + foot,
      source: "contracts.html",
      follow: [F("Who are the best defenders this season?", { chart: "player_bar", stat: "OUR_D_RATING", season: man.season, top_n: 15 }), F("Which contracts are the best value?", null), F("Who are the best point-of-attack defenders?", { chart: "player_bar", stat: "SKILL_POINT_OF_ATTACK", season: man.season, top_n: 10 })] };
  };
  FACT.playtypes = async function (man, spec, extra) {
    var q = String((extra && extra.question) || ""), def = /\bdefen[cs]e|\bdefensive|\bdefend|\ballow|\bstop\b|\bagainst\b/i.test(q) && !/\boffen[cs]e\b/i.test(q);
    var pre = def ? "OPP_PT_" : "PT_", keys = [];
    PT_TYPES.forEach(function (t) { keys.push(pre + t[0] + "_PPP"); if (!def) keys.push("PT_" + t[0] + "_POSS_PCT"); });    // no share of plays on defense
    if (keys.some(function (k) { return !(man.team_columns || {})[k]; }))
      return { html: '<p class="ask-none">Play-type numbers aren\u2019t loaded yet. See <a href="/play-types.html">Play types</a>.</p>', source: "play-types.html" };
    var rows = await teamRows(man, keys), rk = {};
    PT_TYPES.forEach(function (t) {
      var k = pre + t[0] + "_PPP", l = rows.filter(function (r) { return r.v[k] != null; });
      l.sort(function (a, b) { return def ? a.v[k] - b.v[k] : b.v[k] - a.v[k]; });
      l.forEach(function (r, i) { rk[r.team + "|" + t[0]] = { rank: i + 1, of: l.length }; });
    });
    var parts = function (team) {
      var r = rows.filter(function (x) { return x.team === team; })[0];
      return PT_TYPES.map(function (t) { var x = rk[team + "|" + t[0]] || {}; return { k: t[0], label: t[1], ppp: r.v[pre + t[0] + "_PPP"], share: def ? null : r.v["PT_" + t[0] + "_POSS_PCT"], rank: x.rank, of: x.of }; })
        .filter(function (a) { return a.ppp != null && a.rank; });
    };
    var pct = function (x) { return x == null ? "\u2013" : Math.round(x * 1000) / 10 + "%"; }, pp = function (x) { return x.toFixed(2); };
    var word = def ? "allowed" : "scored", side = def ? "defending" : "running";
    var foot = '<p class="ask-sub">NBA.com play-type tracking, this season. Points per play ' + word + "; rank of 30" + (def ? " (1st = fewest allowed)" : "") + ". "
      + (def ? "" : "Best and worst count only plays that are at least " + Math.round(PT_MIN * 100) + "% of the team\u2019s plays. ") + "Full view: <a href=\"/play-types.html\">Play types</a>.</p>";
    var me = (spec.teams || [])[0];
    if (me) {
      var tn = TEAMS[me] || me, all = parts(me);
      if (!all.length) return { html: '<p class="ask-none">No play-type numbers for the ' + esc(tn) + " yet.</p>", source: "play-types.html" };
      var main = all.filter(function (a) { return def || (a.share || 0) >= PT_MIN; }).sort(function (a, b) { return a.rank - b.rank; });
      var best = main[0], worst = main[main.length - 1], most = all.slice().sort(function (a, b) { return (b.share || 0) - (a.share || 0); })[0];
      var verdict = "The <b>" + esc(tn) + "</b>\u2019 best play " + (def ? "to defend" : "type") + " is <b>" + esc(best.label.toLowerCase()) + "</b>: " + pp(best.ppp) + " points per play " + word + ", "
        + ordinal(best.rank) + " of " + best.of + (def ? "." : " (" + pct(best.share) + " of their plays).")
        + (worst && worst !== best ? " Weakest: " + esc(worst.label.toLowerCase()) + ", " + ordinal(worst.rank) + " (" + pp(worst.ppp) + ")." : "")
        + (!def && most && most !== best ? " Their most common play is " + esc(most.label.toLowerCase()) + " (" + pct(most.share) + ")." : "");
      var html = table(def ? ["Play", "Pts/play allowed", "Rank"] : ["Play", "Share", "Pts/play", "Rank"], all.sort(function (a, b) { return a.rank - b.rank; }).map(function (a) {
        return def ? [esc(a.label), pp(a.ppp), ordinal(a.rank) + " of " + a.of]
          : [esc(a.label) + ((a.share || 0) < PT_MIN ? '<div class="ask-sub">under ' + Math.round(PT_MIN * 100) + "% of plays</div>" : ""), pct(a.share), pp(a.ppp), ordinal(a.rank) + " of " + a.of];
      }), true);
      return { verdict: verdict, html: html + foot, source: "play-types.html",
        follow: [F(def ? "What is the " + tn + "\u2019 best play type?" : "Which play types do the " + tn + " defend best?", null),
                 F("What is each team\u2019s best play type?", { chart: "fact", fact: "playtypes", intent: "rank" })] };
    }
    var list = rows.map(function (r) {
      var m = parts(r.team).filter(function (a) { return def || (a.share || 0) >= PT_MIN; }).sort(function (a, b) { return a.rank - b.rank || (b.share || 0) - (a.share || 0); });
      return m.length ? { team: r.team, b: m[0] } : null;
    }).filter(Boolean).sort(function (a, b) { return a.b.rank - b.b.rank || (def ? a.b.ppp - b.b.ppp : b.b.ppp - a.b.ppp); });
    var firsts = list.filter(function (x) { return x.b.rank === 1; });
    var verdict2 = "Every team\u2019s best play type " + (def ? "to defend " : "") + "by league rank. " + (firsts.length ? firsts.length + (firsts.length === 1 ? " team leads" : " teams lead") + " the league in theirs: "
      + firsts.map(function (x) { return esc(TEAMS[x.team] || x.team) + " (" + esc(x.b.label.toLowerCase()) + ")"; }).join(", ") + "." : "");
    var html2 = table(["Team", "Best play", "Pts/play", "Rank"], list.map(function (x) {
      var tq = def ? "Which play types do the " + (TEAMS[x.team] || x.team) + " defend best?" : "What is the " + (TEAMS[x.team] || x.team) + "\u2019 best play type?";
      var ts = JSON.stringify(Object.assign({}, BLANK, { chart: "fact", fact: "playtypes", teams: [x.team], intent: "lookup" }));
      return ['<button type="button" class="ask-tlink" data-ask="' + esc(tq) + '" data-spec="' + esc(ts) + '">' + esc(TEAMS[x.team] || x.team) + "</button>", esc(x.b.label) + (def ? "" : '<div class="ask-sub">' + pct(x.b.share) + " of plays</div>"), pp(x.b.ppp), ordinal(x.b.rank)];
    }), true);
    return { verdict: verdict2, html: '<p class="ask-sub">Tap a team for all 10 of its play types.</p>' + html2 + foot, source: "play-types.html",
      follow: [F("Which teams score best in transition?", null), F("Which teams defend isolation best?", null)] };
  };
  FACT.needs = async function (man, spec, extra) {
    if (!(spec.teams || []).length && (spec.players || []).length) return FACT.untouchable(man, spec);
    var me = (spec.teams || [])[0], tn = TEAMS[me] || me;
    if (!me) return { html: '<p class="ask-none">Name a team, like \u201cwhat are the Hawks\u2019 weaknesses?\u201d</p>', source: "standings.html" };
    var q = String((extra && extra.question) || "");
    if (spec.intent !== "suggest" && /\bdefen[cs]e|\bdefensive|\bdefending\b/i.test(q) && !/\boffen[cs]e\b/i.test(q)) { var dp = await defenseParts(man, me, tn); if (dp) return dp; }
    var rows = await teamRows(man, NEEDS.map(function (n) { return n.k; }));
    var areas = NEEDS.map(function (n) {
      var inf = tinfo(man, n.k), l = rows.filter(function (r) { return r.v[n.k] != null; });
      l.sort(function (a, b) { return inf.lower_better ? a.v[n.k] - b.v[n.k] : b.v[n.k] - a.v[n.k]; });
      var at = l.findIndex(function (r) { return r.team === me; });
      return { n: n, inf: inf, rank: at + 1, of: l.length, v: at >= 0 ? l[at].v[n.k] : null };
    }).filter(function (a) { return a.rank > 0; }).sort(function (a, b) { return b.rank - a.rank; });
    if (!areas.length) return { html: '<p class="ask-none">No team stats for the ' + esc(tn) + " yet.</p>", source: "standings.html" };
    var weak = areas.filter(function (a) { return a.rank > a.of / 2; }).slice(0, 3), strong = areas.slice().reverse().filter(function (a) { return a.rank <= 10; }).slice(0, 3);
    var say = function (l) { return l.map(function (a) { return esc(a.n.label) + " (" + ordinal(a.rank) + ")"; }).join(", "); };
    var verdict = weak.length ? "By our numbers, the <b>" + esc(tn) + "</b>\u2019 biggest weakness is " + esc(weak[0].n.label) + ", " + ordinal(weak[0].rank) + " of " + weak[0].of + "."
        + (weak.length > 1 ? " Also below average: " + say(weak.slice(1)) + "." : "") + (strong.length ? " Strengths: " + say(strong) + "." : "")
      : "The <b>" + esc(tn) + "</b> are average or better at everything we track. Strengths: " + say(strong) + ".";
    var html = table(["Area", "Rank", ""], areas.map(function (a) { return [esc(a.n.label), ordinal(a.rank) + " of " + a.of, esc(fmt(a.inf.fmt === "pct100" && Math.abs(a.v) < 1 ? a.v * 100 : a.v, a.inf)) + '<div class="ask-sub">' + esc(a.inf.label) + "</div>"]; }), true);
    if (spec.intent !== "suggest" || !weak.length) {
      return { verdict: verdict, html: html, source: TEAM_FILE(me),
        follow: [F("Who should the " + tn + " get?", { chart: "fact", fact: "needs", teams: [me], intent: "suggest" })] };
    }
    // targets: the best at the weakest area (that has players for it), each with a deal the cap rules allow
    await tSpell();
    var con = await get("f/contracts.json"), rules = cbaRules(await get("f/cba.json"), con), need = (weak.filter(function (a) { return a.n.k !== "FTA_RATE"; })[0] || weak[0]).n;   // free throws alone aren't a trade need
    var pr = {}; (await get("f/players.json")).forEach(function (r) { pr[fold(r.Player)] = r; });
    var sk = {};
    if (/^SKILL_/.test(need.p)) {
      var got = await Promise.all([get("p/cur/_rows.json"), get("p/cur/" + need.p + ".json"), get("p/cur/GP.json")]);
      got[0].forEach(function (r, i) { if (got[1][i] != null && got[2][i] >= 10) sk[fold(r[2])] = got[1][i]; });
    } else Object.keys(pr).forEach(function (k) { if (pr[k].GP >= 10) sk[k] = pr[k][need.p]; });
    var byT = {}; con.forEach(function (r) { if (r.TEAM && r.TRADE_VALUE_M != null) (byT[r.TEAM] = byT[r.TEAM] || []).push(r); });
    // each team's core: its three best by wins over the next three seasons (an injured star has no rating, so not by rating)
    var top2 = function (t) { return (byT[t] || []).filter(function (r) { return r.CORE_WINS_3 != null; }).sort(function (a, b) { return b.CORE_WINS_3 - a.CORE_WINS_3; }).slice(0, 3).map(function (r) { return fold(r.Player); }); };
    var keepMine = top2(me), mine = (byT[me] || []).filter(function (r) { return keepMine.indexOf(fold(r.Player)) < 0; });
    var cand = con.filter(function (r) { var f = fold(r.Player); return r.TEAM && r.TEAM !== me && r.TRADE_VALUE_M != null && sk[f] != null && pr[f] && !(r.AGE != null && r.AGE < 25) && top2(r.TEAM).indexOf(f) < 0; })
      .sort(function (a, b) { return sk[fold(b.Player)] - sk[fold(a.Player)]; }).slice(0, 25);
    // the other team needs a reason (user, Dec 26: "why would the Heat trade Klay, or the Magic trade Tristan da Silva?"):
    // it saves money over the tax, or it's rebuilding and gets younger, or it clearly wins the trade on value
    var C = await get("f/cba.json"), stand = await get("f/standings.json"), wp = {}, SD2 = await standing();
    stand.forEach(function (x) { wp[x.TEAM] = x.W / Math.max(1, x.W + x.L); });
    var order = Object.keys(wp).sort(function (a, b) { return wp[a] - wp[b]; });
    var motive = function (t, tg, pkg, gap) {
      var nm = TEAMS[t] || t, pay = (C.pay[t] || 0) + (C.extra && C.extra[t] || 0), saves = tg.SALARY_NOW_M - tSum(pkg, "SALARY_NOW_M");
      if (pay > C.tax && saves >= 2 && gap >= -T_EVEN && !SD2.contend(t)) return "The " + nm + " are over the tax and save " + money(saves) + " this season.";
      var young = pkg.every(function (r) { return r.AGE != null && tg.AGE != null && r.AGE <= tg.AGE - 3; });
      if (order.indexOf(t) >= 0 && order.indexOf(t) < 10 && tg.AGE >= 28 && young && gap >= 0) return "The " + nm + " are " + stand.filter(function (x) { return x.TEAM === t; }).map(function (x) { return x.W + "\u2013" + x.L; })[0] + " and get younger for a " + Math.floor(tg.AGE) + "-year-old.";
      if (gap >= T_EVEN) return "The " + nm + " win it by " + money(gap) + " of value.";
      return null;
    };
    var deals = [];
    for (var c = 0; c < cand.length && deals.length < 5; c++) {
      var tg = cand[c], best = null, n = mine.length;
      var tryIt = function (pkg) {
        var gap = tSum(pkg, "TRADE_VALUE_M") - tg.TRADE_VALUE_M;     // what the other team gains
        if (gap < -T_EVEN || gap > 3 * T_EVEN) return;                // about even or ahead for them, but no big overpay by us
        if (rules(me, pkg, [tg]).length || rules(tg.TEAM, [tg], pkg).length) return;
        var why = motive(tg.TEAM, tg, pkg, gap); if (!why) return;
        var score = Math.abs(gap) + 3 * (pkg.length - 1);
        if (!best || score < best.score) best = { pkg: pkg, score: score, gap: gap, why: why };
      };
      for (var i = 0; i < n; i++) { tryIt([mine[i]]); for (var j = i + 1; j < n; j++) tryIt([mine[i], mine[j]]); }
      if (best) deals.push({ tg: tg, pkg: best.pkg, gap: best.gap, why: best.why });
    }
    if (!deals.length) return { verdict: verdict + " We couldn\u2019t find " + esc(need.who) + " the cap rules let them trade for, without giving up their three best players, in a deal the other team has a reason to make.", html: html, source: TEAM_FILE(me) };
    var d0 = deals[0];
    verdict += "<br><br><b>Our idea, from the numbers</b> (not a rumor or a report): for " + esc(need.label) + ", the " + esc(tn) + " send " + esc(tNames(d0.pkg)) + " to the " + esc(TEAMS[d0.tg.TEAM] || d0.tg.TEAM) + " for " + esc(d0.tg.Player)
      + ". Why they\u2019d do it: " + esc(d0.why) + " It works under the cap rules.";
    html = table(["Target", "They\u2019d send", "Why the other team would"], deals.map(function (d) {
      return [esc(d.tg.Player) + '<div class="ask-sub">' + esc(TEAMS[d.tg.TEAM] || d.tg.TEAM) + " \u00b7 " + money(d.tg.SALARY_NOW_M) + "</div>", esc(tNames(d.pkg)) + '<div class="ask-sub"><a href="' + esc(tLink(me, d.tg.TEAM, d.pkg, [d.tg])) + '">Open in the Trade machine</a></div>', esc(d.why)]; }), true)
      + '<p class="ask-sub">The best ' + esc(need.who) + " we found that the " + esc(tn) + " can trade for without giving up their three best players, where the other team has a reason: it saves money over the tax, it\u2019s rebuilding and gets younger, or it clearly wins on value. Leaves out each team\u2019s young core and its three best players. Disagree? Ask about a trade, like \u201c" + esc(tNames(d0.pkg)) + " for " + esc(d0.tg.Player) + "\u201d.</p>"
      + '<details class="ask-sub"><summary>All their areas</summary>' + html + "</details><p class=\"ask-sub\">" + esc(T_FOOT) + "</p>";
    return { verdict: verdict, html: html, source: "trade.html" };
  };
  // ---------- run it back or blow it up (Dec 27, from the Muse blind test) ----------
  // this season (record, playoff and title odds), the next three (wins the roster projects, age of its best three) and
  // money (payroll vs the tax): "our take, from the numbers", never a report of what a team will do
  FACT.direction = async function (man, spec) {
    var me = (spec.teams || [])[0], tn = TEAMS[me] || me;
    if (!me) return { html: '<p class="ask-none">Name a team, like \u201cshould the Kings run it back or blow it up?\u201d</p>', source: "standings.html" };
    var st = (await get("f/standings.json")), con = await get("f/contracts.json"), C = await get("f/cba.json");
    var row = st.filter(function (x) { return x.TEAM === me; })[0];
    if (!row) return { html: '<p class="ask-none">No standings for the ' + esc(tn) + " yet.</p>", source: "standings.html" };
    var fut = {}; con.forEach(function (r) { if (r.TEAM && r.CORE_WINS_3 != null) fut[r.TEAM] = (fut[r.TEAM] || 0) + r.CORE_WINS_3; });
    var order = Object.keys(fut).sort(function (a, b) { return fut[b] - fut[a]; }), frank = order.indexOf(me) + 1;
    var core = con.filter(function (r) { return r.TEAM === me && r.CORE_WINS_3 != null; }).sort(function (a, b) { return b.CORE_WINS_3 - a.CORE_WINS_3; }).slice(0, 3);
    var age = core.length ? core.reduce(function (t, r) { return t + (r.AGE || 27); }, 0) / core.length : 27;
    var pay = (C.pay[me] || 0) + (C.extra && C.extra[me] || 0), taxGap = pay - C.tax;
    var po = row.PLAYOFFS || 0, title = row.TITLE || 0, pct = function (x) { return x >= 0.995 ? "99%+" : x < 0.01 ? "under 1%" : Math.round(x * 100) + "%"; };
    var nm = function (l) { var x = l.map(function (r) { return esc(r.Player) + " (" + r.AGE + ")"; }); return x.length > 2 ? x.slice(0, -1).join(", ") + " and " + x[x.length - 1] : x.join(" and "); };
    var young = core.filter(function (r) { return r.AGE != null && r.AGE <= 24; }), vets = core.filter(function (r) { return r.AGE != null && r.AGE >= 28; });
    var call, why;
    if (title >= 0.08) { call = "Run it back."; why = "They\u2019re a real contender now."; }
    else if (po >= 0.5 && frank <= 15) { call = "Run it back, and add to it."; why = "They\u2019re a playoff team with a core that holds up over the next three seasons, so the move is adding to it, not starting over."; }
    else if (po >= 0.5) { call = "Run it back this season, then retool."; why = "They should make the playoffs, but the roster projects to fade over the next three seasons, so this core\u2019s window is short."; }
    else if (frank <= 12) { call = "Neither: keep building."; why = "They\u2019re losing now, but the roster projects well over the next three seasons. Blowing it up would throw that away."; }
    else if (po < 0.2 && frank >= 18) { call = "Blow it up."; why = "They\u2019re unlikely to make the playoffs and the roster projects among the weaker ones over the next three seasons."
        + (vets.length ? " Trade " + nm(vets) + " for young players and picks" : " Trade veterans for young players and picks") + (young.length ? ", and build around " + nm(young) + "." : "."); }
    else { call = "Retool, don\u2019t blow it up."; why = "They\u2019re a long shot for the playoffs, but not hopeless, and the roster projects around the middle over the next three seasons."
        + (young.length ? " Keep " + nm(young) + " and change the pieces around them." : " Change pieces around the core rather than starting over."); }
    var names = core.map(function (r) { return esc(r.Player) + " (" + (r.AGE != null ? r.AGE : "?") + ")"; }).join(", ");
    var verdict = "<b>" + call + "</b> " + why + " Our take, from the numbers (not a rumor or a report)."
      + "<br><br>Now: the " + esc(tn) + " are " + row.W + "\u2013" + row.L + ", projected for " + Math.round(row.PROJ_W) + " wins, with playoff odds of " + pct(po) + " and title odds of " + pct(title) + "."
      + " Next three seasons: their roster ranks " + ordinal(frank) + " of " + order.length + " in projected wins" + (core.length ? ", led by " + names : "") + "."
      + " Money: " + (taxGap > 0 ? money(taxGap) + " over the luxury tax" : money(-taxGap) + " under the luxury tax") + ".";
    var html = kv([["Record", row.W + "\u2013" + row.L], ["Projected wins", String(Math.round(row.PROJ_W))], ["Playoff chance", pct(po)], ["Title chance", pct(title)],
      ["Next 3 seasons, projected wins", ordinal(frank) + " of " + order.length], ["Best three, avg age", core.length ? age.toFixed(1) : "\u2014"],
      ["Payroll vs tax", taxGap > 0 ? "+" + money(taxGap) : money(taxGap)]])
      + '<p class="ask-sub">Next three seasons: wins each player under contract projects to add (aging, growth and minutes included), summed per team. Playoff and title chances from 10,000 simulations of the rest of the season.</p>';
    return { verdict: verdict, html: html, source: TEAM_FILE(me),
      follow: [F("Who should the " + tn + " get?", { chart: "fact", fact: "needs", teams: [me], intent: "suggest" }), F("What are the " + tn + "\u2019s weaknesses?", { chart: "fact", fact: "needs", teams: [me], intent: "yes_no" })] };
  };
  FACT.awards = async function (man, spec, extra) {
    var a = await get("f/awards.json"), race = (a.races || {})[spec.award] || [];
    var list = pick(race, "player", spec);
    if (!(spec.players || []).length) list = list.slice(0, Math.min(spec.top_n || 10, 15));
    var items = [];
    for (var i = 0; i < list.length; i++) items.push({ name: list[i].player, team: list[i].team, link: await nameLink(list[i].player), v: list[i].chance, label: pct(list[i].chance) });
    var note = (spec.players || []).length && !list.length ? '<p class="ask-sub">' + esc(spec.players.join(", ")) + " isn’t among the contenders we track for " + esc(spec.award) + ".</p>" : "";
    var verdict = items.length === 1 ? "Our voter model gives <b>" + esc(items[0].name) + "</b>" + (TEAMS[items[0].team] ? " (" + esc(TEAMS[items[0].team]) + ")" : "") + " " + esc(items[0].label) + " to win " + esc(spec.award) + "."
      : items.length ? "Our voter model has <b>" + esc(items[0].name) + "</b> as the " + esc(spec.award) + " favorite at " + esc(items[0].label) + (items[1] ? ", then " + esc(items[1].name) + " at " + esc(items[1].label) : "") + "." : "";
    // the favorite, asked why (Dec 27, Muse: "cam spencer 84% sixth man?? why yall rate him that high" got the 84% again):
    // him beside the nearest challenger, on what the race is decided by
    var q0a = String((extra && extra.question) || "");
    if ((spec.players || []).length === 1 && items.length === 1 && race.length > 1 && fold(race[0].player) === fold(items[0].name) && !/coach/i.test(spec.award)
        && /\b(why|how come|so high|that high|so good|rate him|rated|explain|what makes)\b/i.test(q0a)) {
      var g2 = await awardGap(spec.award, race[0], race[1], a.date, "why");
      if (g2) {
        var why2 = String(g2.verdict || "").replace(/\s*[^.]*\u2019s chance: [^%]*%[^%]*%\./, "");   // "Mainly because <b>X</b> is ahead on ..." without the odds again
        var stx = "";
        if (/sixth/i.test(spec.award)) {
          var pr = (await get("f/players.json")).filter(function (x) { return fold(x.Player) === fold(items[0].name); })[0];
          var thr2 = pr ? await brefThrough(pr.TEAM, await get("f/players.json")) : "";
          if (pr && pr.GS != null && pr.G_S) stx = " He\u2019s started " + pr.GS + " of his " + pr.G_S + " games with the team" + (thr2 ? " through " + thr2 : "") + "; voters favor a true reserve, so starts count against him, and past half he\u2019d no longer qualify.";
          try {   // the trend (Dec 27): 9 of the last 10 as a starter puts his eligibility at risk
            var SF2 = (await get("f/starters.json"))[items[0].team], k2 = SF2 && SF2.recent_starts ? (SF2.recent_starts[items[0].name] || 0) : 0;
            if (SF2 && k2 * 2 > SF2.last_n) stx += " He\u2019s started " + k2 + " of the last " + SF2.last_n + ". Our odds count the chance he ends up starting half his games and no longer qualifies, from how often he starts when a regular starter is out and how often that starter misses games.";
          } catch (e) {}
        }
        var pr2 = (await get("f/players.json")).filter(function (x) { return fold(x.Player) === fold(items[0].name); })[0];
        var box2 = pr2 && pr2.PTS != null ? " He\u2019s " + ordinal(pr2.RANK) + " of " + (await get("f/players.json")).length + " on our player ratings, with " + (+pr2.PTS).toFixed(1) + " points, " + (+pr2.REB).toFixed(1) + " rebounds and " + (+pr2.AST).toFixed(1) + " assists a game" + (pr2.TS_PCT ? " on " + pct(pr2.TS_PCT) + " true shooting" : "") + "." : "";
        return { verdict: "<b>" + esc(items[0].name) + "</b> is the favorite at " + esc(items[0].label) + ", " + (race[1].chance * 5 < race[0].chance ? "far " : "") + "ahead of " + esc(race[1].player) + " (" + esc(pct(race[1].chance)) + "). " + why2 + box2 + stx,
          html: String(g2.html || "").replace(/these are the gaps between him and the favorite/, "these are the gaps between the favorite and the next contender"), source: g2.source || "index.html" };
      }
    }
    // one player who isn't leading ("what would it take for Luka to win MVP"): him beside the leader, on what the race
    // is decided by. Facts only, no forecast: the gap in odds, the "deserves it" rank, team, rating and box line.
    if ((spec.players || []).length === 1 && items.length === 1 && race.length && fold(race[0].player) !== fold(items[0].name) && !/coach/i.test(spec.award)) {
      var gap = await awardGap(spec.award, race[0], list[0], a.date, intentOf(spec, (extra || {}).question));
      if (gap) return gap;
    }
    // the favorite himself ("what would it take for Wembanyama to win MVP"): how he loses in the simulated seasons
    if ((spec.players || []).length === 1 && items.length === 1 && race.length && fold(race[0].player) === fold(items[0].name)) {
      var fv = await favoritePath(spec.award, race, a.date);
      if (fv) return fv;
    }
    // asked about someone we don't track: say so, then show the race instead of an empty list
    if (note && race.length) {
      var top5 = [];
      for (var q = 0; q < Math.min(5, race.length); q++) top5.push({ name: race[q].player, team: race[q].team, link: await nameLink(race[q].player), v: race[q].chance, label: pct(race[q].chance) });
      return { verdict: esc(spec.players.join(", ")) + " isn\u2019t among the " + esc(spec.award) + " contenders our model tracks, so his chance is near zero. <b>" + esc(top5[0].name) + "</b> leads at " + esc(top5[0].label) + ".",
        html: '<p class="ask-sub">The ' + esc(spec.award) + " race today, top five.</p>" + (await bars(top5, { fmt: "num" }, false)), source: "index.html", asof: a.date };
    }
    return { verdict: verdict, html: note + (await bars(items, { fmt: "num" }, false)), source: "index.html", asof: a.date };
  };
  async function awardGap(award, top, me, asof, intent) {
    var P = await get("f/players.json"), S = await get("f/standings.json"), D = {};
    try { D = (await get("f/deserving.json"))[award.replace(/ \(.*\)$/, "")] || {}; } catch (e) {}
    var row = function (n) { return P.filter(function (x) { return fold(x.Player) === fold(n); })[0] || null; };
    var team = function (t) { return S.filter(function (x) { return x.TEAM === t; })[0] || null; };
    var dz = function (n) { var r = (D.rows || []).filter(function (x) { return fold(x.name) === fold(n); })[0]; return r ? r.rank : null; };
    var pl = [top, me].map(function (x) { return { n: x.player, t: x.team, c: x.chance, r: row(x.player), s: team(x.team), d: dz(x.player) }; });
    try { var BIO = await get("f/bio.json"); pl.forEach(function (p) { var b = BIO.filter(function (x) { return fold(x.player) === fold(p.n); })[0]; if (b) p.n = b.player; }); } catch (e) {}
    var A = pl[0], B = pl[1], nmA = last(A.n), nmB = last(B.n);
    var head = '<div class="ab-cmp"><span></span><b>' + esc(nmB) + "</b><b>" + esc(nmA) + "</b></div>";
    var line = function (lab, f) { var x = f(B), y = f(A); return x == null && y == null ? "" : '<div class="ab-cmp"><span>' + esc(lab) + "</span><span>" + (x == null ? "–" : x) + "</span><span>" + (y == null ? "–" : y) + "</span></div>"; };
    var rec = function (p) { return p.s ? esc(p.s.W + "–" + p.s.L) + ' <span class="ask-dim">(' + esc(Math.round(p.s.PROJ_W)) + " proj. wins)</span>" : null; };
    var html = '<div class="acard">' + head +
      line("Chance to win", function (p) { return esc(pct(p.c)); }) +
      line("Deserves it, our ranking", function (p) { return p.d ? esc(ordinal(p.d)) : null; }) +
      line("Team record", rec) +
      line("Our rating", function (p) { return p.r ? esc(p.r.RATING.toFixed(1)) : null; }) +
      line("Offense / defense", function (p) { return p.r && p.r.O_RATING != null ? esc(p.r.O_RATING.toFixed(1) + " / " + p.r.D_RATING.toFixed(1)) : null; }) +
      line("Per game", function (p) { return p.r && p.r.PTS != null ? esc(p.r.PTS.toFixed(1) + " / " + p.r.REB.toFixed(1) + " / " + p.r.AST.toFixed(1)) : null; }) +
      line("True shooting", function (p) { return p.r && p.r.TS_PCT != null ? esc(pct(p.r.TS_PCT)) : null; }) +
      line("Games played", function (p) { return p.r && p.r.GP != null ? esc(p.r.GP) : null; }) + "</div>";
    // the biggest gaps, in words: where the leader is clearly ahead
    var gaps = [];
    if (A.s && B.s && A.s.PROJ_W - B.s.PROJ_W >= 4) gaps.push("team wins (" + Math.round(A.s.PROJ_W) + " projected to " + Math.round(B.s.PROJ_W) + ")");
    var f1 = function (v) { return (v > 0 ? "+" : "") + v.toFixed(1); }, defOnly = /defens/i.test(award);
    if (A.r && B.r && A.r.D_RATING != null && A.r.D_RATING - B.r.D_RATING >= 1) gaps.push("defense (" + f1(A.r.D_RATING) + " to " + f1(B.r.D_RATING) + " in our rating)");
    if (!defOnly && A.r && B.r && A.r.O_RATING != null && A.r.O_RATING - B.r.O_RATING >= 1) gaps.push("offense (" + f1(A.r.O_RATING) + " to " + f1(B.r.O_RATING) + ")");
    if (A.r && B.r && A.r.GP - B.r.GP >= 4) gaps.push("games played (" + A.r.GP + " to " + B.r.GP + ")");
    // the chance first, then why he isn't the favorite, then what it would take (Dec 24, the user's dad: "why would Luka
    // not get the MVP?" got only the what-it-would-take)
    var edges = [];
    if (A.r && B.r && B.r.O_RATING != null && B.r.O_RATING - A.r.O_RATING >= 0.3 && !defOnly) edges.push("offense (" + f1(B.r.O_RATING) + " to " + f1(A.r.O_RATING) + ")");
    if (A.r && B.r && B.r.PTS - A.r.PTS >= 2 && !defOnly) edges.push("scoring (" + B.r.PTS.toFixed(1) + " points a game to " + A.r.PTS.toFixed(1) + ")");
    if (A.d && B.d && A.d < B.d) gaps.push("our ranking of who deserves it most (" + ordinal(A.d) + " to " + ordinal(B.d) + ")");
    var and3 = function (a) { return a.length < 2 ? a.join("") : a.slice(0, -1).join(", ") + " and " + a[a.length - 1]; };
    var odds = B.c < 0.01 ? "Under 1%" : B.c < 0.1 ? "About " + pct(B.c) : pct(B.c);
    var verdict = odds + ". <b>" + esc(B.n) + "</b> is " + (B.c * 5 < A.c ? "far " : "") + "behind <b>" + esc(A.n) + "</b> (" + esc(pct(A.c)) + ") for " + esc(award) + "." +
      (edges.length ? " " + esc(nmB) + " has the edge on " + esc(edges.join(" and ")) + "," : "") +
      (gaps.length ? (edges.length ? " but " : " ") + esc(nmA) + " is ahead on " + esc(and3(gaps.slice(0, 3))) + "." : edges.length ? " and the gap is mostly in the voting model\u2019s read of the race." : "");
    var sub = '<p class="ask-sub">The race today, side by side, from our award model and projections. Ask won\u2019t invent what-ifs: these are the gaps between him and the favorite.</p>';
    // "what would it take": the simulated rest-of-seasons he wins (awards/paths.py), when we have them for this race
    var path = await awardPath(award, B, A), pathLine = path ? " In the simulated seasons " + esc(nmB) + " wins, the biggest factor is " + esc(path.main) + "." : "";
    if (path) { sub = '<p class="ask-sub">The race today, side by side, and below it what the simulated seasons he wins look like.</p>'; html += path.html; }
    var chanceLine = " " + esc(nmB) + "\u2019s chance: " + esc(odds.charAt(0).toLowerCase() + odds.slice(1)) + ", to " + esc(nmA) + "\u2019s " + esc(pct(A.c)) + ".";
    if (intent === "why" && gaps.length) {
      // "why would Luka not get the MVP?": the reason first, then the odds, then what it would take
      verdict = "Mainly because <b>" + esc(A.n) + "</b> is ahead on " + esc(and3(gaps.slice(0, 3))) + "." +
        (edges.length ? " " + esc(nmB) + " has the edge on " + esc(edges.join(" and ")) + ", but not by enough." : "") + chanceLine + pathLine;
    } else if (intent === "what_it_takes" && path) {
      var pm = String(path.main).match(/^(.*), in (\d+%) of them$/);
      verdict = (pm ? "Mostly " + esc(pm[1]) + ": that happens in " + esc(pm[2]) + " of the simulated seasons " + esc(nmB) + " wins." : "Mostly " + esc(path.main) + ": that\u2019s the biggest factor in the simulated seasons " + esc(nmB) + " wins.") + chanceLine +
        (gaps.length ? " Today " + esc(nmA) + " is ahead on " + esc(and3(gaps.slice(0, 3))) + "." : "");
    } else verdict += pathLine;
    return { verdict: verdict, html: sub + html, source: "index.html", asof: asof, own: true };
  }
  async function favoritePath(award, race, asof) {
    var all = null;
    try { all = (await get("f/paths.json"))[award]; } catch (e) { return null; }
    if (!all || !all.players) return null;
    var P = null, nm = race[0].player;
    Object.keys(all.players).forEach(function (k) { if (fold(k) === fold(nm)) P = all.players[k]; });
    if (!P || P.win_if_65 == null) return null;
    var me = last(nm), n = (all.sims || 0).toLocaleString("en-US"), items = [];
    items.push("He reaches 65 games in about <b>" + esc(pct(P.reach_65)) + "</b> of them. In those, he wins <b>" + esc(pct(P.win_if_65)) + "</b>. Short of 65, he isn\u2019t eligible.");
    var th = (P.threats_if_65 || []).map(function (t) { return esc(t.name) + " (" + esc(pct(t.chance)) + " of those seasons)"; });
    if (th.length) items.push("When he does reach 65, the ones who still beat him: " + th.join(", ") + ".");
    if (P.team_wins_proj) items.push("The " + esc(TEAMS[P.team] || P.team) + " are projected for " + Math.round(P.team_wins_proj) + " wins (" + esc(P.team_now.replace("-", "\u2013")) + " now).");
    var html = '<div class="acard"><b>What it would take, simulated</b><div class="ask-sub">We simulated the rest of the season ' + esc(n) + " times.</div><ul class=\"ask-list\">" +
      items.map(function (x) { return "<li>" + x + "</li>"; }).join("") + "</ul>" +
      '<div class="ask-sub">Each simulated season varies how every player plays from here, each team\u2019s record and who reaches 65 games; the vote is our MVP model. A simulation of what tends to happen, not a prediction.</div></div>';
    var rows = [];
    for (var q = 0; q < Math.min(4, race.length); q++) rows.push({ name: race[q].player, team: race[q].team, link: await nameLink(race[q].player), v: race[q].chance, label: pct(race[q].chance) });
    var verdict = "<b>" + esc(nm) + "</b> is the " + esc(award) + " favorite at " + esc(pct(race[0].chance)) + ". The main thing it takes: playing 65 games. When he does, he wins " + esc(pct(P.win_if_65)) + " of our simulated seasons.";
    return { verdict: verdict, html: (await bars(rows, { fmt: "num" }, false)) + html, source: "index.html", asof: asof, own: true };
  }
  async function awardPath(award, B, A) {
    var all = null;
    try { all = (await get("f/paths.json"))[award]; } catch (e) { return null; }
    if (!all || !all.players) return null;
    var P = null;
    Object.keys(all.players).forEach(function (k) { if (fold(k) === fold(B.n)) P = all.players[k]; });
    if (!P || !P.favorite || P.chance < 0.002) return null;
    var me = last(B.n), fav = last(A.n), tm = TEAMS[P.team] || P.team, n = (all.sims || 0).toLocaleString("en-US");
    var lift = (P.fav_misses_65 || 0) - (P.fav_misses_65_base || 0), items = [], main = "";
    if (lift >= 0.15) {
      items.push(esc(A.n) + " falls short of 65 games in <b>" + esc(pct(P.fav_misses_65)) + "</b> of them (in " + esc(pct(P.fav_misses_65_base)) + " of all simulated seasons).");
      var reachFav = 1 - (P.fav_misses_65_base || 0), cond = reachFav > 0 ? P.chance * (1 - P.fav_misses_65) / reachFav : null;
      if (cond != null) items.push("If " + esc(fav) + " does reach 65 games, " + esc(me) + "\u2019s chance is about " + esc(pct(cond)) + ".");
      main = fav + " falling short of the 65-game rule, in " + pct(P.fav_misses_65) + " of them";
    }
    var f = P.form_pts;
    items.push(Math.abs(f) < 0.5 ? esc(me) + " plays about as he has so far (" + P.pts_now.toFixed(1) + " points a game)."
      : esc(me) + " scores about " + Math.abs(f).toFixed(1) + (f > 0 ? " more" : " fewer") + " points a game the rest of the way than his " + P.pts_now.toFixed(1) + " so far" + (f > 0 ? ", with the rest of his game rising too." : "."));
    if (Math.abs(P.team_wins - P.team_wins_proj) >= 1) items.push("The " + esc(tm) + " finish with about " + Math.round(P.team_wins) + " wins (projected " + Math.round(P.team_wins_proj) + ").");
    else items.push("The " + esc(tm) + " finish about where they\u2019re projected, " + Math.round(P.team_wins) + " wins.");
    if (P.fav_form_pts != null && P.fav_form_pts <= -0.5) items.push(esc(fav) + " plays a little below his level so far (about " + Math.abs(P.fav_form_pts).toFixed(1) + " fewer points a game).");
    if (!main) main = Math.abs(f) >= 0.5 ? me + " playing better than he has so far" : "small swings adding up";
    var html = '<div class="acard"><b>What it would take, simulated</b><div class="ask-sub">' + "We simulated the rest of the season " + esc(n) + " times. In the seasons " + esc(me) + " wins:</div><ul class=\"ask-list\">" + items.map(function (x) { return "<li>" + x + "</li>"; }).join("") + "</ul>" +
      '<div class="ask-sub">Each simulated season varies how every player plays from here, each team\u2019s record and who reaches 65 games; the vote is our MVP model. A simulation of what tends to happen, not a prediction of any one thing.</div></div>';
    var verdict = "<b>" + esc(B.n) + "</b> trails <b>" + esc(A.n) + "</b> " + esc(pct(B.c)) + " to " + esc(pct(A.c)) + " for " + esc(award) + ". In the simulated seasons he wins, the biggest factor is " + esc(main) + ".";
    return { verdict: verdict, html: html, main: main };
  }
  FACT.deserving = async function (man, spec) {
    var d = await get("f/deserving.json"), race = d[spec.award] || { rows: [] };
    var def = spec.award === "Defensive Player of the Year", ps = posSet(man, spec.positions), rated = {}, RP = null;
    if (ps || def) { try { RP = (await get("f/recent.json")).players; (await get("f/players.json")).forEach(function (p) { rated[fold(p.Player)] = p; }); } catch (e) {} }
    var list = pick(race.rows, "name", spec);
    if (ps && RP) list = list.filter(function (r) { return RP[r.name] && ps[RP[r.name].pos]; });      // "best defensive bigs"
    var what = race.value === "VALUE" && ["MVP", "All-Star", "All-NBA"].indexOf(spec.award) >= 0 ? "wins added so far" : "", vote = "";
    try {                                  // "who's winning and who deserves it": the voters' favorite too
      var fav = ((await get("f/awards.json")).races[spec.award] || [])[0];
      if (fav && !/^All-/.test(spec.award)) vote = '<p class="ask-sub"><b>Voters:</b> our model has ' + esc(fav.player) + " as the favorite, at " + pct(fav.chance) + ".</p>";
    } catch (e) {}
    if (!(spec.players || []).length) list = list.slice(0, Math.min(spec.top_n || (spec.award === "All-Star" ? 12 : 10), 15));   // All-Star: 12 a conference (Muse, Dec 29: listed 10)
    var items = [];
    if (race.value == null || list.some(function (r) { return r.value == null; })) {      // races ranked without one number
      var body = [];
      for (var j = 0; j < list.length; j++) {
        var pr = rated[fold(list[j].name)], row = [esc(ps ? j + 1 : list[j].rank), await nameLink(list[j].name), esc(list[j].team)];
        if (def) row.push(pr && pr.BLK != null ? pr.BLK.toFixed(1) : "—", pr && pr.STL != null ? pr.STL.toFixed(1) : "—");
        else row.push(esc(list[j].deserves || ""));
        body.push(row);
      }
      var head = ["Rank", "Player", "Team"].concat(def ? ["Blocks", "Steals"] : list.some(function (r) { return r.deserves; }) ? ["Deserves"] : []);
      if (ps && !(spec.players || []).length) return { verdict: list.length ? "<b>" + esc(list[0].name) + "</b> ranks highest of that group on the numbers for " + esc(spec.award) + "." : "",
        html: '<p class="ask-sub">Our ' + esc(spec.award) + " ranking on the numbers, " + esc(posWords(spec.positions)) + (def ? ". Blocks and steals are per game" : "") + ".</p>" + table(head, body.map(function (r) { return r.slice(0, head.length); })), source: "index.html" };
      return { verdict: list.length ? "<b>" + esc(list[0].name) + "</b> " + ((spec.players || []).length && list.length === 1 ? "ranks " + ordinal(list[0].rank) + " on" : "leads") + " the numbers for " + esc(spec.award) + "." : "",
        html: '<p class="ask-sub">Who deserves ' + esc(spec.award) + " on the numbers, not who voters will pick.</p>" + vote + table(head, body.map(function (r) { return r.slice(0, head.length); })), source: "index.html" };
    }
    for (var i = 0; i < list.length; i++) items.push({ name: list[i].name, team: list[i].team, link: await nameLink(list[i].name), v: list[i].value, label: list[i].value.toFixed(2) });
    return { verdict: items.length ? "<b>" + esc(items[0].name) + "</b> " + ((spec.players || []).length && items.length === 1 ? "scores " + esc(items[0].label) + " on" : "leads") + " the numbers for " + esc(spec.award) + (what ? ", with " + esc(items[0].label) + " " + what : "") + "." : "",
      html: '<p class="ask-sub">Who deserves ' + esc(spec.award) + " on the numbers, not who voters will pick." + (what ? " The number is " + what + "." : "") + "</p>" + vote + (await bars(items, { fmt: "num" }, false)), source: "index.html" };
  };
  var GOALS = { SEED_1: "finish 1st in the conference", TOP_4: "finish top 4 in the conference", TOP_6: "finish top 6 and skip the play-in",
    PLAYOFFS: "make the playoffs", TOP_10: "make the play-in", TITLE: "win the title" };
  async function teamPath(t, goal, row) {
    var all = null;
    try { all = await get("f/team_paths.json"); } catch (e) { return null; }
    var T = all && all.teams && all.teams[t], G = T && T.goals[goal];
    if (!G) return null;
    var nm = TEAMS[t] || t, n = (all.sims || 0).toLocaleString("en-US"), what = GOALS[goal], items = [];
    var verdict = "The <b>" + esc(nm) + "</b> " + esc(what) + " in " + esc(pct(G.chance)) + " of our " + esc(n) + " simulated seasons" + (G.chance >= 0.97 ? ": all but settled." : ".");
    if (G.chance >= 0.97) return { verdict: verdict, html: "" };
    if (G.wins == null) {
      return { verdict: verdict, html: '<div class="acard"><b>What it would take, simulated</b><div class="ask-sub">' + (G.seasons ? "It happened in only " + G.seasons + " of " + esc(n) + " simulated seasons, too few to say what they have in common." : "It didn\u2019t happen in any of them.") + "</div></div>" };
    }
    var restW = G.rest_pct != null ? Math.round(G.rest_pct * T.left) : null, restP = G.rest_pct_proj != null ? Math.round(G.rest_pct_proj * T.left) : null;
    items.push("They finish with about <b>" + Math.round(G.wins) + " wins</b> (projected " + Math.round(T.proj_w) + "); in 9 of 10 of those seasons they won at least " + G.wins_low + ".");
    if (restW != null) items.push("From their " + esc(T.W + "\u2013" + T.L) + " start, that means going about <b>" + restW + "\u2013" + (T.left - restW) + "</b> over the " + T.left + " games left (projected " + restP + "\u2013" + (T.left - restP) + ").");
    // "what do the Knicks need to make the playoffs?" leads with this, not the odds (intent, Dec 24)
    var lead = "About <b>" + Math.round(G.wins) + " wins</b>" + (restW != null ? ": from " + esc(T.W + "\u2013" + T.L) + ", going about " + restW + "\u2013" + (T.left - restW) + " over the " + T.left + " games left" : "") +
      ". That\u2019s what the simulated seasons where the " + esc(nm) + " " + esc(what) + " look like, and it happens in " + esc(pct(G.chance)) + " of them.";
    if (G.over >= 0.5) items.push("They play about " + G.over.toFixed(1) + " points a game better than our rating of them.");
    var rv = (G.rivals || []).map(function (r) { return "the " + esc(TEAMS[r.team] || r.team) + " (" + Math.round(r.wins) + " wins, projected " + Math.round(r.proj_w) + ")"; });
    if (rv.length) items.push("Teams that fall back in those seasons: " + rv.join(", ") + ".");
    var html = '<div class="acard"><b>What it would take, simulated</b><div class="ask-sub">In the seasons the ' + esc(nm) + " " + esc(what) + ":</div><ul class=\"ask-list\">" +
      items.map(function (x) { return "<li>" + x + "</li>"; }).join("") + "</ul>" +
      '<div class="ask-sub">From the season simulations behind the standings page: every remaining game played out, with each team\u2019s strength allowed to drift. A simulation of what tends to happen, not a prediction.</div></div>';
    return { verdict: verdict, html: html, lead: lead };
  }
  FACT.standings = async function (man, spec, extra) {
    var all = await get("f/standings.json"), list = byTeam(all, spec, "TEAM").slice(), q0 = (extra || {}).question || "", pathHtml = "";
    // "are the Knicks a playoff team?" can arrive with a goal attached; only "what would it take" questions get the path
    // as the answer, the rest get the verdict and the reasons with the path underneath (Dec 24)
    var it0 = intentOf(spec, q0), asksPath = it0 === "what_it_takes" || it0 === "chance" || (!spec.intent && /take|need|how (can|could|do|would)|what would|path|chance|odds|probab/i.test(q0));
    if (list.length === 1 && spec.stat && GOALS[spec.stat] && !asksPath) { try { var tp0 = await teamPath(list[0].TEAM, spec.stat, list[0]); if (tp0) pathHtml = tp0.html; } catch (e) {} }
    if (list.length === 1 && spec.stat && GOALS[spec.stat] && asksPath) {         // "what would it take for the Grizzlies to finish top 4"
      var tp = await teamPath(list[0].TEAM, spec.stat, list[0]);
      if (tp) {
        var r0 = list[0];
        var tbl = table(["Team", "Record", "Proj. W", "Playoffs", "Title"], [['<a href="/' + TEAM_FILE(r0.TEAM) + '">' + esc(TEAMS[r0.TEAM] || r0.TEAM) + "</a>", esc(r0.W + "\u2013" + r0.L), esc(Math.round(r0.PROJ_W)), pct(r0.PLAYOFFS), pct(r0.TITLE)]], true);
        return { verdict: it0 === "what_it_takes" && tp.lead ? tp.lead : tp.verdict, html: tbl + tp.html, source: "standings.html", own: true };
      }
    }
    // league-wide by projected wins, so "who's projected the most wins" is the top row (Muse, Dec 22: East-first put Boston on top)
    list.sort(function (a, b) { return b.PROJ_W - a.PROJ_W; });
    var body = list.map(function (r) { return ['<a href="/' + TEAM_FILE(r.TEAM) + '">' + esc(TEAMS[r.TEAM] || r.TEAM) + "</a>", esc(r.W + "–" + r.L), esc(Math.round(r.PROJ_W)), pct(r.PLAYOFFS), pct(r.TITLE)]; });
    var fav = list.slice().sort(function (a, b) { return b.TITLE - a.TITLE; })[0];
    var t1 = list[0], trank = all.filter(function (r) { return r.TITLE > (t1 || {}).TITLE; }).length + 1;
    // "are the Lakers contenders?": say yes, fringe or no before the numbers (Muse, Dec 24)
    var po = /playoff|postseason|play-in|make it|get in/i.test(q0) && !/contend|title|championship|ring/i.test(q0);
    var call = !t1 ? "" : po ? (t1.PLAYOFFS >= 0.85 ? "Yes, very likely" : t1.PLAYOFFS >= 0.6 ? "Probably" : t1.PLAYOFFS >= 0.4 ? "It’s about a coin flip" : t1.PLAYOFFS >= 0.15 ? "Probably not, as things stand" : "Very unlikely") : t1.TITLE >= 0.15 ? "Yes, a real contender" : t1.TITLE >= 0.06 ? "On the fringe of contention" : t1.PLAYOFFS >= 0.6 ? "A playoff team, but not a contender by our numbers" : t1.PLAYOFFS >= 0.25 ? "In the playoff fight, not a contender" : "No, not this season";
    var verdict = list.length === 1 ? call + ". The <b>" + esc(TEAMS[t1.TEAM]) + "</b> are " + esc(t1.W + "–" + t1.L) + (t1.TITLE < 0.005 ? " with almost no title chance, projected " : " with " + pct(t1.TITLE) + " to win the title (" + (trank === 1 ? "the best in the league" : ordinal(trank) + " best") + "), projected ") + Math.round(t1.PROJ_W) + " wins and " + pct(t1.PLAYOFFS) + " to make the playoffs."
      : list.length ? "The <b>" + esc(TEAMS[list[0].TEAM]) + "</b> are projected for the most wins (" + Math.round(list[0].PROJ_W) + ")" +
        (fav.TEAM === list[0].TEAM ? " and are the title favorite at " + pct(fav.TITLE) + "." : "; the title favorite is the <b>" + esc(TEAMS[fav.TEAM]) + "</b> at " + pct(fav.TITLE) + ".") : "";
    var why = "";
    if (list.length === 1) { try {
      var TR = await teamRows(man, ["NET_RATING", "OFF_RATING", "DEF_RATING"]), me = TR.filter(function (x) { return x.team === t1.TEAM; })[0];
      var trk = function (c, low) { return 1 + TR.filter(function (x) { return low ? x.v[c] < me.v[c] : x.v[c] > me.v[c]; }).length; };
      if (me) why = "They’re " + ordinal(trk("NET_RATING")) + " of 30 in net rating (" + (me.v.NET_RATING >= 0 ? "+" : "−") + Math.abs(me.v.NET_RATING).toFixed(1) + " points per 100 possessions): " + ordinal(trk("OFF_RATING")) + " on offense, " + ordinal(trk("DEF_RATING", true)) + " on defense.";
      var PL = (await get("f/players.json")).filter(function (x) { return x.TEAM === t1.TEAM; }).sort(function (a, b) { return a.RANK - b.RANK; });
      if (PL.length) why += " Their best player by our numbers is " + esc(PL[0].Player) + " (" + ordinal(+PL[0].RANK) + " in the league)" + (PL[1] && PL[1].RANK <= 60 ? ", then " + esc(PL[1].Player) + " (" + ordinal(+PL[1].RANK) + ")" : "") + ".";
      var conf = all.filter(function (x) { return x.CONF === t1.CONF; }).sort(function (a, b) { return b.PROJ_W - a.PROJ_W; }), cr = conf.indexOf(t1) + 1;
      if (po || t1.TITLE < 0.06) why += " They’re projected " + ordinal(cr) + " in the " + esc(t1.CONF) + (cr > 6 && cr <= 10 ? ", play-in range" : cr > 10 ? ", outside the play-in" : "") + ".";
      if (!po && t1.TITLE < 0.15 && t1.PLAYOFFS >= 0.5 && /contend|title|championship|ring|win it all/i.test(q0)) { var favs = all.slice().sort(function (a, b) { return b.TITLE - a.TITLE; }).slice(0, 3).filter(function (x) { return x !== t1; });
        why += " The title favorites: " + favs.map(function (x) { return esc(TEAMS[x.TEAM]) + " " + pct(x.TITLE); }).join(", ") + "."; }
    } catch (e) { why = ""; } }
    return { verdict: verdict, why: why, html: table(["Team", "Record", "Proj. W", "Playoffs", "Title"], body, list.length <= 15) + pathHtml + '<p class="ask-sub">Projected wins and chances from our season simulations. Playoffs counts the top six and the play-in winners.</p>', source: "standings.html" };
  };
  // Basketball-Reference starts can run a night behind NBA.com (the nightly reads it before it adds the last games):
  // the date of the team's game number that B-Ref has, when that's behind the games we have (Muse, Dec 27)
  async function brefThrough(team, P) {
    try {
      var n = Math.max.apply(null, P.filter(function (r) { return r.TEAM === team && r.G_S; }).map(function (r) { return r.G_S; }));
      var G = (await get("f/recent.json")).games.filter(function (x) { return x[1] === team || x[2] === team; });
      return n > 0 && n < G.length ? day(G[n - 1][0]) : "";
    } catch (e) { return ""; }
  }
  FACT.games = async function (man, spec) {
    var g = await get("f/games.json"), list = (g.games || []).filter(function (x) { var t = Object.keys(x.score); return !(spec.teams || []).length || spec.teams.some(function (s) { return t.indexOf(s) >= 0; }); });
    if (!list.length) {
      // eval M17 (Dec 27): "did the Lakers win?" on a night they didn't play: their last result, not just "no game"
      var tm = (spec.teams || [])[0], lastG = null;
      try { if (tm) lastG = (await get("f/recent.json")).games.filter(function (x) { return x[1] === tm || x[2] === tm; }).slice(-1)[0]; } catch (e) {}
      if (lastG) { var home = lastG[1] === tm, us = home ? lastG[3] : lastG[4], them = home ? lastG[4] : lastG[3], opp = home ? lastG[2] : lastG[1];
        return { verdict: "The " + esc(TEAMS[tm] || tm) + " didn\u2019t play on " + esc(day(g.date)) + ". Their last game: " + (us > them ? "a win, " : "a loss, ") + us + "\u2013" + them + (home ? " vs the " : " at the ") + esc(TEAMS[opp] || opp) + " on " + esc(day(lastG[0])) + ".",
          html: "", asof: g.date, source: TEAM_FILE(tm), follow: [F(TEAMS[tm] + " last 5 games", { fact: "recent", teams: [tm], last_n: 5 })] }; }
      return { html: '<p class="ask-none">No game for that team on ' + esc(day(g.date)) + ".</p>", asof: g.date, source: "latest-games.html" };
    }
    var html = list.map(function (x) {
      var t = Object.keys(x.score).sort(function (a, b) { return x.score[b] - x.score[a]; });
      var top = (x.players || []).slice(0, 3).map(function (p) { return esc(p.name) + " " + p.pts + " pts, " + p.reb + " reb, " + p.ast + " ast"; }).join(" · ");
      return '<div class="acard"><b>' + esc(TEAMS[t[0]] || t[0]) + " " + x.score[t[0]] + ", " + esc(TEAMS[t[1]] || t[1]) + " " + x.score[t[1]] + '</b><div class="ask-sub">' + top + "</div></div>";
    }).join("");
    // a headline, not just box scores (Muse, Dec 23): the night's top scorer among these games
    var best = null;
    list.forEach(function (x) { (x.players || []).forEach(function (p) { if (!best || p.pts > best.p.pts) best = { p: p, x: x }; }); });
    var verdict = best ? "<b>" + esc(best.p.name) + "</b> scored the most on " + esc(day(g.date)) + ": " + best.p.pts + " points, " + best.p.reb + " rebounds, " + best.p.ast + " assists." : "";
    return { verdict: verdict, html: '<p class="ask-sub">' + esc(day(g.date)) + "</p>" + html, source: "latest-games.html", asof: g.date, game: true };
  };
  FACT.stories = async function (man, spec) {
    var all = await get("f/stories.json"), t = spec.teams || [], verdict = "", gone = outSet(spec);
    var list = all.filter(function (s) { return !gone[s.home] && !gone[s.away] && (!t.length || t.indexOf(s.home) >= 0 || t.indexOf(s.away) >= 0); });
    list.sort(function (a, b) { return a.date !== b.date ? (a.date < b.date ? 1 : -1) : a.winner_lowest_chance - b.winner_lowest_chance; });
    list = list.slice(0, t.length ? 3 : 5);
    if (!list.length) return { html: '<p class="ask-none">No game stories for that team yet.</p>' };
    if (!t.length) {                       // the latest night, biggest comeback first
      var c = list[0], cl = c.winner === c.home ? c.away : c.home, hi = Math.max(c.home_pts, c.away_pts), lo = Math.min(c.home_pts, c.away_pts);
      verdict = c.winner_lowest_chance < 0.35 ? "The biggest comeback on " + esc(day(c.date)) + ": the <b>" + esc(TEAMS[c.winner]) + "</b>, down to a " + pct(c.winner_lowest_chance) + " chance before beating the " + esc(TEAMS[cl]) + " " + hi + "–" + lo + "."
        : "No big comebacks on " + esc(day(c.date)) + ": no winner’s chances fell below " + pct(c.winner_lowest_chance) + ".";
    }
    var html = list.map(function (s) {
      var w = s.winner, l = w === s.home ? s.away : s.home, wp = w === s.home ? s.home_pts : s.away_pts, lp = w === s.home ? s.away_pts : s.home_pts;
      // the biggest swing can belong to the team that lost (Hornets' 8-0 run to 95%, then the Blazers won): say so
      var sw = !s.swing ? "" : s.swing.team === w
        ? "The swing: " + TEAMS[w] + " " + s.swing.run + " run, " + s.swing.start + " to " + s.swing.end + ": " + pct(s.swing.before) + " → " + pct(s.swing.after) + "."
        : "The " + TEAMS[s.swing.team] + " had it: " + (/^(8|11|18)\b|^8\d-/.test(s.swing.run) ? "an " : "a ") + s.swing.run + " run (" + s.swing.start + " to " + s.swing.end + ") took them to " + pct(s.swing.after) + ", and they still lost.";
      return '<div class="acard"><b>' + esc(TEAMS[w] + " " + wp + ", " + TEAMS[l] + " " + lp) + (s.ot ? " (OT)" : "") + '</b> <span class="ask-dim">' + esc(day(s.date)) + "</span>"
        + '<div class="ask-sub">' + esc("Before tip: " + pct(s.winner_chance_at_tip) + " for the " + TEAMS[w] + (s.winner_lowest_chance < 0.25 ? ", down to " + pct(s.winner_lowest_chance) + " at their lowest" : "") + ". " + sw)
        + "</div>" + (s.page ? '<a class="ask-more" href="/' + esc(s.page) + '">The full game →</a>' : "") + "</div>";
    }).join("");
    return { verdict: verdict, html: html, source: list.length === 1 && list[0].page ? list[0].page : "latest-games.html" };
  };
  FACT.injuries = async function (man, spec, extra) {
    var inj = await get("f/injuries.json"), list = inj.out || [];
    var qx = String((extra && extra.question) || "") + " " + String(spec.title || "");
    var lc1 = function (w) { w = String(w || "").toLowerCase(); Object.keys(TEAMS).forEach(function (c) { w = w.replace(new RegExp("\\b" + TEAMS[c].toLowerCase() + "\\b", "g"), TEAMS[c]); }); return w; };   // "released by the Nuggets" keeps its capital
    // "which team is hit hardest" (Muse, Dec 29: got the longest-term player list, no team ranking): teams by the wins
    // their missing players are expected to cost from here, the Trade machine's formula (rating over the bench, minutes,
    // games out)
    if (!(spec.teams || []).length && !(spec.players || []).length && /\b(hardest|worst|most)\b[^?]*\b(injur|hurt|hit)|\b(injur|hurt)[^?]*\b(hardest|worst|most)\b|which teams?\b[^?]*\b(injur|hurt)/i.test(qx)) {
      var W = await tWinsData(), code = {}; Object.keys(TEAMS).forEach(function (c) { code[TEAMS[c]] = c; });
      var byT = {};
      list.forEach(function (r) {
        var c = null; Object.keys(code).forEach(function (n) { if (String(r.team).indexOf(n) >= 0) c = code[n]; });
        if (!c) return;
        var T = byT[c] = byT[c] || { n: 0, g: 0, w: 0, who: [] }, P = W && W.p[r.player], S = W && W.t[c];
        T.n++; T.g += r.games_out || 0;
        var lost = P && S ? W.k * 5 * P[1] * Math.max(P[0] - S[0], 0) / 240 * Math.min(r.games_out || 0, S[1]) : 0;
        T.w += lost; T.who.push([r.player, lost]);
      });
      var rk = Object.keys(byT).sort(function (a, b) { return byT[b].w - byT[a].w || byT[b].g - byT[a].g; });
      if (rk.length) {
        var bodyT = [];
        for (var q = 0; q < Math.min(rk.length, 10); q++) {
          var c2 = rk[q], T2 = byT[c2], top2 = T2.who.slice().sort(function (a, b) { return b[1] - a[1]; }).slice(0, 2).map(function (x) { return x[0]; });
          bodyT.push([esc(TEAMS[c2]), esc(top2.join(", ") + (T2.n > 2 ? " +" + (T2.n - 2) : "")), esc(T2.w.toFixed(1))]);
        }
        var t0 = byT[rk[0]];
        return { verdict: "The <b>" + esc(TEAMS[rk[0]]) + "</b> are hit hardest: their missing players are expected to cost about " + esc(t0.w.toFixed(1)) + " wins from here" + (rk[1] ? ", then the " + esc(TEAMS[rk[1]]) + " (" + esc(byT[rk[1]].w.toFixed(1)) + ")." : "."),
          html: table(["Team", "Out", "Wins lost (est.)"], bodyT) + '<p class="ask-sub">Wins lost: each missing player\u2019s rating over his team\u2019s bench, his minutes and the games he\u2019s expected to miss, the Trade machine\u2019s formula. Day-to-day players aren\u2019t counted. As of ' + esc(day(inj.date)) + ".</p>",
          asof: inj.date, source: "players.html" };
      }
    }
    // "who's day to day around the league" (Muse, Dec 29: got the long-term list and "none"): the day-to-day list first
    var ddLead = /day.to.day|questionable|probable|game.time decision/i.test(qx);
    var t = (spec.teams || []).map(function (c) { return TEAMS[c]; });
    var abbrOf = function (r) { if (r.abbr) return r.abbr; var c = null; Object.keys(TEAMS).forEach(function (k) { if (String(r.team || "").indexOf(TEAMS[k]) >= 0) c = k; }); return c; };
    var onT = function (r) { return (spec.teams || []).indexOf(abbrOf(r)) >= 0; };
    if (t.length) list = list.filter(onT);
    list = pick(list, "player", spec);
    // day-to-day players, listed apart (Muse Rockets, Dec 29: "who's hurt rn" left them out): the report's own status
    var dd = inj.dtd || [];
    if (t.length) dd = dd.filter(onT);
    dd = (spec.players || []).length ? pick(dd, "player", spec) : (t.length || ddLead) ? dd : [];
    var ddHtml = "";
    if (dd.length) {
      var rows = [];
      for (var k = 0; k < Math.min(dd.length, ddLead && !t.length ? 25 : 12); k++) {
        var x = dd[k], what = (String(x.report).match(/^Day To Day \(([^)]+)\)/) || [])[1] || "", st = String(x.report).match(/is (Questionable|Probable|Doubtful|Out|Available) for (\w+)'s \(([A-Z][a-z]{2})\.? (\d+)\)/i);
        rows.push([await nameLink(x.player) + (t.length === 1 ? "" : '<div class="ask-dim">' + esc(String(x.team).replace(/^.* /, "")) + "</div>"), esc(lc1(what)), esc(st ? st[1] + " for " + st[2] + " (" + st[3] + " " + st[4] + ")" : "day to day")]);
      }
      if (ddLead && !t.length && !(spec.players || []).length)
        return { verdict: dd.length + " " + (dd.length === 1 ? "player is" : "players are") + " day to day on the latest report (" + esc(day(inj.date)) + ").",
          html: table(["Player", "Injury", "Status"], rows) + '<p class="ask-sub">Day to day: listed on the injury report but not expected to miss several games, so not counted as missing games. Players expected to miss games are on <a href="/players.html">the Players page</a>.</p>',
          asof: inj.date, source: "players.html" };
      ddHtml = '<p class="ask-sub" style="margin-top:10px"><b>Day to day</b> (not counted as missing games)</p>' + table(["Player", "Injury", "Status"], rows);
    }
    var scope = dd.length ? "" : "Day-to-day players: none on the latest report.";
    var tn = (spec.teams || []).length === 1 ? "the " + (TEAMS[spec.teams[0]] || spec.teams[0]) : null;
    var ddSay = dd.length ? " Day to day: " + dd.slice(0, 3).map(function (x) { var st = String(x.report).match(/is (Questionable|Probable|Doubtful|Out|Available) for/i); return "<b>" + esc(x.player) + "</b>" + (st ? " (" + st[1].toLowerCase() + ")" : ""); }).join(", ") + "." : "";
    if (!list.length) return { verdict: ((spec.players || []).length ? esc(spec.players.join(", ")) + " isn’t expected to miss games as of " + esc(day(inj.date)) + "."
        : "No one on " + esc(tn || "that team") + " is expected to miss games as of " + esc(day(inj.date)) + ".") + ddSay,
      html: ddHtml + (scope ? '<p class="ask-sub">' + scope + "</p>" : ""), asof: inj.date, source: tn ? TEAM_FILE(spec.teams[0]) : "players.html" };
    // when he's due back: his team's game after the ones he's expected to miss (Muse, Dec 29: answers gave only a count)
    var backOn = function (r) {
      var g = (inj.next || {})[abbrOf(r)], n = Math.round(r.games_out || 0);
      if (!g || r.games_out == null) return null;
      if (n < g.length) return day(g[n]);
      return "rest of the season";
    };
    var body = [];
    for (var i = 0; i < Math.min(list.length, 15); i++) {
      var r = list[i], what = r.injury || (String(r.report || "").match(/^Out \(([^)]+)\)/) || [])[1] || "";
      body.push([await nameLink(r.player), esc(lc1(what)), esc(r.games_out != null ? r.games_out + " more" : "—"), esc(backOn(r) || "\u2014")]);
    }
    // the source: his player page (it shows the same note), else the team's page, else the rankings
    var src = list.length === 1 ? (await pages())[fold(list[0].player)] : null;
    if (!src && (spec.teams || []).length === 1) src = TEAM_FILE(spec.teams[0]);
    var one = (spec.players || []).length === 1 && list.length === 1 ? list[0] : null, ob = one && backOn(one);
    var verdict = one && one.games_out != null ? "<b>" + esc(one.player) + "</b> is expected to miss " + one.games_out + " more game" + (one.games_out === 1 ? "" : "s") + (ob ? (/^rest/.test(ob) ? ", the rest of the regular season" : ", so he\u2019d be due back around " + esc(ob) + " (his team\u2019s next game after those)") : "") + ". That\u2019s our estimate from team reports, not an announced return date."
      : tn && !(spec.players || []).length ? list.length + " " + (list.length === 1 ? "player" : "players") + " on " + esc(tn) + (list.length === 1 ? " is" : " are") + " expected to miss games." + ddSay : "";
    return { verdict: verdict, html: table(["Player", "Injury", "Games out (expected)", "Back (est.)"], body) + '<p class="ask-sub">Players expected to miss games, our estimate from team reports, as of ' + esc(day(inj.date)) + ". Back: his team\u2019s next game after the ones he\u2019s expected to miss, from the schedule; an estimate, not an announced date. " + scope + "</p>" + ddHtml, asof: inj.date, source: src || "players.html" };
  };
  // every team against the cap, the tax and the aprons (the Contracts page's Teams tab), with next season's money already
  // committed (Muse, Dec 29: "worst cap situation" got contract value instead)
  FACT.cap = async function (man, spec, extra) {
    var C = await get("f/cap.json"), rows = C.rows || [], q = String((extra && extra.question) || "") + " " + String(spec.title || "");
    var m1 = function (v) { return "$" + Number(v).toFixed(1) + "M"; };
    var cap1 = function (x) { return x.charAt(0).toUpperCase() + x.slice(1); };
    var gm = function (v) { return Math.abs(v) < 1 ? "$" + Math.round(v * 1000).toLocaleString() + "K" : m1(v); };   // a $14K margin matters
    var gap = function (r) {
      if (r.LEVEL === 0) return gm(C.cap - r.PAY) + " of cap room";
      if (r.LEVEL === 4) return gm(r.APRON - C.apron2) + " over the 2nd apron";
      if (r.LEVEL === 3) return gm(C.apron2 - r.APRON) + " under the 2nd apron";
      if (r.LEVEL === 2) return gm(C.apron1 - r.APRON) + " under the 1st apron";
      return gm(C.tax - r.PAY) + " under the tax";
    };
    var stand = function (r) { return C.levels[r.LEVEL] + " (" + gap(r) + ")"; };
    var nxt = function (r) { return r.NEXT_M == null ? "\u2014" : m1(r.NEXT_M) + (r.NEXT_M - r.NEXT_FIRM_M >= 0.5 ? '<div class="ask-dim">' + esc(m1(r.NEXT_FIRM_M)) + " without options</div>" : ""); };
    var foot = '<p class="ask-sub">This season\u2019s lines: cap ' + m1(C.cap) + ", tax " + m1(C.tax) + ", 1st apron " + m1(C.apron1) + ", 2nd apron " + m1(C.apron2) +
      ". Payroll counts everyone a team pays, waived players included. " + esc(C.next || "Next season") + " committed: salary already on the books for next season; \u201cwithout options\u201d leaves out player and team options and non-guaranteed deals. Next season\u2019s lines aren\u2019t set yet. Hard cap: a team that can\u2019t go over that apron at any point this season, trades included.</p>";
    if ((spec.teams || []).length === 1) {
      var o = await capTeam(man, spec), r = rows.filter(function (x) { return x.TEAM === spec.teams[0]; })[0];
      if (!r || !o.verdict) return o;
      var add = " " + cap1(gap(r)) + ", " + ordinal(rows.indexOf(r) + 1) + " highest of 30 against the aprons."
        + (r.TAX_BILL >= 0.05 ? " Their tax bill would be " + esc(m1(r.TAX_BILL)) + (r.REPEATER ? " at repeater rates" : "") + "." : "")
        + (r.NEXT_M != null ? " " + esc(C.next) + ": " + esc(m1(r.NEXT_M)) + " already committed" + (r.NEXT_M - r.NEXT_FIRM_M >= 0.5 ? " (" + esc(m1(r.NEXT_FIRM_M)) + " without options)" : "") + "." : "")
        + (r.ROSTER < 15 ? " " + (15 - r.ROSTER) + " open roster spot" + (15 - r.ROSTER > 1 ? "s" : "") + "." : "");
      return Object.assign({}, o, { verdict: o.verdict + add, html: o.html.replace(/<p class="ask-sub">Next season\u2019s exact cap and their future salaries aren\u2019t in Ask yet[\s\S]*?<\/p>/, "") + foot });
    }
    // "most cap space" / "under the cap" ranks the other way; "worst", "most expensive", "tax" from the top
    var room = /\b(cap space|cap room|most room|under the cap|flexib|best cap|cleanest|least (money|payroll))\b/i.test(q);
    var nextQ = /\b(next (season|year|summer)|going forward|future|long.term|2027)\b/i.test(q);
    var list = rows.slice();
    if (room) list.sort(function (a, b) { return a.APRON - b.APRON; });
    else if (nextQ) list.sort(function (a, b) { return (b.NEXT_FIRM_M || 0) - (a.NEXT_FIRM_M || 0); });
    var top = list.slice(0, Math.max(5, Math.min(spec.top_n || 10, 30))), body = [];
    top.forEach(function (r) { body.push([esc(TEAMS[r.TEAM] || r.TEAM), esc(m1(r.PAY)), esc(stand(r)), r.TAX_BILL >= 0.05 ? esc(m1(r.TAX_BILL)) + (r.REPEATER ? "*" : "") : "\u2014", nxt(r)]); });
    var a = top[0], b = top[1], nm = function (r) { return "the <b>" + esc(TEAMS[r.TEAM] || r.TEAM) + "</b>"; };
    var verdict = room ? cap1(nm(a)) + " have the most room: " + esc(m1(a.PAY)) + " payroll, " + esc(gap(a)) + ". Then " + nm(b).replace("<b>", "").replace("</b>", "") + " (" + esc(gap(b)) + ")."
      : nextQ ? cap1(nm(a)) + " have the most already committed for " + esc(C.next) + ": " + esc(m1(a.NEXT_FIRM_M)) + " without options (" + esc(m1(a.NEXT_M)) + " with them). This season they\u2019re " + esc(C.levels[a.LEVEL].toLowerCase()) + "."
      : cap1(nm(a)) + " are tightest against the aprons: " + esc(m1(a.APRON)) + " counted for the aprons, " + esc(gap(a)) + (a.TAX_BILL >= 0.05 ? ", with a " + esc(m1(a.TAX_BILL)) + " tax bill" : "") + ". Then " + nm(b).replace("<b>", "").replace("</b>", "") + " (" + esc(gap(b)) + ").";
    var n = { tax: rows.filter(function (r) { return r.LEVEL >= 2; }).length, under: rows.filter(function (r) { return r.LEVEL === 0; }).length };
    return { verdict: verdict, html: '<p class="ask-sub">' + n.tax + " teams are paying the tax; " + n.under + " " + (n.under === 1 ? "is" : "are") + " under the cap.</p>" + table(["Team", "Payroll", "Where they stand", "Tax bill", esc(C.next || "Next") + " committed"], body) + foot + (rows.some(function (r) { return r.REPEATER && r.TAX_BILL >= 0.05; }) ? '<p class="ask-sub">* repeater tax rates (paid the tax in 3 of the last 4 seasons).</p>' : ""),
      source: "contracts.html" };
  };
  FACT.lineups = async function (man, spec) {
    var L = await get("f/lineups.json"), n = spec.group_size || ((spec.players || []).length > 1 ? Math.max(5, spec.players.length) : (spec.players || []).length ? 2 : 5);
    if ((spec.players || []).length >= n) n = Math.min(5, spec.players.length + 1);
    var NOUN = { 2: "pair", 3: "trio", 4: "4-man group", 5: "5-man lineup" }, PL = { 2: "pairs", 3: "trios", 4: "4-man groups", 5: "5-man lineups" };
    var all = L.rows.filter(function (r) { return r[0] === n; }), gone = outSet(spec), t = spec.teams || [];
    all = all.filter(function (r) { return !gone[r[1]] && !r[2].some(function (p) { return gone[fold(p)]; }) && (!t.length || t.indexOf(r[1]) >= 0); });
    var want = [], miss = [];
    if ((spec.players || []).length) {
      var names = {}; L.rows.forEach(function (r) { r[2].forEach(function (p) { names[p] = 1; }); });
      var res = resolver(Object.keys(names));
      spec.players.forEach(function (p) { var x = res(p); if (x) want.push(x); else miss.push(p); });
      if (miss.length) return { html: '<p class="ask-none">No ' + esc(NOUN[n]) + " with enough minutes includes " + esc(miss.join(", ")) + ' this season. <a href="/lineups.html">The Lineups page</a> lists every group that qualifies.</p>', source: "lineups.html" };
      all = all.filter(function (r) { return want.every(function (w) { return r[2].indexOf(w) >= 0; }); });
    }
    var narrow = t.length || want.length, list = narrow ? all : all.filter(function (r) { return r[10]; });
    var col = { NET_RATING: 6, OFF_RATING: 7, DEF_RATING: 8, MIN: 3 }[spec.stat], key = function (r) { return spec.stat === "VS_EXP" ? r[6] - r[9] : r[col == null ? 5 : col]; };
    var lower = spec.stat === "DEF_RATING", worst = spec.direction === "bottom";
    list = list.slice().sort(function (a, b) { var d = key(b) - key(a); return (lower !== worst) ? -d : d; });
    // "worst" from a small pool: only the bottom half, so an elite group can't appear under "worst" (Muse, Dec 23: 25
    // five-man groups qualified and the Spurs' starters, +33 net, were #25 of the "worst")
    var pool = list.length, poolNote = "";
    if (worst && !narrow) list = list.slice(0, Math.ceil(pool / 2));
    if (!narrow && pool < 60) poolNote = '<p class="ask-sub">Only ' + pool + " " + esc(PL[n]) + " have played enough minutes together to rank this season" + (worst ? "; this shows the worse half" : "") + ".</p>";
    var top = list.slice(0, Math.max(1, Math.min(spec.top_n || 10, 25)));
    if (!top.length) return { html: '<p class="ask-none">No ' + esc(NOUN[n]) + ' has played enough minutes together for that yet. <a href="/lineups.html">The Lineups page</a> has every group.</p>', source: "lineups.html" };
    var sg = function (v) { return (v > 0 ? "+" : v < 0 ? "\u2212" : "") + Math.abs(v).toFixed(1); }, small = false, od = spec.stat === "OFF_RATING" || spec.stat === "DEF_RATING";
    var body = [];
    for (var i = 0; i < top.length; i++) {
      var r = top[i], who = [];
      for (var j = 0; j < r[2].length; j++) who.push(await nameLink(r[2][j]));
      if (!r[10]) small = true;
      var cells = [who.join(", ") + (r[10] ? "" : ' <span class="ask-dim">*</span>') + (t.length === 1 ? "" : '<div class="ask-dim">' + esc(TEAMS[r[1]] || r[1]) + "</div>"), esc(sg(r[5])), esc(sg(r[6]))];
      if (od) cells.push(esc((spec.stat === "OFF_RATING" ? r[7] : r[8]).toFixed(1)));
      cells.push(spec.stat === "VS_EXP" ? esc(sg(r[6] - r[9])) : esc(Math.round(r[3])));
      body.push(cells);
    }
    var a = top[0], lbl = { NET_RATING: "net rating", OFF_RATING: "offense", DEF_RATING: "defense", VS_EXP: "how far they\u2019ve beaten expectations", MIN: "minutes together" }[spec.stat] || "adjusted rating";
    var scope = (t.length === 1 ? "the " + (TEAMS[t[0]] || t[0]).replace(/s$/, "s\u2019").replace(/([^\u2019])$/, "$1\u2019s") + " " : "") + PL[n] + (want.length ? " with " + want.join(" and ") : "");
    var val = spec.stat === "MIN" ? Math.round(a[3]) + " minutes" : spec.stat === "OFF_RATING" ? a[7].toFixed(1) + " points scored per 100" : spec.stat === "DEF_RATING" ? a[8].toFixed(1) + " allowed per 100" : spec.stat === "VS_EXP" ? sg(a[6] - a[9]) + " points per 100 against expected" : spec.stat === "NET_RATING" ? sg(a[6]) + " net" : sg(a[5]) + " adjusted";
    var verdict = "<b>" + esc(a[2].join(", ").replace(/, ([^,]*)$/, " and $1")) + "</b> (" + esc(TEAMS[a[1]] || a[1]) + ") " + (worst ? "rank last among" : "top") + " " + esc(scope) + " by " + esc(lbl) + ", at " + esc(val) + (spec.stat ? "" : ", " + esc(sg(a[6])) + " net in " + Math.round(a[3]) + " minutes") + ".";
    if (want.length === 1 && !spec.stat && !worst) {
      var mates = a[2].filter(function (p) { return p !== want[0]; });
      verdict = "<b>" + esc(want[0]) + "</b>\u2019s best " + (n === 2 ? "partner is <b>" + esc(mates[0]) + "</b>" : esc(NOUN[n]) + " has <b>" + esc(mates.join(", ").replace(/, ([^,]*)$/, " and $1")) + "</b>") +
        " by our adjusted rating (" + esc(sg(a[5])) + "), " + esc(sg(a[6])) + " net in " + Math.round(a[3]) + " minutes together.";
    }
    var note = "Adjusted is our best guess at how the group does from here: its players\u2019 ratings and its team, moved toward its own results as it plays more. Net is points scored minus allowed per 100 possessions together." + (od ? (spec.stat === "OFF_RATING" ? " Off. is points scored per 100." : " Def. is points allowed per 100.") : "") + (spec.stat === "VS_EXP" ? " Vs. exp. is how far its net has been above or below that prediction." : " Min is minutes together.") + (small ? " * Fewer than " + L.floor[n] + " minutes together, a small sample." : "") + " Games through " + esc(day(L.through)) + ".";
    var follow = [];
    if (n !== 2) follow.push(F("Best pairs" + (t.length === 1 ? " on the " + (TEAMS[t[0]] || t[0]) : ""), Object.assign({}, spec, { group_size: 2, players: [], explanation: "", title: "" })));
    if (n !== 5) follow.push(F("Best 5-man lineups" + (t.length === 1 ? " on the " + (TEAMS[t[0]] || t[0]) : ""), Object.assign({}, spec, { group_size: 5, players: [], explanation: "", title: "" })));
    if (spec.stat !== "DEF_RATING") follow.push(F("Best defensive " + PL[n], Object.assign({}, spec, { stat: "DEF_RATING", direction: "top", explanation: "", title: "" })));
    return { verdict: verdict, html: poolNote + table([NOUN[n].charAt(0).toUpperCase() + NOUN[n].slice(1), "Adj.", "Net"].concat(od ? [spec.stat === "OFF_RATING" ? "Off." : "Def."] : [], [spec.stat === "VS_EXP" ? "Vs. exp." : "Min"]), body, top.length <= 15).replace('class="at"', 'class="at alu"') + '<p class="ask-sub">' + note + "</p>",
      source: "lineups.html", asof: L.through, follow: follow };
  };
  FACT.past_awards = async function (man, spec) {
    var p = await get("f/past_awards.json"), aw = p[spec.award] || {}, seasons = Object.keys(aw).sort();
    if (spec.season) seasons = seasons.filter(function (s) { return s === spec.season; });
    var res = (spec.players || []).length ? resolver([].concat.apply([], seasons.map(function (s) { return aw[s].map(function (r) { return r.player; }); }))) : null;
    var want = res ? spec.players.map(res).filter(Boolean) : null;
    var body = [];
    seasons.slice().reverse().forEach(function (s) {
      aw[s].forEach(function (r) {
        if (want ? want.indexOf(r.player) >= 0 : (spec.season ? r.rank <= 5 : r.rank === 1))
          body.push([esc(s), esc(r.rank === 1 ? "Won" : ordinal(r.rank)), esc(r.player), esc(TEAMS[r.team] || r.team)]);
      });
    });
    if (!body.length) return { html: '<p class="ask-none">Nothing in the ' + esc(spec.award) + " voting since 2015-16 for that.</p>" };
    return { html: table(["Season", "Finish", "Player", "Team"], body) + '<p class="ask-sub">' + esc(spec.award) + " voting, 2015-16 on.</p>",
      credit: "Source: official NBA award voting (not on this site)" };
  };
  // ---------- the last N games (or days) ----------
  var RSTAT = { PTS: "points", REB: "rebounds", AST: "assists", STL: "steals", BLK: "blocks", TOV: "turnovers", MIN: "minutes", FG3M: "threes made", FG3A: "three-point attempts",
    FGA: "shots", FTA: "free throw attempts", FG_PCT: "field goal %", FG3_PCT: "three-point %", FT_PCT: "free throw %", EFG_PCT: "effective field goal %", TS_PCT: "true shooting" };
  var RVOL = { FG_PCT: ["FGA", 6, "shots"], EFG_PCT: ["FGA", 6, "shots"], TS_PCT: ["FGA", 6, "shots"], FG3_PCT: ["FG3A", 4, "threes"], FT_PCT: ["FTA", 3, "free throws"] };   // attempts a game to be ranked
  function rsum(box, rows) { var s = { G: rows.length }; box.forEach(function (c, i) { s[c] = rows.reduce(function (t, r) { return t + r[i + 2]; }, 0); }); return s; }
  function rval(s, st) {
    var d = function (a, b) { return b > 0 ? a / b : null; };
    return st === "FG_PCT" ? d(s.FGM, s.FGA) : st === "FG3_PCT" ? d(s.FG3M, s.FG3A) : st === "FT_PCT" ? d(s.FTM, s.FTA) : st === "EFG_PCT" ? d(s.FGM + 0.5 * s.FG3M, s.FGA)
      : st === "TS_PCT" ? d(s.PTS, 2 * (s.FGA + 0.44 * s.FTA)) : d(s[st], s.G);
  }
  function rfmt(v, st) { return v == null ? "—" : /_PCT$/.test(st) ? (v * 100).toFixed(1) + "%" : v.toFixed(1); }
  function rwin(spec, last) {              // the stretch: a test on a game's place from the end and its date, and how to say it
    if (spec.last_days) {
      var d = new Date(last + "T12:00:00Z"); d.setUTCDate(d.getUTCDate() - spec.last_days + 1); var from = d.toISOString().slice(0, 10);
      return { days: spec.last_days, from: from, say: spec.last_days === 1 ? "on " + day(last) : "since " + day(from), head: spec.last_days === 1 ? day(last) : "Since " + day(from) };
    }
    var n = Math.min(82, spec.last_n || 10); return { n: n };
  }
  function rcut(list, w, date) { return w.days ? list.filter(function (x) { return date(x) >= w.from; }) : list.slice(-w.n); }
  function rec(rows) { var w = rows.filter(function (g) { return g.d > 0; }).length; return w + "–" + (rows.length - w); }
  function marg(rows) { return rows.reduce(function (t, g) { return t + g.d; }, 0) / rows.length; }
  function sgn(v) { var s = Math.abs(v).toFixed(1); return s === "0.0" ? s : (v > 0 ? "+" : "−") + s; }
  FACT.recent = async function (man, spec, extra) {
    var R = await get("f/recent.json"), G = R.games, last1 = G[G.length - 1][0], w = rwin(spec, last1), box = R.box;
    var link = function (g) { return g[5] ? "games/" + g[0] + "-" + g[2].toLowerCase() + "-" + g[1].toLowerCase() + ".html" : null; };
    var teamGames = function (t) {
      var out = []; G.forEach(function (g, i) { if (g[1] === t || g[2] === t) { var h = g[1] === t; out.push({ i: i, date: g[0], opp: h ? g[2] : g[1], home: h, us: h ? g[3] : g[4], them: h ? g[4] : g[3], d: h ? g[3] - g[4] : g[4] - g[3], page: link(g) }); } });
      return out;
    };
    var date = function (x) { return x.date; }, nm = function (t) { return TEAMS[t] || t; }, tl = function (t) { return '<a href="/' + TEAM_FILE(t) + '">' + esc(nm(t)) + "</a>"; };
    var again = function (q, o) { return F(q, Object.assign({}, spec, { explanation: "", substitute: false, title: "" }, o)); };
    var other = w.n === 5 ? again("Last 10 games", { last_n: 10, last_days: null }) : again("Last 5 games", { last_n: 5, last_days: null });

    if ((spec.players || []).length) {
      var names = Object.keys(R.players), res = resolver(names), found = [], html = "", verdict = "";
      spec.players.forEach(function (p) { var n = res(p); if (n && found.indexOf(n) < 0) found.push(n); });
      var none = spec.players.filter(function (p) { return !res(p); });
      if (!found.length) return { html: '<p class="ask-none">' + esc(none.join(", ")) + " hasn’t played this season.</p>", source: "players.html" };
      var P = found.map(function (n) { var all = R.players[n].g; return { n: n, all: all, cut: rcut(all, w, function (r) { return G[r[0]][0]; }) }; });
      var cols = spec.stat && ["PTS", "REB", "AST"].indexOf(spec.stat) < 0 ? [spec.stat, "PTS", "REB", "AST"] : ["PTS", "REB", "AST", "FG_PCT", "FG3_PCT"];
      for (var k = 0; k < P.length; k++) {
        var x = P[k]; if (!x.cut.length) { html += '<p class="ask-sub">' + esc(x.n) + " hasn’t played " + esc(w.say || "") + ". His last game was " + esc(day(G[x.all[x.all.length - 1][0]][0])) + ".</p>"; continue; }
        x.s = rsum(box, x.cut); x.all = { s: rsum(box, x.all), rows: x.all };
      }
      P = P.filter(function (x) { return x.s; });
      if (!P.length) return { html: html, source: "players.html" };
      var span = function (x) { return w.days ? w.say : x.cut.length === 1 ? "in his last game" : "over his last " + x.cut.length + " games"; };
      var one = P[0];
      if (P.length === 1) {
        verdict = "<b>" + esc(one.n) + "</b> " + (spec.stat && ["PTS", "REB", "AST"].indexOf(spec.stat) < 0
          ? (/_PCT$/.test(spec.stat) ? "is at " + rfmt(rval(one.s, spec.stat), spec.stat) + " on " : "is averaging " + rfmt(rval(one.s, spec.stat), spec.stat) + " ") + esc(RSTAT[spec.stat]) + " " + esc(span(one)) + ", against " + rfmt(rval(one.all.s, spec.stat), spec.stat) + " for the season."
          : one.cut.length === 1 ? "had " + one.s.PTS + " points, " + one.s.REB + " rebounds and " + one.s.AST + " assists " + esc(w.days ? "on " + day(G[one.cut[0][0]][0]) : span(one)) + "."
          : "is averaging " + rfmt(rval(one.s, "PTS"), "PTS") + " points, " + rfmt(rval(one.s, "REB"), "REB") + " rebounds and " + rfmt(rval(one.s, "AST"), "AST") + " assists " + esc(span(one)) + ".");
        // "is his hot streak real or just luck" (Muse Rockets #9, Dec 29): split the jump into shooting (which tends to come
        // back toward a player's usual, more so on few attempts) and role (minutes, shots), which is what tends to stick
        if (/\b(real|luck|lucky|fluke|sustain|sustainable|crash|regress|keep (it|this) up|come back down|for real|legit)\b/i.test(String((extra && extra.question) || "")) && one.cut.length >= 3) {
          var from0 = one.cut[0][0], prev = one.all.rows.filter(function (r) { return r[0] < from0; });
          if (prev.length >= 5) {
            var A0 = one.s, B0 = rsum(box, prev), per = function (x, c) { return x[c] / x.G; }, pc = function (v) { return (v * 100).toFixed(0) + "%"; };
            var two = function (x) { var a = x.FGA - x.FG3A; return a > 0 ? (x.FGM - x.FG3M) / a : null; }, three = function (x) { return x.FG3A > 0 ? x.FG3M / x.FG3A : null; };
            var ts0 = rval(A0, "TS_PCT"), ts1 = rval(B0, "TS_PCT"), f0 = per(A0, "FGA"), f1 = per(B0, "FGA"), m0 = per(A0, "MIN"), m1 = per(B0, "MIN");
            var bits = [], t3 = three(A0), t3b = three(B0), t2 = two(A0), t2b = two(B0);
            if (t3 != null && t3b != null && Math.abs(t3 - t3b) >= 0.05) bits.push(pc(t3) + " from three on " + A0.FG3A + " attempts (" + pc(t3b) + " before)");
            if (t2 != null && t2b != null && Math.abs(t2 - t2b) >= 0.05) bits.push(pc(t2) + " on twos (" + pc(t2b) + " before)");
            var shootUp = ts0 != null && ts1 != null && ts0 - ts1 >= 0.04, roleUp = m0 - m1 >= 3 || f0 - f1 >= 2;
            var role = "His minutes (" + m0.toFixed(1) + " vs " + m1.toFixed(1) + ") and shots (" + f0.toFixed(1) + " vs " + f1.toFixed(1) + " a game) "
              + (roleUp ? "are up too, and a bigger role is the part that tends to last." : "have barely changed.");
            verdict += shootUp
              ? " Is it real? Mostly it's shooting: " + (bits.length ? bits.join(" and ") : "true shooting " + pc(ts0) + " vs " + pc(ts1) + " before") + ". " + role
                + " Shooting this far above his usual, on " + (A0.FGA < 120 ? "this few shots" : "this many games") + ", usually comes back toward his normal, so expect some cooling; Ask can't say when."
              : ts0 != null && ts1 != null && ts1 - ts0 >= 0.04 ? " He's actually shooting worse than before (true shooting " + pc(ts0) + " vs " + pc(ts1) + "). " + role
              : " His shooting is about his usual (true shooting " + pc(ts0) + " vs " + pc(ts1) + " before). " + role;
          }
        }
        verdict = verdict.replace(/ on (field goal|three-point|free throw) %/, " from $1 range").replace("field goal range", "the field").replace("three-point range", "three").replace("free throw range", "the line").replace(" on effective field goal %", " effective field goal").replace(" on true shooting", " true shooting");
        html += table(["Per game", w.days ? w.head : "Last " + one.cut.length, "Season"], ["MIN"].concat(cols).map(function (c) { return [esc(c === "PTS" ? "Points" : lcUp(RSTAT[c])), "<b>" + rfmt(rval(one.s, c), c) + "</b>", rfmt(rval(one.all.s, c), c)]; }).concat([["Games", one.s.G, one.all.s.G]]), true);
        var ix = function (c) { return box.indexOf(c) + 2; };
        html += table(["Date", "Game", "Pts", "Reb", "Ast", "3s"], one.cut.slice().reverse().slice(0, 20).map(function (r) {
          var g = G[r[0]], h = g[1] === r[1], u = link(g), t = (h ? "vs " : "@ ") + (h ? g[2] : g[1]); return [esc(day(g[0])), u ? '<a href="/' + esc(u) + '">' + esc(t) + "</a>" : esc(t), r[ix("PTS")], r[ix("REB")], r[ix("AST")], r[ix("FG3M")]]; }));
        var tm = teamGames(one.cut[one.cut.length - 1][1]), lastOwn = G[one.cut[one.cut.length - 1][0]][0], sat = tm.filter(function (g) { return g.date > lastOwn; }).length;
        if (sat > 1) html += '<p class="ask-sub">His last game was ' + esc(day(lastOwn)) + "; the " + esc(nm(one.cut[one.cut.length - 1][1])) + " have played " + sat + " since.</p>";
      } else {
        var bs = spec.stat || "PTS"; P.sort(function (a, b) { return rval(b.s, bs) - rval(a.s, bs); });
        verdict = "<b>" + esc(P[0].n) + "</b> has more " + esc(RSTAT[bs]) + " a game " + (w.days ? esc(w.say) : "over each player’s last " + w.n) + ": " + rfmt(rval(P[0].s, bs), bs) + " to " + rfmt(rval(P[1].s, bs), bs) + ".";
        if (/_PCT$/.test(bs)) verdict = "<b>" + esc(P[0].n) + "</b> is ahead in " + esc(RSTAT[bs]) + " " + (w.days ? esc(w.say) : "over each player’s last " + w.n) + ": " + rfmt(rval(P[0].s, bs), bs) + " to " + rfmt(rval(P[1].s, bs), bs) + ".";
        var bd = []; for (var q = 0; q < P.length; q++) bd.push([await nameLink(P[q].n), P[q].s.G].concat(cols.slice(0, 4).map(function (c) { return rfmt(rval(P[q].s, c), c); })));
        html += table(["Player", "Games"].concat(cols.slice(0, 4).map(function (c) { return lcUp(RSTAT[c]); })), bd);
      }
      if (none.length) html += '<p class="ask-sub">Hasn’t played this season: ' + esc(none.join(", ")) + ".</p>";
      return { verdict: verdict, html: html, source: P.length === 1 ? (await pages())[fold(one.n)] || "players.html" : "compare.html", follow: [other].concat(P.length === 1 ? [F(last(one.n) + "'s card", card(one.n))] : []) };
    }

    if (spec.stat) {                       // the league's (or a team's) leaders over each team's own last N games
      var st = spec.stat, vol = RVOL[st], ps = posSet(man, spec.positions), items = [], cache = {}, gone = outSet(spec);
      Object.keys(R.players).forEach(function (n) {
        var p = R.players[n], t = p.g[p.g.length - 1][1];
        if (leftOut(gone, t, n) || ((spec.teams || []).length && spec.teams.indexOf(t) < 0)) return;
        if ((spec.positions || []).length && !ps[p.pos]) return;
        var tw = cache[t] = cache[t] || rcut(teamGames(t), w, date); if (!tw.length) return;
        var from = tw[0].i, rows = p.g.filter(function (r) { return r[0] >= from; }), s = rsum(box, rows);
        if (rows.length < Math.max(1, tw.length / 2) || (vol && s[vol[0]] < vol[1] * tw.length)) return;
        items.push({ name: n, team: t, v: rval(s, st), g: rows.length, tn: tw.length, sv: rval(rsum(box, p.g.filter(function (r) { return r[0] < from; })), st), all: p.g.length });
      });
      // "who's hot and who's ice cold for us" (Muse Rockets #8, Dec 29): hot means above his own season, so both ends,
      // each against the player's season, instead of one list ranked by the raw number
      var hc = spec.direction === "both" || /\b(hot|cold|ice|streak|slump|heat(ing)? up)\b/i.test(String((extra && extra.question) || ""));
      if (hc) {
        var H = items.filter(function (x) { return x.v != null && x.sv != null && x.all > x.g; }).map(function (x) { return Object.assign(x, { d: x.v - x.sv }); }).sort(function (a, b) { return b.d - a.d; });
        if (H.length >= 2) {
          var pctS = /_PCT$/.test(st), dfm = function (d) { return (d >= 0 ? "+" : "\u2212") + (pctS ? (Math.abs(d) * 100).toFixed(1) : Math.abs(d).toFixed(1)); };
          for (var j = 0; j < H.length; j++) { H[j].link = await nameLink(H[j].name); H[j].label = rfmt(H[j].v, st) + " (before " + rfmt(H[j].sv, st) + ")"; }
          var hot = H.filter(function (x) { return x.d > 0; }).slice(0, 2), cold = H.slice().reverse().filter(function (x) { return x.d < 0; }).slice(0, 2);
          var nm2 = function (l) { return l.map(function (x) { return "<b>" + esc(x.name) + "</b> " + rfmt(x.v, st) + " (" + (x.d > 0 ? "up" : "down") + " from " + rfmt(x.sv, st) + ")"; }).join(" and "); };
          var span3 = w.days ? w.say : "over the last " + w.n + " games";
          return { verdict: (hot.length ? "Hottest " + esc(span3) + " in " + esc(RSTAT[st]) + ": " + nm2(hot) + "." : "No one is above his usual.") + (cold.length ? " Coldest: " + nm2(cold) + "." : ""),
            html: '<p class="ask-sub">' + esc(lcUp(RSTAT[st])) + " " + esc(span3) + ", against each player\u2019s games before that, hottest first. Players who played at least half of them" + (vol ? ", with " + vol[1] + "+ " + vol[2] + " a team game" : "") + ".</p>"
              + table(["Player", w.days ? w.head : "Last " + w.n, "Before", "Change"], H.slice(0, 15).map(function (x) { return [x.link, "<b>" + rfmt(x.v, st) + "</b>" + (x.g < x.tn ? '<div class="ask-sub">' + x.g + " of " + x.tn + " games</div>" : ""), rfmt(x.sv, st), dfm(x.d)]; }), true),
            source: "latest-games.html#hot-cold", follow: [other] };
        }
      }
      var dir = spec.direction === "bottom" ? 1 : -1; items = items.filter(function (x) { return x.v != null; }).sort(function (a, b) { return dir * (a.v - b.v) || b.g - a.g; });
      var top = items.slice(0, Math.min(spec.top_n || 10, 15)); if (!top.length) return { html: '<p class="ask-none">No one has played enough ' + esc(w.say || "over that stretch") + ".</p>", source: "stats.html" };
      for (var i = 0; i < top.length; i++) { top[i].link = await nameLink(top[i].name); top[i].label = rfmt(top[i].v, st);       // games played when he missed some (Muse, Dec 22)
        if (top[i].g < top[i].tn) top[i].sub = top[i].g + " of " + top[i].tn + " games"; }
      var span2 = w.days ? w.say : "over the last " + w.n + " games", low = spec.direction === "bottom";
      return { verdict: "<b>" + esc(top[0].name) + "</b> " + (low ? "is lowest in " + esc(RSTAT[st]) + " " + esc(span2) + " at " : (st === "TOV" ? "averages the most turnovers " : "leads in " + esc(RSTAT[st]) + " ") + esc(span2) + (st === "TOV" ? ", " : " at ")) + esc(top[0].label) + (top[1] ? ", then " + esc(top[1].name) + " at " + esc(top[1].label) : "") + ".",
        html: '<p class="ask-sub">' + (/_PCT$/.test(st) ? "" : "Per game. ") + (w.days ? "Games " + esc(w.say) : "Each team’s last " + w.n + " games") + "; players who played at least half of them" + (vol ? ", with " + vol[1] + "+ " + vol[2] + " a team game" : "") + ".</p>" + (await bars(top, { fmt: "num" }, false)), source: "stats.html", follow: [other] };
    }

    var ts = (spec.teams || []).length ? spec.teams : Object.keys(TEAMS).filter(function (t) { return !outSet(spec)[t] && teamGames(t).length; });
    var T = ts.map(function (t) { var all = teamGames(t); return { t: t, all: all, cut: rcut(all, w, date) }; }).filter(function (x) { return x.cut.length; });
    if (!T.length) return { html: '<p class="ask-none">No games for that team ' + esc(w.say || "yet") + ".</p>", source: "latest-games.html" };
    var over = function (x) { return w.days ? w.say : x.cut.length === 1 ? "in their last game" : "in their last " + x.cut.length + " games"; };
    if (T.length === 1) {
      var o = T[0], m = marg(o.cut), abs = Math.abs(m).toFixed(1), pf = o.cut.reduce(function (t, g) { return t + g.us; }, 0) / o.cut.length, pa = pf - m, run = 1, L = o.all;
      while (run < L.length && (L[L.length - 1 - run].d > 0) === (L[L.length - 1].d > 0)) run++;
      var g1 = o.cut[o.cut.length - 1];
      return { verdict: o.cut.length === 1 ? "The <b>" + esc(nm(o.t)) + "</b> " + (g1.d > 0 ? "beat" : "lost to") + " the " + esc(nm(g1.opp)) + " " + Math.max(g1.us, g1.them) + "–" + Math.min(g1.us, g1.them) + " on " + esc(day(g1.date)) + "."
          : "The <b>" + esc(nm(o.t)) + "</b> are " + rec(o.cut) + " " + esc(over(o)) + (abs === "0.0" ? ", scoring as much as they allow." : m > 0 ? ", outscoring teams by " + abs + " a game." : ", outscored by " + abs + " a game."),
        html: '<p class="ask-sub">' + (o.cut.length > 1 ? "Scoring " + pf.toFixed(1) + " a game, allowing " + pa.toFixed(1) + ". " : "") + "For the season: " + rec(o.all) + ", " + sgn(marg(o.all)) + " a game." + (run > 1 ? " They’ve " + (L[L.length - 1].d > 0 ? "won" : "lost") + " " + run + " straight." : "") + "</p>"
          + table(["Date", "Opponent", "Result"], o.cut.slice().reverse().slice(0, 20).map(function (g) { var r = (g.d > 0 ? "W " : "L ") + g.us + "–" + g.them; return [esc(day(g.date)), esc((g.home ? "vs " : "@ ") + nm(g.opp)), g.page ? '<a href="/' + esc(g.page) + '">' + esc(r) + "</a>" : esc(r)]; })),
        source: TEAM_FILE(o.t), follow: [other, F("Who's scoring most?", { fact: "recent", teams: [o.t], stat: "PTS", last_n: w.days ? null : w.n, last_days: w.days || null })] };
    }
    var streak = function (L) { var n = 1, z = L.length - 1; while (n < L.length && (L[z - n].d > 0) === (L[z].d > 0)) n++; return { n: n, w: L[z].d > 0 }; };
    T.forEach(function (x) { x.st = streak(x.all); });
    var runs = T.filter(function (x) { return x.st.w; }).sort(function (a, b) { return b.st.n - a.st.n; }), tied = runs.filter(function (x) { return x.st.n === runs[0].st.n; });
    var best = !(spec.teams || []).length && runs.length && runs[0].st.n > 1 ? '<p class="ask-sub"><b>Longest win streak right now:</b> ' + esc(tied.map(function (x) { return "the " + nm(x.t); }).join(" and ")) + ", " + runs[0].st.n + (tied.length > 1 ? " straight each." : " straight.") + "</p>" : "";
    var sq = ((extra && extra.question) || "").match(/\b(win(?:ning)?|los(?:ing|s)|)\s*streaks?\b/i);
    if (sq && !(spec.teams || []).length) {      // "longest win streak": ranked by the streak itself
      var lose = /^los/i.test(sq[1]), S1 = T.filter(function (x) { return x.st.w !== lose; }).sort(function (a, b) { return b.st.n - a.st.n || (lose ? -1 : 1) * (marg(b.all) - marg(a.all)); });
      if (S1.length) {
        var lead = S1.filter(function (x) { return x.st.n === S1[0].st.n; });
        return { verdict: (lead.length > 3 ? lead.length + " teams have" : lead.map(function (x) { return "The <b>" + esc(nm(x.t)) + "</b>"; }).join(" and ").replace(/ and The /g, " and the ") + " have") + (lose ? " lost " : " won ") + S1[0].st.n + (lead.length > 1 ? " straight each" : " straight") + ", the longest " + (lose ? "losing" : "win") + " streak right now.",
          own: true, html: table(["Team", lose ? "Losing streak" : "Win streak", "Last 10", "Season"], S1.slice(0, 10).map(function (x) { return [tl(x.t), String(x.st.n), rec(x.all.slice(-10)), rec(x.all)]; })), source: "standings.html" };
      }
    }
    T.sort(function (a, b) { var p = function (x) { return x.cut.filter(function (g) { return g.d > 0; }).length / x.cut.length; }; return (spec.direction === "bottom" ? -1 : 1) * (p(b) - p(a) || marg(b.cut) - marg(a.cut)); });
    if (!(spec.teams || []).length) T = T.slice(0, Math.min(spec.top_n || 10, 30));
    return { verdict: "The <b>" + esc(nm(T[0].t)) + "</b> " + (spec.direction === "bottom" ? "have the worst record " : (spec.teams || []).length ? "have been better " : "have the best record ") + (w.days ? esc(w.say) : "over the last " + w.n + " games") + ", " + rec(T[0].cut) + ".",
      html: best + table(["Team", "Record", "Margin", "Streak", "Season"], T.map(function (x) { return [tl(x.t), rec(x.cut), sgn(marg(x.cut)), (x.st.w ? "W" : "L") + x.st.n, rec(x.all)]; })) + '<p class="ask-sub">Margin is points per game. Ties in record go to the better margin.</p>', source: "standings.html", follow: [other] };
  };
  function lcUp(s) { return s.charAt(0).toUpperCase() + s.slice(1); }

  function ordinal(n) { var s = ["th", "st", "nd", "rd"], v = n % 100; return n + (s[(v - 20) % 10] || s[v] || s[0]); }

  function barFollow(man, spec) {
    var f = [], cur = Object.assign({}, spec, { explanation: "", substitute: false, title: "" });
    if (!(spec.positions || []).length) f.push(F("Just guards", Object.assign({}, cur, { positions: ["PG", "SG"] })));
    else f.push(F("All positions", Object.assign({}, cur, { positions: [] })));
    if ((spec.season || man.season) === man.season) {
      var y = +man.season.slice(0, 4) - 1, prev = y + "-" + String(y + 1).slice(2);
      f.push(F("Same for last season", Object.assign({}, cur, { season: prev })));
    }
    if (spec.stat && !/_PER36$/.test(spec.stat) && man.columns[spec.stat + "_PER36"]) f.push(F("Per 36 minutes", Object.assign({}, cur, { stat: spec.stat + "_PER36" })));
    return f.slice(0, 2);
  }

  // ---------- the answer ----------
  var HOW = {
    contracts: "Value is what his play should be worth over the rest of the deal, minus what he\u2019s owed. Worth starts from our player rating over the last three seasons (this one counts most, pulled toward average when the sample is small), adjusts for age, expected minutes and how often he\u2019s played lately, turns that into wins, and prices each win at what teams pay for one. It also counts the edge of holding his rights when the deal ends."
  }, HOWLINK = { contracts: "m-contracts" };
  var FAIR = /\b(fair(est|ly)?|perfectly paid|properly paid|paid right|right price|accurately paid|appropriately paid|exactly what (he|they)(\W?s| is| are) worth|(value|valued|gap)( is| of| at| around| near| close to)* (0|zero)|(at|near|around|close to) (0|zero)( value)?|break(s|ing)? even|even money)\b/i;
  async function render(spec, extra) {
    var man = await get("manifest.json"), out;
    if (spec.chart === "none" || spec.chart === "clarify") out = { html: "" };
    else if (spec.chart === "fact") out = await (FACT[spec.fact] || function () { return { html: '<p class="ask-none">That isn’t something Ask can look up yet.</p>' }; })(man, spec, extra);
    else out = await (DRAW[spec.chart] || function () { return { html: '<p class="ask-none">That chart isn’t ready yet.</p>' }; })(man, spec, extra);
    // "who would we lose to" / "who would we face" (Dec 27, Muse): the likely first-round opponent by projected seed, and the conference favorite
    if (spec.chart === "fact" && spec.fact === "standings" && (spec.teams || []).length === 1 && out && out.verdict
        && /\b(lose to|face|play in the (first|1st) round|first round|1st round|matchup|match up|opponent|who would (we|they) (even )?(play|get|lose))\b/i.test(String((extra && extra.question) || ""))) {
      try {
        var SA = await get("f/standings.json"), me1 = SA.filter(function (x) { return x.TEAM === spec.teams[0]; })[0];
        var cf = SA.filter(function (x) { return x.CONF === me1.CONF; }).sort(function (a, b) { return b.PROJ_W - a.PROJ_W; }), seed = cf.indexOf(me1) + 1;
        var nmT = function (r) { return esc(TEAMS[r.TEAM] || r.TEAM); }, favC = cf.slice().sort(function (a, b) { return (b.WIN_CONF || 0) - (a.WIN_CONF || 0); })[0];
        var opp = seed >= 1 && seed <= 8 ? cf[8 - seed] : null;
        var mline = seed <= 6 ? " By projected wins they\u2019d be the " + ordinal(seed) + " seed in the " + esc(me1.CONF) + ", facing the " + nmT(opp) + " (" + ordinal(9 - seed) + ", " + Math.round(opp.PROJ_W) + " projected wins) in the first round."
          : seed <= 10 ? " By projected wins they\u2019d be " + ordinal(seed) + " in the " + esc(me1.CONF) + ", in the play-in." : " By projected wins they\u2019d be " + ordinal(seed) + " in the " + esc(me1.CONF) + ", out of the play-in.";
        if (favC && favC.TEAM !== me1.TEAM) mline += " The " + esc(me1.CONF) + "\u2019s favorite is the " + nmT(favC) + " (" + pct(favC.WIN_CONF) + " to reach the Finals), the team most likely to end their run.";
        out = Object.assign({}, out, { verdict: out.verdict + mline + " Seeds move a lot before April." });
      } catch (e) {}
    }
    // a position filter on a player chart says so, or the missing names look like a mistake (Dec 27: "best scorer that's not a guard")
    if (/^player_/.test(spec.chart) && (spec.positions || []).length && out && out.html && out.html.indexOf(posWords(spec.positions)) < 0)
      out = Object.assign({}, out, { html: '<p class="ask-sub">' + esc(posWords(spec.positions).replace(/^./, function (c) { return c.toUpperCase(); })) + ", by NBA.com's listed position.</p>" + out.html });
    var through = out.asof || (extra && extra.through) || man.through;
    var src = out.source ? ' · <a class="ask-src" href="/' + esc(out.source) + '">See it on the site</a>' : "";
    // past voting isn't our number or tied to a game date: name where it comes from instead
    var foot = spec.chart === "none" || spec.chart === "clarify" ? "" : out.credit ? '<div class="ask-meta">' + esc(out.credit) + "</div>"
      : '<div class="ask-meta">' + (out.asof && !out.game ? "As of " : "Games through ") + esc(day(through)) + src + "</div>";
    var opts = spec.chart === "clarify" ? (spec.options || []).slice(0, 4) : [];
    if (opts.length) {
      try {
        var bio = await get("f/bio.json"), tm = {}; bio.forEach(function (b) { tm[fold(b.player)] = b.team; });
        opts = opts.map(function (o) { var t = tm[fold(o)]; return t && o.indexOf("(") < 0 ? o + " (" + t + ")" : o; });
      } catch (e) {}
    }
    var left = spec.chart !== "none" && spec.chart !== "clarify" && (spec.leave_out || []).length ? '<p class="ask-sub">Leaving out ' + esc(spec.leave_out.map(function (x) { return TEAMS[x] ? "the " + TEAMS[x] : x; }).join(", ")) + ".</p>" : "";
    // "how is X calculated?": the method first, in our words, with the link; the data after (Dec 25: "How is value
    // calculated" opened with "Jaren Jackson Jr. is the worst value")
    var qh = String((extra && extra.question) || "");
    if (/^\s*(how|what)\b/i.test(qh) && /\b(calculat|comput|work|measur|determin|figure|defin|come up|get (that|this|these))/i.test(qh) && !(spec.players || []).length && HOW[spec.fact]) {
      out.verdict = HOW[spec.fact] + ' <a href="/method.html#' + HOWLINK[spec.fact] + '">Full method</a>.'; out.why = ""; spec = Object.assign({}, spec, { explanation: "" });
    }
    // a stand-in: the limitation comes first and can't be missed, then the answer
    var lead = spec.substitute && spec.explanation ? '<p class="ask-standin"><b>Not exactly what you asked.</b> ' + esc(spec.explanation) + "</p>" : "";
    // "what's a hockey assist?" (Dec 26): the meaning first, then the leaders
    if (!lead && spec.explanation && !out.own && /^\s*(what(?:'|\u2019)?s|what is|what are|whats|define|meaning of|what does)\b/i.test(qh) && !(spec.players || []).length && !(spec.teams || []).length) {
      lead = '<p class="ask-verdict">' + esc(spec.explanation) + "</p>"; spec = Object.assign({}, spec, { explanation: "" });
      if (out.verdict) { out = Object.assign({}, out, { verdict: "", why: "" , html: '<p class="ask-sub">' + out.verdict + "</p>" + out.html }); }
    }
    return { html: lead + (out.verdict ? '<p class="ask-verdict">' + out.verdict + (out.why ? ' <span class="ask-why">' + out.why + "</span>" : "") + "</p>" : "") + (!lead && spec.explanation && !out.own ? '<p class="ask-exp">' + esc(spec.explanation) + "</p>" : "") + left + out.html + foot,
      follow: (out.follow || []).map(function (x) { return typeof x === "string" ? F(x, null) : x; }), options: opts };
  }

  var CSS = ".ask-msg.ans{max-width:100%;width:100%;box-sizing:border-box;white-space:normal;padding:12px 13px}"
    + ".ask-exp{margin:0 0 10px!important;color:#A3A8B2;font-size:13px}.ask-sub{font-size:12.5px;color:#8B91A0;margin:6px 0 8px!important}.ask-dim{color:#7C828D}"
    + ".ask-none{color:#A3A8B2;margin:4px 0!important}.ask-meta{margin-top:10px;font-size:11.5px;color:#7C828D}.ask-meta a,.ask-more{color:#A3A8B2;text-decoration:underline}"
    + ".ab-row{display:grid;grid-template-columns:20px minmax(0,1fr) auto;gap:2px 8px;align-items:baseline;padding:4px 0}"
    + ".ab-n{font:500 11px 'JetBrains Mono',monospace;color:#7C828D}.ab-who{min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:#EEF0F3}"
    + ".ab-who a,.acard a,.at a{color:#EEF0F3;text-decoration:none;border-bottom:1px solid #3A3F4B}.ab-who a:hover{border-color:var(--ask)}"
    + ".ab-tm{font-size:11px;color:#7C828D;letter-spacing:.04em}.ab-s{display:block;font-size:11.5px;color:#8B91A0;line-height:1.3}.ab-v{font:500 12.5px 'JetBrains Mono',monospace;color:#EEF0F3;text-align:right}"
    + ".ab-bar{grid-column:2/4;position:relative;height:5px;background:#23262D;border-radius:3px;overflow:hidden}.ab-bar i{position:absolute;top:0;display:block;height:100%;border-radius:3px;background:linear-gradient(90deg,var(--ask),var(--ask2))}"
    + ".ab-hl .ab-who,.ab-hl .ab-v{color:#fff;font-weight:700}.ab-hl .ab-bar i{background:var(--ask2)}"
    + ".ab-bar b{position:absolute;top:-2px;bottom:-2px;width:1px;background:#7C828D}"
    + ".ab-dot{grid-column:2/4;position:relative;height:10px;border-top:1px solid #2A2E37;margin-top:4px}.ab-dot i{position:absolute;top:-5px;width:9px;height:9px;margin-left:-4.5px;border-radius:50%;background:var(--ask);box-shadow:0 0 0 2px #1A1D24}"
    + ".ab-dot b{position:absolute;top:-6px;height:11px;width:1px;background:#7C828D}"
    + ".ab-scale{position:relative;display:flex;justify-content:space-between;margin:2px 0 0 28px;font-size:11px;color:#7C828D;height:14px}.ab-avg{position:absolute;transform:translateX(-50%);white-space:nowrap}"
    + ".akv .hl{color:#fff;font-weight:600}.akv dd.hl{color:#fff}"
    + ".ask-standin{margin:0 0 10px!important;padding:8px 10px;border-left:3px solid #F6AD55;background:rgba(246,173,85,.08);border-radius:4px;color:#EEF0F3;font-size:13.5px}.ask-standin b{color:#F6AD55}"
    + ".ab-x{display:none!important}.all>.ab-x,.all .ab-x{display:grid!important}.all tr.ab-x{display:table-row!important}"
    + ".ask-all{margin-top:6px;background:none;border:1px solid #2A2E37;color:#A3A8B2;border-radius:999px;padding:4px 11px;font:inherit;font-size:12px;cursor:pointer}"
    + ".ask-verdict{margin:0 0 8px!important;font-size:15px;color:#EEF0F3;line-height:1.4}.ask-verdict b{color:#fff}.ask-why{color:#C4C8D0}"
    + ".as{width:100%;height:auto;display:block}.as text{font:10.5px Inter,system-ui,sans-serif;fill:#8B91A0}.as .g{stroke:#262A33}.as .al{fill:#A3A8B2}"
    + ".as .d{fill:#6EA8FF;opacity:.45}.as .d.hl{opacity:1;fill:#A78BFA;stroke:#12141A;stroke-width:1.5}.as .lb{fill:#EEF0F3;font-size:11px}"
    + ".as-y{font-size:11px;color:#A3A8B2;margin:2px 0 2px}.as-leg{display:flex;flex-wrap:wrap;gap:6px 14px;font-size:12px;color:#EEF0F3;margin-top:6px}"
    + ".as-leg i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px;vertical-align:-1px}"
    + ".acard{padding:8px 0;border-top:1px solid #262A33}.acard:first-of-type{border-top:0}"
    + ".atw{overflow-x:auto;-webkit-overflow-scrolling:touch;max-width:100%}.atw .at{min-width:100%}"
    + ".ask-msg.ans{min-width:0;overflow-wrap:anywhere}.ask-msg.ans>*{max-width:100%;box-sizing:border-box}.ask-msg.ans svg,.ask-msg.ans img{max-width:100%;height:auto}.akv dd{min-width:0}.ask-list{margin:6px 0 6px 18px;padding:0}.ask-list li{margin:4px 0;line-height:1.4}"
    + ".at.alu td:first-child{min-width:110px;line-height:1.35}.at.alu td:not(:first-child),.at.alu th:not(:first-child){text-align:right;white-space:nowrap}"
    + ".ab-cmp{display:grid;grid-template-columns:minmax(0,1.3fr) 1fr 1fr;gap:10px;padding:4px 0;font-size:13.5px;border-bottom:1px solid #22252C}.ab-cmp:last-child{border-bottom:0}.ab-cmp span:first-child{color:#8B91A0}.ab-cmp span,.ab-cmp b{color:#EEF0F3;font-variant-numeric:tabular-nums}.ab-cmp b{font-weight:600}"
    + ".akv{display:grid;grid-template-columns:auto 1fr;gap:3px 12px;margin:6px 0 0;font-size:13.5px}.akv dt{color:#8B91A0}.akv dd{margin:0;color:#EEF0F3}"
    + ".at{width:100%;border-collapse:collapse;font-size:13px}.at td,.at th{padding:5px 8px 5px 0;border-top:1px solid #262A33;text-align:left;vertical-align:top}"
    + ".at th{color:#7C828D;font-size:10.5px;font-weight:500;text-transform:uppercase;letter-spacing:.06em;border-top:0}.at td{color:#EEF0F3}"
    + ".at th,.at td{overflow-wrap:normal;word-wrap:normal;word-break:normal}"   // the bubble breaks words anywhere; tables break only between words (Dec 27: RAN/K, NY/K on phones)
    + ".ask-follow{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0 0}.ask-follow button{background:#1A1D24;color:#EEF0F3;border:1px solid #2E3340;border-radius:999px;padding:6px 11px;font:13px Inter,system-ui,sans-serif;cursor:pointer}"
    + ".ask-follow button:hover{border-color:var(--ask)}"
    + ".ask-tlink{background:none;border:0;padding:0;margin:0;color:var(--ask);font:inherit;text-align:left;cursor:pointer;text-decoration:underline;text-underline-offset:3px}"
    + ".ask-share{display:block;margin-top:8px;background:none;border:0;color:#7C8290;font:inherit;font-size:12px;cursor:pointer;padding:2px 0}.ask-share:hover{color:#EEF0F3}";
  var st = document.createElement("style"); st.textContent = CSS; document.head.appendChild(st);

  async function byName(text) {
    var t = fold(text).replace(/[?!,]/g, " ").replace(/\b(stats|statistics|numbers|card)\b/g, " ").replace(/\s+/g, " ").trim();
    if (!t || t.split(" ").length > 4 || /\d/.test(t)) return null;
    var bio = await get("f/bio.json"), ranked = {};
    (await get("f/players.json")).forEach(function (r) { ranked[fold(r.Player)] = r.Player; });
    var full = bio.filter(function (b) { return fold(b.player) === t; });
    var hits = full.length ? full : bio.filter(function (b) { return fold(last(b.player)) === t; });
    if (!hits.length && t.indexOf(" ") < 0) hits = bio.filter(function (b) { return fold(b.player).split(" ")[0] === t; });
    if (!hits.length) return null;
    if (hits.length === 1) return ranked[fold(hits[0].player)] ? { spec: Object.assign({}, BLANK, card(hits[0].player)) } : null;
    hits.sort(function (a, b) { return (ranked[fold(b.player)] ? 1 : 0) - (ranked[fold(a.player)] ? 1 : 0); });
    return { spec: Object.assign({}, BLANK, { chart: "clarify", explanation: "There's more than one " + text.trim().replace(/\?$/, "") + ". Which one did you mean?" }),
      choices: hits.slice(0, 4).map(function (b) { return F(b.player + " (" + b.team + ")", card(b.player)); }) };
  }
  function warm() { get("f/bio.json"); get("f/players.json"); get("manifest.json"); }
  // ---------- common questions the page can read by itself: instant, free, no Claude call ----------
  // Only a whole-question match counts, and only when every name is certain. Anything else returns null and goes to the model.
  var AWARD_SAID = [["MVP", "mvp|most valuable player"], ["Defensive Player of the Year", "dpoy|defensive player of the year"], ["Rookie of the Year", "roty|roy|rookie of the year"],
    ["Most Improved", "mip|most improved player|most improved"], ["Sixth Man of the Year", "smoy|6moy|6th man of the year|sixth man of the year|sixth man"],
    ["Coach of the Year", "coy|coach of the year"], ["Clutch Player of the Year", "cpoy|clutch player of the year"]];
  var NICK = { curry: "Stephen Curry", sga: "Shai Gilgeous-Alexander", shai: "Shai Gilgeous-Alexander", wemby: "Victor Wembanyama", steph: "Stephen Curry", kd: "Kevin Durant", bron: "LeBron James", lebron: "LeBron James",
    giannis: "Giannis Antetokounmpo", luka: "Luka Dončić", kat: "Karl-Anthony Towns", jokic: "Nikola Jokić", kawhi: "Kawhi Leonard", kyrie: "Kyrie Irving", embiid: "Joel Embiid" };
  function awardSaid(t) { for (var i = 0; i < AWARD_SAID.length; i++) if (new RegExp("^(?:the )?(?:" + AWARD_SAID[i][1] + ")(?: award| race)?$").test(t)) return AWARD_SAID[i][0]; return null; }
  var CITY_RX = /^(?:atlanta|boston|brooklyn|charlotte|chicago|cleveland|dallas|denver|detroit|golden state|houston|indiana|los angeles|la|l a|memphis|miami|milwaukee|minnesota|new orleans|new york|ny|oklahoma city|orlando|philadelphia|philly|phoenix|portland|sacramento|san antonio|toronto|utah|washington) /;
  function teamSaid(t) { t = t.replace(/^the /, ""); for (var c in TEAMS) if (fold(TEAMS[c]) === t) return c; return t === "sixers" ? "PHI" : t === "blazers" ? "POR" : t === "wolves" ? "MIN" : t === "mavs" ? "DAL" : t === "cavs" ? "CLE" : null; }
  function whoSaid(bio, t) {               // one player for sure, else null
    var nick = NICK[t] && fold(NICK[t]);
    var hit = bio.filter(function (b) { return fold(b.player) === (nick || t); });
    if (!hit.length && !nick) hit = bio.filter(function (b) { return fold(last(b.player)) === t; });
    if (!hit.length && !nick && t.indexOf(" ") < 0) hit = bio.filter(function (b) { return fold(b.player).split(" ")[0] === t; });
    return hit.length === 1 ? hit[0].player : null;
  }
  // a team named anywhere in the question, by nickname ("the grizzlies", "76ers", "sixers"); null if none or two
  function teamIn(t) {
    var al = { sixers: "PHI", blazers: "POR", wolves: "MIN", mavs: "DAL", cavs: "CLE", okc: "OKC", nola: "NOP" }, hit = {};
    for (var c in TEAMS) if (new RegExp("\\b" + fold(TEAMS[c]) + "\\b").test(t)) hit[c] = 1;
    for (var k in al) if (new RegExp("\\b" + k + "\\b").test(t)) hit[al[k]] = 1;
    var ks = Object.keys(hit); return ks.length === 1 ? ks[0] : null;
  }
  // undefined: not a contract question, carry on. null: one, but not sure enough, so the model takes it.
  async function tradeRoute(t, S) {
    if (!/\b(for|trade|traded|swap|deal|to get)\b/.test(t) && !/^(?:what (?:would|will|does|do) it take|how (?:do|could|can|would|should) (?:i|we|u|you) (?:get|land|acquire))\b/.test(t)) return null;
    var bio = await get("f/bio.json"), m, x;
    var names = function (s) {          // "trae young and dyson daniels" -> ["Trae Young", "Dyson Daniels"], or null
      var out = [], parts = s.replace(/^(?:the |a |an )/, "").split(/\s*(?:,|\band\b|&|\+|\bplus\b)\s*/).filter(Boolean);
      for (var i = 0; i < parts.length; i++) {
        var n0 = parts[i].replace(/^(?:the |a )/, ""), w = whoSaid(bio, n0), sp = n0.split(" ");
        // "jimmy butler" -> Jimmy Butler III, "steph curry" -> Stephen Curry (a nickname and the right last name)
        for (var j = 0; !w && j < 4; j++) w = whoSaid(bio, n0 + [" jr", " ii", " iii", " sr"][j]);
        if (!w && sp.length === 2 && NICK[sp[0]] && fold(last(NICK[sp[0]])) === sp[1]) w = NICK[sp[0]];
        if (!w) return null; out.push(w);
      }
      return out.length ? out : null;
    };
    var team = function (s) { return teamSaid(s.replace(/^the /, "")); };
    var idea = function (who, teams, up) { return S({ chart: "fact", fact: "trade", players: who, teams: teams || [], intent: "suggest", stat: up ? "UPGRADE" : null }); };
    var poss = function (s) { return names(s) || names(s.replace(/s$/, "")); };    // "porzingis' salary" / "porzingiss salary"
    // the best player back for someone's salary (Dec 26): "who should the warriors trade for using porzingis salary",
    // "best player the warriors can get for porzingis", "what can the warriors get for porzingis contract"
    if ((m = t.match(/^(?:who|what) (?:should|could|can|would|might) (?:the )?(.+?) (?:trade for|get|go after|target|acquire|go get)(?: back)? (?:with|using|for|by trading|in exchange for)(?: the)? (.+?)(?: (?:salary|contract|expiring|deal|money|expiring contract|expiring deal))?$/)) && team(m[1]) && (x = poss(m[2])))
      return idea(x, [], true);
    if ((m = t.match(/^(?:the )?best (?:player|guy|upgrade) (?:the )?(.+?) (?:can|could) (?:get|trade for)(?: back)? (?:for|with|using)(?: the)? (.+?)(?: (?:salary|contract|expiring|deal))?$/)) && team(m[1]) && (x = poss(m[2])))
      return idea(x, [], true);
    if ((m = t.match(/^(?:trade |use )(?:the )?(.+?)(?: salary| contract| expiring)? (?:for|as) (?:an |a )?(?:upgrade|better player|salary match)$/)) && (x = poss(m[1]))) return idea(x, [], true);
    // getting a player with no team named (Dec 26: "if i do a swap for jalen smith who should i trade" got his profile):
    // ask which team, with buttons for the team they follow and for our best idea from any team
    var acq = function (x) {
      var nm = x.join(" and "), my = null, ch = [], own = {};
      bio.forEach(function (b) { if (x.indexOf(b.player) >= 0) own[b.team] = 1; });
      try { my = window.localStorage.getItem("nbn_team"); } catch (e) {}
      if (my && TEAMS[my] && !own[my]) ch.push(F("The " + TEAMS[my], idea(x, [my]).spec));
      ch.push(F("Any team: our best idea", idea(x, []).spec));
      return { spec: Object.assign({}, BLANK, { chart: "clarify", explanation: "Which team is trading for " + nm + "? Name it and we’ll find a deal, like “what would the Lakers give for " + nm + "”." }), choices: ch };
    };
    if ((m = t.match(/^what (?:would|will|does|do) it take (?:for (?:me |us )?)?to (?:get|trade for|land|acquire|bring in) (.+?)$/)
        || t.match(/^(?:if (?:i|we|u) (?:do|did|make|made|want|wanted) (?:a |to )?|(?:i|we) (?:want|wanna|would like) (?:to )?(?:do |make )?(?:a )?)?(?:swap|trade|deal)(?: for)? (.+?)[, ]+who (?:should|would|could|do) (?:i|we|u|you) (?:trade|give|give up|send|offer)(?: up| away)?$/)
        || t.match(/^who (?:should|would|could|do) (?:i|we|u|you) (?:trade|give up|give|send|offer)(?: up)? (?:for|to get) (.+?)$/)
        || t.match(/^how (?:do|could|can|would|should) (?:i|we|u|you) (?:trade for|get|land|acquire) (.+?)$/)
        || t.match(/^trade for (.+?)$/)
        || t.match(/^(?:who|what) (?:should|would|could|do) (?:i|we|u) (?:trade|give|give up|send|offer)(?: up| away)? (?:to (?:get|land)|for) (.+?)$/)) && (x = names(m[1]) || names(m[1].replace(/ (?:for|to|on) (?:the )?[a-z0-9]+(?: [a-z]+)?$/, "")))) {
      var tm0 = teamIn(t);
      return tm0 ? idea(x, [tm0]) : acq(x);
    }
    // ideas first: their wording would otherwise read as a swap ("what could the hawks get for trae young")
    if ((m = t.match(/^(?:give me |make |build |suggest |do you have |got |any |whats |what is |find )?(?:me )?(?:a |an |good |your )?(?:good |fair )?trade(?: ideas?| suggestions?)? (?:for|involving|with|around) (.+?)(?: to (?:the )?(.+?))?$/)) && (x = names(m[1])))
      return idea(x, m[2] && team(m[2]) ? [team(m[2])] : []);
    if ((m = t.match(/^(?:what|who) (?:could|can|would|should|might) (?:the )?(.+?) get(?: back)? for (.+?)$/)) && team(m[1]) && (x = names(m[2]))) return idea(x, [], true);
    if ((m = t.match(/^(?:where|who) (?:should|could|would|can) (.+?) (?:be traded|get traded|go|be dealt)(?: to)?$/)) && (x = names(m[1]))) return idea(x, []);
    if ((m = t.match(/^(?:(?:what|who) (?:would|should|could|can) )?(?:the )?(.+?) (?:give up|trade|send|offer)(?: up)? (?:for|to get) (.+?)$/)) && team(m[1]) && (x = names(m[2]))) return idea(x, [team(m[1])]);
    if ((m = t.match(/^(?:should|could|can|would) (?:the )?(.+?) (?:trade for|go after|get) (.+?)$/)) && team(m[1]) && (x = names(m[2]))) return idea(x, [team(m[1])]);
    if ((m = t.match(/^trade (.+?)(?: to (?:the )?(.+?))?$/)) && (x = names(m[1])) && (!m[2] || team(m[2]))) return idea(x, m[2] ? [team(m[2])] : []);
    // a visitor's own swap: one side "for" the other
    var body = t.replace(/^(?:would you do |would you |is |was |grade |rate |judge |how about |what about |what do you think (?:of|about) |thoughts on |who wins |who wins the |who won |do you like )/, "")
      .replace(/^(?:a |an |the |this )?(?:trade|swap|deal)(?: of)?:? /, "")
      .replace(/ (?:a )?(?:trade|swap|deal)$/, "")
      .replace(/ (?:fair|good|bad|even|worth it|smart|dumb|realistic|a win|a good (?:trade|deal)|a fair (?:trade|deal)|a bad (?:trade|deal)|work|make sense|good for (?:both|either) (?:teams|sides)|for (?:both|either) (?:teams|sides))$/, "")
      .replace(/ (?:straight up|even up|1 for 1|one for one)$/, "").trim();
    if ((m = body.match(/^(.+?) (?:for|4) (.+)$/))) {
      var a = names(m[1]), b = names(m[2]);
      if (a && b && !a.some(function (n) { return b.indexOf(n) >= 0; })) return S({ chart: "fact", fact: "trade", players: a.concat(b), intent: "yes_no" });
    }
    return null;
  }
  async function contractRoute(t, S0) {
    // "without rookie deals" / "rookie contracts only" (Dec 26): the Contracts page's "Hide rookie deals" box, as a filter
    var rk = null, S = S0;
    t = t.replace(/\s*\b(?:(without|excluding|exclude|except|minus|no|not counting|hide|hiding|leaving out|leave out|non|other than)[ -](?:the |any )?|(only |just ))?rookie(?:[ -]scale)? (?:deals?|contracts?)(?: only)?\b/, function (all, neg, only) { rk = neg ? 0 : 1; return " \u0001 "; })
      .replace(/\s*\bnon[ -]?rookie (deals?|contracts?)\b/, function (all, w) { rk = 0; return " \u0001 "; });
    t = t.replace(/\u0001/, /\b(contracts?|deals?)\b/.test(t.replace(/\u0001/g, "")) ? "" : "contracts").replace(/\u0001/g, "").replace(/\s+/g, " ").trim();
    if (rk !== null) {
      if (!/\b(best|worst|top|bottom|teams?|overpaid|underpaid)\b/.test(t)) t = "best " + t;
      S = function (o) { o.filters = (o.filters || []).concat([{ column: "ROOKIE", op: "==", value: rk }]);
        o.explanation = rk ? "Rookie deals only, the ones the Contracts page\u2019s \u201cHide rookie deals\u201d box hides." : "Leaving out rookie deals, as the Contracts page\u2019s \u201cHide rookie deals\u201d box does."; return S0(o); };
    }
    if (/\b(picks?|trades?|traded|swap)\b/.test(t) || /\b(that|this|the|our|their) deal\b/.test(t) && /\b(fair|even|add|adding)\b/.test(t)) return undefined;   // Dec 26: "add picks to that deal to make it fair" got the fairest contracts
    var onPage = typeof location !== "undefined" && /contracts/.test(location.pathname || "");
    var about = /\bworth (it|the money|his|their)\b|^is .+ worth$/.test(t) || FAIR.test(t) && /\b(paid|contracts?|deals?|price|value|valued)\b/.test(t) || /\b(contracts?|deals?|overpaid|underpaid|over paid|under paid|salary|salaries)\b/.test(t) || /\bvalue\b/.test(t) && /\b(contract|best|worst|top|bottom|team|teams)\b/.test(t);
    if (!about && !onPage) return undefined;
    if (/^(why|how|when|should|would|could|can)\b/.test(t) || /\b(trade|sign|extension|extend|cap space|next year|free agen)/.test(t)) return about ? null : undefined;
    var dir = /\b(worst|bottom|overpaid|over paid|least|negative|terrible)\b/.test(t) ? "bottom" : "top";
    var team = teamIn(t);
    // "but all the other wizards are positive?" on the Contracts page: that team's list, which answers it first (Dec 27; went to the model, $0.24)
    if (team && /\b(positive|negative|in the (?:green|red)|under ?water)\b/.test(t) && /\b(all|every|everyone|everybody|any|anyone|anybody|rest|others?|whole)\b/.test(t) && !/\b(net|rating|plus minus|record)\b/.test(t))
      return S({ chart: "fact", fact: "contracts", teams: [team], intent: "lookup" });
    // team totals: "which team has the best contracts", "where do the grizzlies rank in team contract value"
    if (/\b(teams?|franchises?)\b/.test(t) && about && !/\broster\b/.test(t))
      return S({ chart: "fact", fact: "contracts", direction: dir, intent: "rank", teams: team ? [team] : [] });
    var bio = await get("f/bio.json"), con = await get("f/contracts.json"), m, who = null;
    // the contract data spells some names without accents ("Dennis Schroder" vs the bio's "Dennis Schröder"), so match folded
    var conName = function (n) { var f = fold(n), r = con.filter(function (x) { return fold(x.Player) === f; })[0]; return r ? r.Player : null; };
    var has = function (n) { return !!conName(n); };
    // one player: "is trae young worth his contract", "jaren jackson jr contract", "is wemby the best contract in the nba"
    if ((m = t.match(/^is (.+?) (?:contract |deal )?(?:worth(?: it| the money| (?:his|is|hes|he) (?:contract|deal|money)| their (?:contract|deal))?|overpaid|over paid|underpaid|under paid|a (?:good|bad|great|fair|terrible|awful|negative) (?:contract|deal|value)|(?:the|a) (?:best|worst) (?:contract|deal|value)(?: in the (?:league|nba))?)$/)) ||
        (m = t.match(/^(?:tell me about |what about |how about |whats |what is |show me |break down |explain )?(?:the )?(.+?) (?:contract|deal|contract value|salary)(?: like)?$/)))
      who = whoSaid(bio, m[1]) || whoSaid(bio, m[1].replace(/s$/, ""));
    // on the Contracts page, "what about Malik Monk" after a contract answer means his contract (Dec 25, a Kings fan's run)
    if (!who && onPage && (m = t.match(/^(?:what|how) about (.+?)$/))) who = whoSaid(bio, m[1]);
    if (who) return has(who) ? S({ chart: "fact", fact: "contracts", players: [conName(who)], intent: /^is /.test(t) ? "yes_no" : "lookup" }) : null;
    if (m && !teamIn(m[1])) return null;
    // one team's list: "grizzlies contracts", "show me every 76ers contract", "show all 76ers", or just "okc" on the Contracts page
    // only the team's name may be left once the filler is gone, so "are the heat contenders" never lands here
    var rest = t.replace(/^(?:show (?:me )?|list |give me |rank |sort |order |tell me about |what about |how about )?(?:all |every )?(?:of )?(?:the )?/, "").replace(/^(?:only |just )/, "").replace(/ (?:only|please|team|roster)$/, "").replace(/ (?:contracts?|deals?|salaries|salary|contract values?|contract (?:numbers|details|info|breakdown)|cap sheet|payroll)$/, "");
    // Dec 27: "rank all the contract on the hornets" -> "hornets"; "every lakers player" -> "lakers"; a city in front
    // ("charlotte hornets", "los angeles lakers", "golden state warriors") goes, as long as a team's name is left
    rest = rest.replace(/^(?:contracts?|deals?|salaries|players?) (?:on|for|of|from) (?:the )?/, "").replace(/ (?:players?|guys)(?: contracts?| deals?)?$/, "");
    var city = rest.replace(CITY_RX, "");
    if (city !== rest && city && teamSaid(city)) rest = city;
    // fold drops the apostrophe, so "OKC’s contracts" arrives as "okcs" (Dec 25)
    var isTeam = function (x) { return teamSaid(x) || { okc: 1, nola: 1, "trail blazers": 1 }[x]; };
    if (!isTeam(rest) && /s$/.test(rest) && isTeam(rest.slice(0, -1))) { rest = rest.slice(0, -1); team = team || teamIn(rest); }
    if (team && isTeam(rest))
      return S({ chart: "fact", fact: "contracts", teams: [team], intent: "lookup" });
    // fairest deals: "who's the most perfectly paid", "fairest contracts", "most fairly paid on the knicks"
    if (FAIR.test(t) && !who) return S({ chart: "fact", fact: "contracts", intent: "rank", top_n: 10, teams: team ? [team] : [] });
    // the league list: "best contracts", "top 10 value", "worst contract in the nba", "who has the best contract value in the league"
    if (!team && (m = t.match(/^(?:who has |who are |what are |show me |show |list )?(?:the )?(?:(best|top|worst|bottom|most overpaid|most underpaid|biggest)(?: (\d{1,2}))? )(?:contracts?|deals?|value|contract values?|values)(?: in the (?:league|nba)| right now| this season)?$/))) {
      var k = m[2] ? Math.max(3, Math.min(25, +m[2])) : 10;
      return S({ chart: "fact", fact: "contracts", direction: /worst|bottom|overpaid/.test(m[1]) ? "bottom" : "top", top_n: k, intent: "rank" });
    }
    return about ? null : undefined;
  }
  async function route(text) {
    // fold drops apostrophes, so a possessive ("Wemby's last 5 games") comes off first
    var t = fold(String(text).replace(/['’]s(?= (?:(?:stats|numbers) )?(?:(?:over|in) )?(?:(?:the|his) )?(?:last|past) )/gi, "")).replace(/[?!]+\s*$/, "").replace(/,/g, " ").replace(/\s+/g, " ").trim(), m, a;
    if (!t || t.length > 90) return null;
    // "should we trade for X" from someone who follows a team (Dec 26, user): ask whether it's that team first.
    // The button re-asks with the team named. Only we/us/our: "they" usually points back at the conversation.
    var mine = null; try { mine = window.localStorage.getItem("nbn_team"); } catch (e) {}
    if (mine && TEAMS[mine] && /\b(we|us|our|ours)\b/.test(t) && !teamIn(t) && !/\b(the team|my team)\b/.test(t)) {
      var nmT = "the " + TEAMS[mine], re = String(text).trim()
        .replace(/\bour\b/gi, nmT + "\u2019").replace(/\bours\b/gi, nmT + "\u2019").replace(/\b(we|us)\b/gi, nmT);
      re = re.charAt(0).toUpperCase() + re.slice(1);
      return { spec: Object.assign({}, BLANK, { chart: "clarify", explanation: "Do you mean " + nmT + ", the team you follow? Tap below, or ask again with the team you mean." }),
        choices: [F(re, null)] };
    }
    // a season that hasn't been played ("2027-28", "in 2028"): leave it to the server, which says so
    var man0 = await get("manifest.json"), y0 = +man0.season.slice(0, 4), fy;
    if ((fy = String(text).match(/\b(20\d\d)\s*[-\u2013\/]\s*\d\d\b/)) && +fy[1] > y0) return null;
    if ((fy = String(text).match(/\b(?:in|during|for|by)\s+(20\d\d)\b/i)) && +fy[1] > y0 + 1) return null;
    var S = function (o) { return { spec: Object.assign({}, BLANK, o) }; };
    // trades (Dec 26): "trae young for jalen smith", "is giannis for brunson and hart fair", "who wins luka for sga";
    // ideas: "trade idea for trae young", "what could the hawks get for trae young", "trade trae young to the lakers",
    // "who should the warriors trade for giannis". Every name must be certain; otherwise it goes on to the other routes.
    // a team's picks (Dec 26): "what picks do the knicks have", "what draft picks do we have left"
    // bench vs starters (Dec 27): "lakers bench vs starters", "how good is the celtics bench", "best bench in the nba"
    if (/\b(bench|second unit|reserves)\b/.test(t) && !/\b(player|guy|sixth|6th|smoy|award|who)\b/.test(t)) {
      var bt = teamIn(t);
      if (bt || /\b(best|worst|top|deepest|most|least|which|rank|league|nba)\b/.test(t))
        return S({ chart: "fact", fact: "bench", teams: bt ? [bt] : [], direction: /\b(worst|least|weakest|thinnest)\b/.test(t) ? "bottom" : "top", intent: bt ? "lookup" : "rank" });
    }
    // Dec 27: "lakers draft picks", "lakers picks", "what is the lakers 2028 first worth", "how much are the jazz picks worth"
    var pickQ = /^(?:the )?[a-z0-9 ]+? (?:draft )?picks?$/.test(t) && /\bpicks?$/.test(t) && !/\b(best|worst|top|first|lottery|mock|who)\b/.test(t.replace(/\b(draft )?picks?$/, "")) ||
      /\b(worth|value|valued)\b/.test(t) && /\b(picks?|(?:20\d\d )?(?:1st|first|2nd|second)(?: round(?:er| pick)?)?)\b/.test(t) && /\b20\d\d\b|\bpicks\b|\b(?:their|the \w+(?: \w+)?)(?:s)? (?:1st|first|2nd|second)\b/.test(t) && !/\b(player|contract|deal|for|trade|traded)\b/.test(t);
    if (pickQ && teamIn(t)) return S({ chart: "fact", fact: "picks", teams: [teamIn(t)], intent: "lookup" });
    if (/\b(what|which|how many) (?:draft )?picks\b|\bpicks? (?:do|does) (?:the )?\w+/.test(t) && !/\bfor\b/.test(t)) {
      var pt = null, pw2 = t.split(/[^a-z0-9]+/);
      for (var pi2 = 0; pi2 < pw2.length && !pt; pi2++) pt = teamSaid(pw2[pi2]) || (pw2[pi2 + 1] ? teamSaid(pw2[pi2] + " " + pw2[pi2 + 1]) : null);
      if (pt) return S({ chart: "fact", fact: "picks", teams: [pt], intent: "lookup" });
    }
    // untouchable (Dec 26): "is kessler untouchable", "would you trade wemby", "should the lakers move reaves"
    var um = t.match(/^(?:is|are) (.+?) (?:an? )?untouchable(?: or .*)?$/) || t.match(/^(?:would|should) (?:you|we|u|the \w+(?: \w+)?) (?:ever )?(?:trade|move|deal|shop) (.+?)(?: for .*)?$/);
    if (um) {
      var ub = await get("f/bio.json"), un = um[1].replace(/^the /, ""), uw = whoSaid(ub, un);
      for (var uj = 0; !uw && uj < 4; uj++) uw = whoSaid(ub, un + [" jr", " ii", " iii", " sr"][uj]);
      if (uw) return S({ chart: "fact", fact: "untouchable", players: [uw], intent: "yes_no" });
    }
    // cap picture (Dec 26): "are the lakers capped out", "do the knicks have cap space", "are we over the tax"
    if (/\b(capped out|cap space|cap room|room under the cap|under the cap|over the cap|luxury tax|over the tax|under the tax|apron|payroll|tax bill|tax line)\b/.test(t)) {
      var ct = null, wl = t.split(/[^a-z0-9]+/);
      for (var ci = 0; ci < wl.length && !ct; ci++) ct = teamSaid(wl[ci]) || (wl[ci + 1] ? teamSaid(wl[ci] + " " + wl[ci + 1]) : null);
      if (ct) return S({ chart: "fact", fact: "cap", teams: [ct], intent: "yes_no" });
    }
    // team needs (Dec 26): "what are the hawks weaknesses", "what do the hawks need", "who should the hawks get"
    var nm, nt, rx = function (l) { for (var i = 0; i < l.length; i++) { var m2 = t.match(l[i]), x2 = m2 && teamSaid(m2[1].replace(/^the /, "")); if (x2) return x2; } return null; };
    if ((nt = rx([/^what (?:do|does) (?:the )?(.+?) (?:need|lack|need most|need to improve|need to get better at)$/, /^(?:where|what) (?:are|is) (?:the )?(.+?) (?:weak|bad|worst|struggling)(?: at)?$/,
        /^(?:what (?:are|is|s) |whats )?(?:the )?(.+?)(?:'s|\u2019s|s'|\u2019)? (?:biggest |main |greatest )?(?:weakness(?:es)?|needs?|holes?|flaws?|strengths?(?: and weaknesses)?|strengths? (?:&|and) weaknesses)$/])))
      return S({ chart: "fact", fact: "needs", teams: [nt], intent: "yes_no" });
    if ((nt = rx([/^(?:who|what players?|which players?) (?:should|could|can|would|might) (?:the )?(.+?) (?:get|trade for|go after|target|add|acquire|go get|pick up|bring in|look at)$/,
        /^(?:who|what player) (?:is|are) (?:a )?(?:good |realistic )?(?:trade )?targets? for (?:the )?(.+?)$/, /^(?:trade targets|who to get|what to get) for (?:the )?(.+?)$/])))
      return S({ chart: "fact", fact: "needs", teams: [nt], intent: "suggest" });
    if (false && ((nm = t.match(/^(?:what (?:are|is|s) |whats )?(?:the )?(.+?)(?:'s|\u2019s|s'|\u2019)? (?:biggest |main |greatest )?(?:weakness(?:es)?|needs?|holes?|flaws?|strengths?(?: and weaknesses)?|strengths? (?:&|and) weaknesses)$/))
        || (nm = t.match(/^what (?:do|does) (?:the )?(.+?) (?:need|lack|need most|need to improve|need to get better at)$/))
        || (nm = t.match(/^(?:where|what) (?:are|is) (?:the )?(.+?) (?:weak|bad|worst|struggling)(?: at)?$/))) && (nt = teamSaid(nm[1].replace(/^the /, ""))))
      return S({ chart: "fact", fact: "needs", teams: [nt], intent: "yes_no" });
    if (((nm = t.match(/^(?:who|what players?|which players?) (?:should|could|can|would|might) (?:the )?(.+?) (?:get|trade for|go after|target|add|acquire|go get|pick up|bring in|look at)$/))
        || (nm = t.match(/^(?:who|what player) (?:is|are) (?:a )?(?:good |realistic )?(?:trade )?targets? for (?:the )?(.+?)$/))
        || (nm = t.match(/^(?:trade targets|who to get|what to get) for (?:the )?(.+?)$/))) && (nt = teamSaid(nm[1].replace(/^the /, ""))))
      return S({ chart: "fact", fact: "needs", teams: [nt], intent: "suggest" });
    // run it back or blow it up (Dec 27): "should the kings blow it up", "lakers run it back or rebuild"
    if (/\b(run (?:it|this|that) back|blow (?:it|this|that|them|the team|everything|the roster) up|blow up|rebuild|rebuilding|tank|tanking|retool|stay the course|stand pat|start over)\b/.test(t) && !/\b(?:trade|for)\b.*\bfor\b/.test(t)) {
      var dt = null, dw = t.split(/[^a-z0-9]+/);
      for (var di = 0; di < dw.length && !dt; di++) dt = teamSaid(dw[di]) || (dw[di + 1] ? teamSaid(dw[di] + " " + dw[di + 1]) : null);
      if (dt) return S({ chart: "fact", fact: "direction", teams: [dt], intent: "yes_no" });
    }
    var T = await tradeRoute(t, S);
    if (T) return T;
    // "how is value calculated?" (Dec 25: asked twice on the Contracts page; the server refused it as off-topic once)
    if (/^(how|what)\b/.test(t) && /\b(value|worth|contract)/.test(t) && /\b(calculat|comput|work|measur|determin|figure|defin|come up|get)/.test(t) && !/\bteams?\b/.test(t))
      return S({ chart: "fact", fact: "contracts", direction: "bottom", top_n: 10, intent: "lookup" });
    // contract questions, answered here (Dec 25: the commonest typed questions on the Contracts page, 4-7s each on the model)
    var C = await contractRoute(t, S);
    if (C !== undefined) return C;
    // a team's roster, and its playoff chances (Dec 25: "Wizards roster", "Are the Heat contenders" went to the model)
    if ((m = t.match(/^(?:the )?(.+?) (?:roster|lineup|players)$/)) || (m = t.match(/^(?:who(?:s| is| are) on the|show me the|show the) (.+?)(?: roster)?$/))) {
      a = teamSaid(m[1]); if (a) return S({ fact: "bio", teams: [a], intent: "lookup" });
    }
    if ((m = t.match(/^(?:are|is) (?:the )?(.+?) (?:still )?(?:a )?(?:contenders?|title contenders?|a playoff team|playoff team|in the playoffs|making the playoffs)(?: this (?:season|year))?$/))) {
      a = teamSaid(m[1]); if (a) return S({ fact: "standings", teams: [a], intent: "yes_no" });
    }
    if ((m = t.match(/^(?:will|can|do|are) (?:the )?(.+?) (?:make|making|get into|going to make|gonna make) (?:the )?playoffs(?: this (?:season|year))?$/))) {
      a = teamSaid(m[1]); if (a) return S({ fact: "standings", teams: [a], intent: "chance" });
    }
    var WIN = "(?:who'?s|who is|who's gonna be|who will|who's going to) (?:winning|win|leading|the favorite for|favored for|favored to win|going to win) (.+?)";
    var DES = "who (?:actually |really |truly )?(?:deserves|should win)(?: to win)?";
    // "who's winning MVP and who actually deserves it", either way round: the answer shows both
    if ((m = t.match(new RegExp("^" + WIN + " (?:and|vs|but) " + DES + "(?: it| to win it)?$"))) || (m = t.match(new RegExp("^" + DES + " (.+?) (?:and|vs|but) (?:who'?s|who is|who will) (?:winning|win|going to win)(?: it)?$")))) {
      a = awardSaid(m[1]); return a ? S({ fact: "deserving", award: a }) : null;
    }
    if (m = t.match(new RegExp("^" + DES + " (.+)$"))) { a = awardSaid(m[1]); return a ? S({ fact: "deserving", award: a }) : null; }
    if ((m = t.match(new RegExp("^" + WIN + "$"))) || (m = t.match(/^(.+) odds$/))) { a = awardSaid(m[1]); return a ? S({ fact: "awards", award: a }) : null; }
    // "Curry vs SGA", "who's better, Luka or Giannis", "compare Tatum and Brown"
    if ((m = t.match(/^(.+?) (?:vs\.?|versus) (.+?)(?: this season| this year)?$/)) || (m = t.match(/^(?:who'?s|who is) (?:the )?better(?: player)?:? (.+?) or (.+?)(?: this season| this year| right now)?$/)) || (m = t.match(/^compare (.+?) (?:and|to|with|vs) (.+?)(?: this season| this year)?$/))) {
      var bio = await get("f/bio.json"), one = whoSaid(bio, m[1]), two = whoSaid(bio, m[2]);
      if (!one || !two || one === two) return null;
      var ranked = {}; (await get("f/players.json")).forEach(function (r) { ranked[fold(r.Player)] = 1; });
      return ranked[fold(one)] && ranked[fold(two)] ? S({ fact: "players", players: [one, two] }) : null;
    }
    // "Lakers last 5 games", "how have the Raptors done recently", "how did Cade play in his last 3 games"
    var n = null, who = null;
    if (m = t.match(/^(?:how (?:have|has|did|are) )?(.+?)(?: (?:done|been doing|been|do|doing|played|play|playing|looked|look|stats|numbers))?(?: (?:in|over))?(?: (?:his|their|the))? (?:last|past) (\d{1,2}) games?$/)) { who = m[1]; n = +m[2]; }
    else if (m = t.match(/^how (?:have|has|are) (.+?) (?:done|been doing|been|doing|played|playing|looked) (?:lately|recently)$/)) { who = m[1]; n = 10; }
    if (who && n >= 1 && n <= 82) {
      a = teamSaid(who); if (a) return S({ fact: "recent", teams: [a], last_n: n });
      var p = whoSaid(await get("f/bio.json"), who); return p ? S({ fact: "recent", players: [p], last_n: n }) : null;
    }
    return null;
  }
  // what the wait says while the model plans (Dec 25): the player or team the question names, if we can tell, else null
  async function hint(text) {
    var t = fold(text), bio = await get("f/bio.json"), names = [], k;
    var said = function (f) { return new RegExp("\\b" + f.replace(/[.*+?^${}()|[\]\\]/g, "\\$&") + "s?\\b").test(t); };   // "wembys" (fold drops the apostrophe)
    for (k in NICK) if (said(k) && names.indexOf(NICK[k]) < 0) names.push(NICK[k]);
    bio.forEach(function (b) { if (names.indexOf(b.player) < 0 && !names.some(function (n) { return fold(n) === fold(b.player); }) && said(fold(b.player))) names.push(b.player); });
    var team = names.length ? null : teamIn(t), pos = function (n) { return n + (/s$/.test(n) ? "’" : "’s"); };
    var what = /\b(contracts?|deals?|worth|overpaid|underpaid|salary|value)\b/.test(t) ? "contract" : /\bdefen/.test(t) ? "defense" : /\b(playoffs?|contend\w*|standings|seed|title)\b/.test(t) ? "playoff odds" : null;
    if (names.length > 1) return "Looking up " + names[0] + " and " + names[1] + "…";
    if (names.length) return "Looking up " + pos(names[0]) + " " + (what === "contract" || what === "defense" ? what : "numbers") + "…";
    if (team) return "Looking up " + (what ? pos("the " + TEAMS[team]) + " " + (what === "contract" ? "contracts" : what) : "the " + TEAMS[team]) + "…";
    if (/\b(mvp|dpoy|roty|awards?|most improved|sixth man|coach of the year)\b/.test(t)) return "Checking the award races…";
    return null;
  }

  window.NBNAsk = { route: route, ranking: ranking, render: render, fold: fold, byName: byName, warm: warm, hint: hint };
})();
