// Every rank Ask would give this season against the player pages' own (run by ask_rank_check.py). No Claude calls.
const fs = require("fs"), [, , answerJs, site, tabFile] = process.argv;
global.window = {}; global.document = { createElement: () => ({}), head: { appendChild() {} } };
global.fetch = async (p) => { const f = site + p; return fs.existsSync(f) ? { ok: true, json: async () => JSON.parse(fs.readFileSync(f)) } : { ok: false }; };
eval(fs.readFileSync(answerJs, "utf8"));
(async () => {
  const man = await (await fetch("/ask/manifest.json")).json(), tab = JSON.parse(fs.readFileSync(tabFile)), bad = [];
  let n = 0;
  for (const c in tab) {
    const r = await window.NBNAsk.ranking(man, { chart: "player_bar", stat: c, season_type: "Regular Season", players: [], teams: [], positions: [], filters: [] });
    if (r.pool.length !== tab[c].n) bad.push(`${c}: ${r.pool.length} ranked, the pages rank ${tab[c].n}`);
    for (const p in tab[c].ranks) { n++; if (r.ranks[p] !== tab[c].ranks[p]) bad.push(`${c}: ${p} ${r.ranks[p]}, his page says ${tab[c].ranks[p]}`); }
  }
  console.log(`${Object.keys(tab).length} stats, ${n} ranks compared, ${bad.length} different`);
  bad.slice(0, 20).forEach((b) => console.log("  " + b));
  process.exit(bad.length ? 1 : 0);
})();
