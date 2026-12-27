// Ask regression test (Dec 25, 2026): replays real questions and phrasing sweeps through the answer code, free.
// The answers' words come from site/ask_answer.js templates, not the paid model, so each case gives the spec the model
// chose (from the log) or lets the page's own router pick it, then checks what a visitor would read.
//   node site/tests/ask_regress.js            -> every case; exit 1 if any fails
// Cases: site/tests/ask_regress.json (ours) + ask_regress_local.json (from the log, never committed). "starts"/"has"/"lacks" are regexes on the answer text (tags stripped).
// Add every real miss here once it's fixed, so it stays fixed. Keep checks on wording, not on numbers that move nightly.
const fs = require("fs"), path = require("path"), os = require("os");
const SITE = path.join(os.homedir(), "nothing-but-numbers"), CODE = path.join(__dirname, "..", "ask_answer.js");
global.window = global;
global.document = { createElement: () => ({ style: {} }), querySelector: () => null, head: { appendChild() {} } };
global.location = { origin: "https://nothingbutnumbers.net", pathname: "/" }; global.navigator = {};
global.fetch = async (u) => {
  let p = String(u).replace(/^https?:\/\/[^/]+/, "").replace(/^\/+/, "").split("?")[0];
  if (!p.startsWith("ask/") && !p.startsWith("search")) p = "ask/" + p;
  const t = fs.readFileSync(path.join(SITE, p), "utf8");
  return { ok: true, json: async () => JSON.parse(t), text: async () => t };
};
eval(fs.readFileSync(CODE, "utf8"));
const BLANK = { chart: "fact", stat: null, stat_y: null, season: null, season_from: null, season_type: "Regular Season", players: [], teams: [],
  positions: [], filters: [], top_n: 10, direction: "top", fact: null, award: null, options: [], reason: null, title: "", explanation: "",
  substitute: false, last_n: null, last_days: null, leave_out: [] };
const text = (h) => String(h || "").replace(/<[^>]+>/g, " ").replace(/&amp;/g, "&").replace(/\s+/g, " ").trim();
(async () => {
  // ask_regress.json: cases we wrote (in the repo). ask_regress_local.json: real questions copied from the Ask log,
  // kept only on this machine (gitignored): visitor questions never go in the public repo
  const cases = JSON.parse(fs.readFileSync(path.join(__dirname, "ask_regress.json"), "utf8"));
  const local = path.join(__dirname, "ask_regress_local.json");
  if (fs.existsSync(local)) cases.push(...JSON.parse(fs.readFileSync(local, "utf8")));
  let fail = 0;
  for (const c of cases) {
    let spec = c.spec ? Object.assign({}, BLANK, c.spec) : null, how = "spec";
    try {
      global.location.pathname = c.page || "/";       // "page": ask as if on that page (Contracts routes bare team names)
      if (c.route || !spec) { const m = (await window.NBNAsk.byName(c.q)) || (await window.NBNAsk.route(c.q)); if (m && m.spec) { spec = m.spec; how = "route"; } else if (c.route === "must") throw new Error("not answered on the page"); }
      if (!spec) throw new Error("no spec and the page router didn't take it");
      const r = await window.NBNAsk.render(spec, { question: c.q }), out = text(r.html);
      const bad = [];
      if (!out || /isn.t ready yet|Something went wrong/i.test(out)) bad.push("empty or broken answer");
      if (c.starts && !new RegExp("^" + c.starts, "i").test(out)) bad.push("should start /" + c.starts + "/");
      for (const h of [].concat(c.has || [])) if (!new RegExp(h, "i").test(out)) bad.push("missing /" + h + "/");
      for (const h of [].concat(c.lacks || [])) if (new RegExp(h, "i").test(out)) bad.push("should not have /" + h + "/");
      if (bad.length) { fail++; console.log("FAIL", c.q, "(" + how + "):", bad.join("; "), "\n     got:", out.slice(0, 160)); }
      else if (process.argv.includes("-v")) console.log("ok  ", c.q, "->", out.slice(0, 90));
    } catch (e) { fail++; console.log("FAIL", c.q, ":", e.message); }
  }
  console.log(`${cases.length - fail}/${cases.length} Ask cases pass` + (fail ? "" : " ✓"));
  process.exit(fail ? 1 : 0);
})();
