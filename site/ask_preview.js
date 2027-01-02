// The home page's Ask box examples (Jan 2, 2027): each curated question's answer, drawn by the same answer code a
// visitor's tap runs (site/ask_answer.js, free, no Claude), cut to its first sentence for the line under the box.
//   node site/ask_preview.js '[{"q": "...", "spec": {...}}, ...]'   -> JSON [{"q", "a"}] on stdout ("a" "" if it failed)
// Reads the site's ask/ data files, so run it after ask_data.build has written tonight's.
const fs = require("fs"), path = require("path"), os = require("os");
const SITE = process.env.NBN_SITE || path.join(os.homedir(), "nothing-but-numbers"), CODE = path.join(__dirname, "ask_answer.js");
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
const text = (h) => String(h || "").replace(/<[^>]+>/g, " ").replace(/&amp;/g, "&").replace(/&nbsp;/g, " ")
  .replace(/\s+([.,:;)])/g, "$1").replace(/\s+/g, " ").trim();
// the verdict's first sentence (a number's "." or "$1.5M." never ends one early), at most about two phone lines
function first(s) {
  const m = s.match(/^.{20,}?[.!?](?=\s+[A-Z0-9"“(]|$)/);
  let out = m ? m[0] : s;
  if (out.length > 170) out = out.slice(0, 167).replace(/[\s,;:]+\S*$/, "") + "…";
  return out;
}
(async () => {
  const out = [];
  for (const x of JSON.parse(process.argv[2] || "[]")) {
    try {
      const r = await window.NBNAsk.render(x.spec, { question: x.q });
      const a = first(text(r.html));
      out.push({ q: x.q, a: /isn.t ready yet|Something went wrong/i.test(a) ? "" : a });
    } catch (e) { out.push({ q: x.q, a: "" }); }
  }
  process.stdout.write(JSON.stringify(out));
})();
