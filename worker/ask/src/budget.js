// One Durable Object holds every counter, so the daily cap is exact across all Cloudflare locations
// (docs/ask_design.md, section 4). SQLite storage:
//   spend(day, reserved, spent)            the daily cap: reserve the worst case first, settle to the real cost
//   hits(visitor, at)                      per-visitor limits; visitor is SHA-256(IP + day + salt), never the IP
//   log(at, outcome, question, spec, ...) the question log: question text and spec only. outcome splits it in two:
//     answered (what's popular) vs refused / unanswered / failed (the build list), so each can be read alone.
//     Each row also has anon (a random ID kept in the reader's browser: no account, no IP), session (random, per
//     tab), entry (example / typed / follow / clarify), page, and self (the site's own testing, left out of counts)
//   events(at, day, type, anon, session, page, self)   panel opens and source-link clicks, for the same counts
// Question text is kept 90 days (the build list), then blanked; counts stay.
import { DurableObject } from "cloudflare:workers";

export class Budget extends DurableObject {
  constructor(ctx, env) {
    super(ctx, env);
    this.sql = ctx.storage.sql;
    this.sql.exec(`CREATE TABLE IF NOT EXISTS spend (day TEXT PRIMARY KEY, reserved REAL, spent REAL);
      CREATE TABLE IF NOT EXISTS hits (visitor TEXT, at INTEGER);
      CREATE INDEX IF NOT EXISTS hits_v ON hits(visitor, at);
      CREATE TABLE IF NOT EXISTS pending (id INTEGER PRIMARY KEY AUTOINCREMENT, day TEXT, cost REAL);
      CREATE TABLE IF NOT EXISTS log (at INTEGER, day TEXT, outcome TEXT, question TEXT, spec TEXT, verdict TEXT, cost REAL,
        anon TEXT, session TEXT, entry TEXT, page TEXT, self INTEGER);
      CREATE TABLE IF NOT EXISTS events (at INTEGER, day TEXT, type TEXT, anon TEXT, session TEXT, page TEXT, self INTEGER);`);
  }

  async fetch(request) {
    const url = new URL(request.url);
    const b = request.method === "POST" ? await request.json() : {};
    if (url.pathname === "/reserve") return Response.json(this.reserve(b));
    if (url.pathname === "/settle") return Response.json(this.settle(b));
    if (url.pathname === "/log") return Response.json(this.read(url.searchParams.get("outcome"), +url.searchParams.get("days") || 7));
    if (url.pathname === "/event") return Response.json(this.event(b));
    if (url.pathname === "/stats") return Response.json(this.stats(+url.searchParams.get("days") || 7));
    if (url.pathname === "/today") return Response.json(this.today(url.searchParams.get("day")));
    return new Response("not found", { status: 404 });
  }

  reserve({ visitor, day, cost, cap, perMinute, perDay }) {
    const now = Date.now();
    this.sql.exec("DELETE FROM hits WHERE at < ?", now - 86400_000);
    const minute = this.sql.exec("SELECT COUNT(*) n FROM hits WHERE visitor = ? AND at > ?", visitor, now - 60_000).one().n;
    if (minute >= perMinute) return { ok: false, why: "minute", retry_after: 60 };
    const daily = this.sql.exec("SELECT COUNT(*) n FROM hits WHERE visitor = ?", visitor).one().n;
    if (daily >= perDay) return { ok: false, why: "day", retry_after: 3600 };

    const row = this.sql.exec("SELECT reserved, spent FROM spend WHERE day = ?", day).toArray()[0] || { reserved: 0, spent: 0 };
    if (row.reserved + row.spent + cost > cap) return { ok: false, why: "budget" };
    this.sql.exec(`INSERT INTO spend (day, reserved, spent) VALUES (?, ?, 0)
      ON CONFLICT(day) DO UPDATE SET reserved = reserved + excluded.reserved`, day, cost);
    this.sql.exec("INSERT INTO hits (visitor, at) VALUES (?, ?)", visitor, now);
    const id = this.sql.exec("INSERT INTO pending (day, cost) VALUES (?, ?) RETURNING id", day, cost).one().id;
    return { ok: true, id };
  }

  settle({ id, day, cost, question, spec, verdict, who = {} }) {
    const p = this.sql.exec("SELECT day, cost FROM pending WHERE id = ?", id).toArray()[0];
    if (p) {
      this.sql.exec("UPDATE spend SET reserved = MAX(0, reserved - ?), spent = spent + ? WHERE day = ?", p.cost, cost, p.day);
      this.sql.exec("DELETE FROM pending WHERE id = ?", id);
    }
    this.sql.exec("INSERT INTO log (at, day, outcome, question, spec, verdict, cost, anon, session, entry, page, self) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
      Date.now(), day, outcome(spec, verdict), String(question || "").slice(0, 300), JSON.stringify(spec), verdict, cost,
      who.anon || null, who.session || null, who.entry || null, who.page || null, who.self ? 1 : 0);
    this.sql.exec("UPDATE log SET question = NULL, spec = NULL WHERE at < ?", Date.now() - 90 * 86400_000);
    return { ok: true };
  }

  event({ day, type, anon, session, page, self }) {
    this.sql.exec("INSERT INTO events (at, day, type, anon, session, page, self) VALUES (?, ?, ?, ?, ?, ?, ?)",
      Date.now(), day, type, anon || null, session || null, page || null, self ? 1 : 0);
    this.sql.exec("DELETE FROM events WHERE at < ?", Date.now() - 400 * 86400_000);
    return { ok: true };
  }

  // the weekly scorecard's Ask numbers (Muse's brief, Dec 20), the site's own testing left out of every one
  stats(days) {
    const since = Date.now() - days * 86400_000, one = (q, ...a) => this.sql.exec(q, ...a).one().n;
    const L = "FROM log WHERE self = 0 AND at > ?", E = "FROM events WHERE self = 0 AND at > ?";
    const opened = one(`SELECT COUNT(DISTINCT session) n ${E} AND type = 'open'`, since);
    const asked = one(`SELECT COUNT(DISTINCT session) n ${L}`, since);
    const twice = one(`SELECT COUNT(*) n FROM (SELECT session ${L} GROUP BY session HAVING COUNT(*) >= 2)`, since);
    const by = (col) => Object.fromEntries(this.sql.exec(`SELECT ${col} k, COUNT(*) n ${L} GROUP BY ${col}`, since).toArray().filter((r) => r.k != null).map((r) => [r.k, r.n]));
    const out = by("outcome"), entry = by("entry"), all = Object.values(out).reduce((a, b) => a + b, 0);
    const firstEntry = by("CASE WHEN at = (SELECT MIN(at) FROM log l2 WHERE l2.session = log.session) THEN entry END");
    const clicks = one(`SELECT COUNT(*) n ${E} AND type = 'source'`, since);
    const returners = (d) => one(`SELECT COUNT(*) n FROM (SELECT anon FROM (SELECT anon, day FROM log WHERE self = 0 AND at > ?
      UNION SELECT anon, day FROM events WHERE self = 0 AND at > ?) WHERE anon IS NOT NULL GROUP BY anon HAVING COUNT(DISTINCT day) >= 2)`,
      Date.now() - d * 86400_000, Date.now() - d * 86400_000);
    const rate = (a, b) => (b ? Math.round((1000 * a) / b) / 10 : null);
    return {
      days, sessions_opened: opened, sessions_asked: asked, activation_pct: rate(asked, opened),
      second_question_pct: rate(twice, asked), sessions_2plus: twice,
      first_question_by_entry: firstEntry, questions_by_entry: entry, outcomes: out, questions: all,
      unanswered_pct: rate(out.unanswered || 0, (out.answered || 0) + (out.unanswered || 0)),
      refused_share_pct: rate(out.refused || 0, all), failed_pct: rate(out.failed || 0, all),
      source_clicks: clicks, source_click_pct: rate(clicks, out.answered || 0),
      returners_7d: returners(7), returners_28d: returners(28),
    };
  }

  read(which, days) {
    const since = Date.now() - days * 86400_000;
    const rows = which
      ? this.sql.exec("SELECT at, outcome, question, verdict, spec, cost, self FROM log WHERE outcome = ? AND at > ? ORDER BY at DESC", which, since)
      : this.sql.exec("SELECT at, outcome, question, verdict, spec, cost, self FROM log WHERE at > ? ORDER BY at DESC", since);
    return rows.toArray();
  }

  today(day) {
    const s = this.sql.exec("SELECT reserved, spent FROM spend WHERE day = ?", day).toArray()[0] || {};
    const n = this.sql.exec("SELECT COUNT(*) n FROM log WHERE day = ?", day).one().n;
    return { day, spent: s.spent || 0, reserved: s.reserved || 0, questions: n };
  }
}

// answered: a chart, fact or "which one?" came back. refused: off-topic, betting, jailbreaks, news (Ask said no on
// purpose). unanswered: an NBA question Ask had no data or chart for. failed: the spec never passed the check, or
// the call broke. The last three are the build list.
export function outcome(spec, verdict) {
  if (verdict === "off-topic") return "refused";
  if (/^(invalid|error)/.test(verdict || "")) return "failed";
  if (!spec || spec.chart !== "none") return "answered";
  return spec.reason === "refused" ? "refused" : "unanswered";
}
