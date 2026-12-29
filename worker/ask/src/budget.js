// One Durable Object holds every counter, so the daily cap is exact across all Cloudflare locations
// (docs/ask_design.md, section 4). SQLite storage:
//   spend(day, reserved, spent)            the daily cap: reserve the worst case first, settle to the real cost
//   hits(visitor, at)                      per-visitor limits; visitor is SHA-256(IP + day + salt), never the IP
//   log(at, outcome, question, spec, ...) the question log: question text and spec only. outcome splits it in two:
//     answered (what's popular) vs refused / unanswered / failed (the build list), so each can be read alone.
//     Each row also has anon (a random ID kept in the reader's browser: no account, no IP), session (random, per
//     tab), entry (example / typed / follow / clarify), page, and self (the site's own testing, left out of counts)
//   events(at, day, type, anon, session, page, self)   panel opens and source-link clicks, for the same counts
// Question and answer text: kept for good, emails and phone numbers stripped (Dec 25, 2026).
import { DurableObject } from "cloudflare:workers";

// Question and answer text are kept for good (user's call, Dec 25, 2026: the log is how Ask learns what to build).
// Emails and phone numbers are stripped before anything is saved, and were stripped from older rows once on Dec 25.
// answers are our own words: emails only (their numbers are stats). Years and seasons ("2026 2027") are never numbers to strip.
function scrub(t, max = 300, phones = true) {
  let out = String(t || "").slice(0, max).replace(/[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}/gi, "[email removed]");
  if (phones) out = out.replace(/\+?\(?\d[\d\s()-]{8,}\d/g, (m) => { const n = m.replace(/\D/g, "").length; if (/^[\s(]*((19|20)\d\d([-\s]+\d\d)?[\s)]*)+$/.test(m)) return m; return n >= 10 && n <= 15 ? "[number removed]" : m; });
  return out;
}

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
      CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v INTEGER);
      CREATE TABLE IF NOT EXISTS events (at INTEGER, day TEXT, type TEXT, anon TEXT, session TEXT, page TEXT, self INTEGER);
      CREATE TABLE IF NOT EXISTS cache (day TEXT, q TEXT, spec TEXT, PRIMARY KEY (day, q));`);
    // added Dec 20: path (fast = drawn in the browser, model, cached, timeout) and ms (timings) on the log, ms on events
    for (const [t, c] of [["log", "path TEXT"], ["log", "ms TEXT"], ["events", "ms INTEGER"], ["events", "entry TEXT"], ["hits", "free INTEGER DEFAULT 0"], ["log", "answer TEXT"], ["events", "ref TEXT"]]) {
      try { this.sql.exec(`ALTER TABLE ${t} ADD COLUMN ${c}`); } catch (e) { /* already there */ }
    }
  }

  // the newest row for this question in this tab that has no answer yet (Dec 24)
  answer({ question, text, session }) {
    question = scrub(question);
    const row = this.sql.exec("SELECT rowid id FROM log WHERE question = ? AND session IS ? AND answer IS NULL AND at > ? ORDER BY at DESC LIMIT 1", question, session || null, Date.now() - 600_000).toArray()[0];
    if (row) this.sql.exec("UPDATE log SET answer = ? WHERE rowid = ?", scrub(text, 2000, false) || null, row.id);
    return { ok: !!row };
  }

  // indexes (Dec 25): without them every log read, answer beacon and event cleanup scanned whole tables, and the
  // Ask watcher polling /log every minute plus the return stats blew the free tier's 5M rows read a day
  indexes() {
    if (this.indexed) return;
    try {
      this.sql.exec(`CREATE INDEX IF NOT EXISTS log_at ON log(at); CREATE INDEX IF NOT EXISTS log_session ON log(session, at);
        CREATE INDEX IF NOT EXISTS events_at ON events(at); CREATE INDEX IF NOT EXISTS events_visit ON events(type, anon, day);
        CREATE INDEX IF NOT EXISTS log_day ON log(day)`);
      this.indexed = true;
    } catch (e) { /* over today's read limit: try again on the next request */ }
  }

  async fetch(request) {
    this.indexes();
    const url = new URL(request.url);
    const b = request.method === "POST" ? await request.json() : {};
    if (url.pathname === "/last_model") return Response.json({ at: (this.sql.exec("SELECT v FROM meta WHERE k = 'last_model'").toArray()[0] || {}).v || 0 });   // keep-warm (Dec 28): one row, not a log scan
    if (url.pathname === "/health") return Response.json({ ok: true, rows: this.sql.exec("SELECT COUNT(*) n FROM (SELECT 1 FROM spend LIMIT 1)").one().n });   // reads one row (Dec 25)
    if (url.pathname === "/reserve") return Response.json(this.reserve(b));
    if (url.pathname === "/settle") return Response.json(this.settle(b));
    if (url.pathname === "/log") return Response.json(this.read(url.searchParams.get("outcome"), +url.searchParams.get("days") || 7));
    if (url.pathname === "/event") return Response.json(this.event(b));
    if (url.pathname === "/answer") return Response.json(this.answer(b));
    if (url.pathname === "/stats") return Response.json(this.stats(+url.searchParams.get("days") || 7));
    if (url.pathname === "/cached") return Response.json(this.cached(b));
    if (url.pathname === "/remember") return Response.json(this.remember(b));
    if (url.pathname === "/turned_away") return Response.json(this.turnedAway(b));
    if (url.pathname === "/today") return Response.json(this.today(url.searchParams.get("day")));
    return new Response("not found", { status: 404 });
  }

  // per visitor: a burst of perMinute (6) in any minute, but no more than per5 (15) in five minutes, so tapping
  // follow-ups quickly works while a steady stream is held to about 3 a minute
  // (saved answers cost nothing, so they count toward the bursts but never toward the day)
  used(visitor) { return this.sql.exec("SELECT COUNT(*) n FROM hits WHERE visitor = ? AND COALESCE(free, 0) = 0", visitor).one().n; }
  limits(visitor, perMinute, per5, perDay) {
    const now = Date.now(), n = (ms) => this.sql.exec("SELECT COUNT(*) n FROM hits WHERE visitor = ? AND at > ?", visitor, now - ms).one().n;
    if (n(60_000) >= perMinute) return { ok: false, why: "minute", retry_after: 60 };
    if (n(300_000) >= per5) {                     // the 5-minute cap: say when the oldest of those questions ages out (Dec 27)
      const r = this.sql.exec("SELECT at FROM hits WHERE visitor = ? AND at > ? ORDER BY at LIMIT 1 OFFSET ?", visitor, now - 300_000, n(300_000) - per5).toArray()[0];
      return { ok: false, why: "five", retry_after: r ? Math.max(30, Math.ceil((r.at + 300_000 - now) / 1000)) : 300 };
    }
    if (this.used(visitor) >= perDay) return { ok: false, why: "day", retry_after: 3600 };
    return { ok: true };
  }

  // the same first question the same day gets the same spec, free (the examples, mostly). Follow-ups aren't cached.
  cached({ day, q, visitor, perMinute, per5 }) {
    const row = this.sql.exec("SELECT spec FROM cache WHERE day = ? AND q = ?", day, q).toArray()[0];
    if (!row) return { hit: false };
    const lim = this.limits(visitor, perMinute, per5, Infinity);
    if (!lim.ok) return { hit: true, ...lim };
    this.sql.exec("INSERT INTO hits (visitor, at, free) VALUES (?, ?, 1)", visitor, Date.now());
    return { hit: true, ok: true, spec: JSON.parse(row.spec) };
  }
  remember({ day, q, spec }) {
    this.sql.exec("DELETE FROM cache WHERE day < ?", day);
    this.sql.exec("INSERT OR REPLACE INTO cache (day, q, spec) VALUES (?, ?, ?)", day, q, JSON.stringify(spec));
    return { ok: true };
  }
  // a question turned away because the day's money ran out: kept as demand evidence (outcome "capped", no spec)
  // turned away without reaching Claude: 'capped' (the day's money is gone) or 'limited' (one visitor's speed limit, Dec 22)
  turnedAway({ day, question, who = {}, outcome = "capped", verdict = "capped" }) {
    this.sql.exec("INSERT INTO log (at, day, outcome, question, spec, verdict, cost, anon, session, entry, page, self) VALUES (?, ?, ?, ?, 'null', ?, 0, ?, ?, ?, ?, ?)",
      Date.now(), day, outcome === "limited" ? "limited" : "capped", scrub(question), String(verdict).slice(0, 40), who.anon || null, who.session || null, who.entry || null, who.page || null, who.self ? 1 : 0);
    return { ok: true };
  }

  reserve({ visitor, day, cost, cap, perMinute, per5 = 1e9, perDay }) {
    const now = Date.now();
    if (!(this.cleanedHits > now - 3600_000)) { this.cleanedHits = now; this.sql.exec("DELETE FROM hits WHERE at < ?", now - 86400_000); }
    const lim = this.limits(visitor, perMinute, per5, perDay);
    if (!lim.ok) return lim;

    const row = this.sql.exec("SELECT reserved, spent FROM spend WHERE day = ?", day).toArray()[0] || { reserved: 0, spent: 0 };
    if (row.reserved + row.spent + cost > cap) return { ok: false, why: "budget" };
    this.sql.exec(`INSERT INTO spend (day, reserved, spent) VALUES (?, ?, 0)
      ON CONFLICT(day) DO UPDATE SET reserved = reserved + excluded.reserved`, day, cost);
    this.sql.exec("INSERT INTO hits (visitor, at) VALUES (?, ?)", visitor, now);
    const id = this.sql.exec("INSERT INTO pending (day, cost) VALUES (?, ?) RETURNING id", day, cost).one().id;
    return { ok: true, id, left: Math.max(0, perDay - this.used(visitor)) };
  }

  settle({ id, day, cost, question, spec, verdict, who = {}, path = "model", ms = null, answer = null }) {
    const p = this.sql.exec("SELECT day, cost FROM pending WHERE id = ?", id).toArray()[0];
    if (p) {
      this.sql.exec("UPDATE spend SET reserved = MAX(0, reserved - ?), spent = spent + ? WHERE day = ?", p.cost, cost, p.day);
      this.sql.exec("DELETE FROM pending WHERE id = ?", id);
    }
    if (cost > 0.004) this.sql.exec("INSERT INTO meta (k, v) VALUES ('last_model', ?) ON CONFLICT(k) DO UPDATE SET v = excluded.v", Date.now());   // the prompt cache's last use
    this.sql.exec("INSERT INTO log (at, day, outcome, question, spec, verdict, cost, anon, session, entry, page, self, path, ms, answer) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
      Date.now(), day, outcome(spec, verdict), scrub(question), JSON.stringify(spec), verdict, cost,
      who.anon || null, who.session || null, who.entry || null, who.page || null, who.self ? 1 : 0, path, ms ? JSON.stringify(ms) : null,
      answer ? scrub(answer, 2000, false) || null : null);   // a local answer's text comes with its row (Dec 27: share links left before the later beacon)
    return { ok: true };
  }

  event({ day, type, anon, session, page, self, entry, ms, ref }) {   // ref: the referring site's name, on visit pings only (Dec 25)
    this.sql.exec("INSERT INTO events (at, day, type, anon, session, page, self, entry, ms, ref) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
      Date.now(), day, type, anon || null, session || null, page || null, self ? 1 : 0, entry || null, Number.isFinite(ms) ? Math.round(ms) : null, ref || null);
    if (!(this.cleanedEvents > Date.now() - 3600_000)) { this.cleanedEvents = Date.now(); this.sql.exec("DELETE FROM events WHERE at < ?", Date.now() - 400 * 86400_000); }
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
      // a stand-in answer ("the closest we have") counts as unanswered: the build list, not a success
      unanswered_pct: rate((out.unanswered || 0) + (out.substitute || 0), (out.answered || 0) + (out.unanswered || 0) + (out.substitute || 0)),
      substitute_pct: rate(out.substitute || 0, all), turned_away_cap: out.capped || 0,
      refused_share_pct: rate(out.refused || 0, all), failed_pct: rate(out.failed || 0, all),
      shares: one(`SELECT COUNT(*) n ${E} AND type = 'share'`, since),   // Dec 29: the answer Share button
      source_clicks: clicks, source_click_pct: rate(clicks, out.answered || 0),
      returners_7d: returners(7), returners_28d: returners(28),
      // the whole site, from the once-a-day visit ping (Dec 25): browsers seen, and those seen on 2+ different days
      site_browsers_7d: one("SELECT COUNT(DISTINCT anon) n FROM events WHERE self = 0 AND type = 'visit' AND at > ?", Date.now() - 7 * 86400_000),
      site_returners_7d: one("SELECT COUNT(*) n FROM (SELECT anon FROM events WHERE self = 0 AND type = 'visit' AND at > ? AND anon IS NOT NULL GROUP BY anon HAVING COUNT(DISTINCT day) >= 2)", Date.now() - 7 * 86400_000),
      // each day's new browsers and how many came back on a later day, and how the returns arrived (x.com, none = direct, google...)
      cohorts: this.sql.exec(`SELECT f.day day, COUNT(*) n, SUM(EXISTS(SELECT 1 FROM events e WHERE e.type = 'visit' AND e.self = 0 AND e.anon = f.anon AND e.day > f.day)) back,
          SUM(EXISTS(SELECT 1 FROM events e WHERE e.type = 'visit' AND e.self = 0 AND e.anon = f.anon AND e.day = date(f.day, '+1 day'))) next_day
        FROM (SELECT anon, MIN(day) day FROM events WHERE type = 'visit' AND self = 0 AND anon IS NOT NULL GROUP BY anon) f WHERE f.day >= date('now', '-28 days') GROUP BY f.day ORDER BY f.day`).toArray(),
      return_refs: Object.fromEntries(this.sql.exec(`SELECT COALESCE(e.ref, 'unknown') k, COUNT(*) n FROM events e WHERE e.type = 'visit' AND e.self = 0 AND e.at > ?
          AND e.day > (SELECT MIN(day) FROM events f WHERE f.type = 'visit' AND f.anon = e.anon) GROUP BY k`, since).toArray().map((r) => [r.k, r.n])),
      first_refs: Object.fromEntries(this.sql.exec(`SELECT COALESCE(e.ref, 'unknown') k, COUNT(*) n FROM events e WHERE e.type = 'visit' AND e.self = 0 AND e.at > ?
          AND e.day = (SELECT MIN(day) FROM events f WHERE f.type = 'visit' AND f.anon = e.anon) GROUP BY k`, since).toArray().map((r) => [r.k, r.n])),
      site_returners_28d: one("SELECT COUNT(*) n FROM (SELECT anon FROM events WHERE self = 0 AND type = 'visit' AND at > ? AND anon IS NOT NULL GROUP BY anon HAVING COUNT(DISTINCT day) >= 2)", Date.now() - 28 * 86400_000),
      // what Ask's returning users asked, oldest first, with no ID attached: what brings people back
      returner_questions: this.sql.exec(`SELECT day, question FROM log WHERE self = 0 AND at > ? AND question IS NOT NULL AND anon IN (SELECT anon FROM (SELECT anon, day FROM log WHERE self = 0 AND at > ? UNION SELECT anon, day FROM events WHERE self = 0 AND at > ?) WHERE anon IS NOT NULL GROUP BY anon HAVING COUNT(DISTINCT day) >= 2) ORDER BY at`, Date.now() - 28 * 86400_000, Date.now() - 28 * 86400_000, Date.now() - 28 * 86400_000).toArray().map((r) => r.day + " " + r.question),
      questions_by_path: by("path"), timeouts: out.timeout || 0,
      // second-question rate for sessions whose first question went to Claude, apart from instant ones
      second_question_pct_model_first: (() => {
        const firsts = this.sql.exec(`SELECT session, path FROM log l WHERE self = 0 AND at > ? AND session IS NOT NULL AND at = (SELECT MIN(at) FROM log l2 WHERE l2.session = l.session)`, since).toArray();
        const m = firsts.filter((r) => r.path === "model").map((r) => r.session);
        if (!m.length) return null;
        const two = m.filter((s) => this.sql.exec("SELECT COUNT(*) n FROM log WHERE session = ?", s).one().n >= 2).length;
        return rate(two, m.length);
      })(),
      shown_ms_model: (() => {
        const v = this.sql.exec(`SELECT ms ${E} AND type = 'shown' AND ms IS NOT NULL ORDER BY ms`, since).toArray().map((r) => r.ms);
        const q = (p) => (v.length ? v[Math.min(v.length - 1, Math.floor(p * v.length))] : null);
        return { n: v.length, median: q(0.5), p95: q(0.95) };
      })(),
    };
  }

  read(which, days) {
    const since = Date.now() - days * 86400_000;
    const rows = which
      ? this.sql.exec("SELECT at, outcome, question, verdict, spec, cost, self, path, ms, answer FROM log WHERE outcome = ? AND at > ? ORDER BY at DESC", which, since)
      : this.sql.exec("SELECT at, outcome, question, verdict, spec, cost, self, path, ms, answer FROM log WHERE at > ? ORDER BY at DESC", since);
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
  if (verdict === "capped") return "capped";
  if (verdict === "timeout") return "timeout";
  if (spec && spec.substitute && spec.chart !== "none" && spec.chart !== "clarify") return "substitute";
  if (!spec || spec.chart !== "none") return "answered";
  return spec.reason === "refused" ? "refused" : "unanswered";
}
