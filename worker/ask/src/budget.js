// One Durable Object holds every counter, so the daily cap is exact across all Cloudflare locations
// (docs/ask_design.md, section 4). SQLite storage:
//   spend(day, reserved, spent)            the daily cap: reserve the worst case first, settle to the real cost
//   hits(visitor, at)                      per-visitor limits; visitor is SHA-256(IP + day + salt), never the IP
//   log(at, outcome, question, spec, ...) the question log: question text and spec only. outcome splits it in two:
//     answered (what's popular) vs refused / unanswered / failed (the build list), so each can be read alone
import { DurableObject } from "cloudflare:workers";

export class Budget extends DurableObject {
  constructor(ctx, env) {
    super(ctx, env);
    this.sql = ctx.storage.sql;
    this.sql.exec(`CREATE TABLE IF NOT EXISTS spend (day TEXT PRIMARY KEY, reserved REAL, spent REAL);
      CREATE TABLE IF NOT EXISTS hits (visitor TEXT, at INTEGER);
      CREATE INDEX IF NOT EXISTS hits_v ON hits(visitor, at);
      CREATE TABLE IF NOT EXISTS pending (id INTEGER PRIMARY KEY AUTOINCREMENT, day TEXT, cost REAL);
      CREATE TABLE IF NOT EXISTS log (at INTEGER, day TEXT, outcome TEXT, question TEXT, spec TEXT, verdict TEXT, cost REAL);`);
  }

  async fetch(request) {
    const url = new URL(request.url);
    const b = request.method === "POST" ? await request.json() : {};
    if (url.pathname === "/reserve") return Response.json(this.reserve(b));
    if (url.pathname === "/settle") return Response.json(this.settle(b));
    if (url.pathname === "/log") return Response.json(this.read(url.searchParams.get("outcome"), +url.searchParams.get("days") || 7));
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

  settle({ id, day, cost, question, spec, verdict }) {
    const p = this.sql.exec("SELECT day, cost FROM pending WHERE id = ?", id).toArray()[0];
    if (p) {
      this.sql.exec("UPDATE spend SET reserved = MAX(0, reserved - ?), spent = spent + ? WHERE day = ?", p.cost, cost, p.day);
      this.sql.exec("DELETE FROM pending WHERE id = ?", id);
    }
    this.sql.exec("INSERT INTO log (at, day, outcome, question, spec, verdict, cost) VALUES (?, ?, ?, ?, ?, ?, ?)",
      Date.now(), day, outcome(spec, verdict), String(question || "").slice(0, 300), JSON.stringify(spec), verdict, cost);
    return { ok: true };
  }

  read(which, days) {
    const since = Date.now() - days * 86400_000;
    const rows = which
      ? this.sql.exec("SELECT at, outcome, question, verdict, spec FROM log WHERE outcome = ? AND at > ? ORDER BY at DESC", which, since)
      : this.sql.exec("SELECT at, outcome, question, verdict, spec FROM log WHERE at > ? ORDER BY at DESC", since);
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
