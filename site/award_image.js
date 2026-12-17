// An award race as a picture to save or share, drawn in the browser from what the homepage shows.
// t: {race, head, accent, through, rows: [{name, team, v, was, market, focus}], since, series: [{name, vals}], days, start, market, label}
// focus: the row drawn as the lead (a team race, one player picked); otherwise the first row. label: the column note
// 1080 wide, about 4:5 (the tallest a phone feed shows uncropped).
function awardImage(t) {
  const W = 1080, M = 64, BG = "#0C0D10", CARD = "#15171C", LINE = "#2A2E37", INK = "#EEF0F3", MUTED = "#A3A8B2", DIM = "#7C828D", UP = "#4ADE80", DOWN = "#F87171", A = t.accent;
  const cv = document.createElement("canvas"), x = cv.getContext("2d"), H = 1350; cv.width = W; cv.height = H;
  const font = (w, s, mono) => { x.font = `${w} ${s}px ${mono ? '"JetBrains Mono", monospace' : 'Inter, system-ui, sans-serif'}`; };
  const wrap = (s, w) => { const out = []; let cur = ""; for (const q of s.split(" ")) { const n = cur ? cur + " " + q : q; if (cur && x.measureText(n).width > w) { out.push(cur); cur = q; } else cur = n; } return cur ? out.concat(cur) : out; };
  const put = (s, px, py, col, al) => { x.fillStyle = col; x.textAlign = al || "left"; x.fillText(s, px, py); return x.measureText(s).width; };
  const pc = v => (v < 0.01 ? "<1" : Math.round(v * 100)) + "%";
  x.fillStyle = BG; x.fillRect(0, 0, W, H); x.fillStyle = A; x.fillRect(0, 0, W, 12);
  let y = 96;
  font(700, 26); put(t.race.toUpperCase(), M, y, A); font(600, 24); put(t.through, W - M, y, MUTED, "right");
  let hs = 76; font(700, hs); while (wrap(t.head, W - 2 * M).length > 2 && hs > 52) font(700, hs -= 4);
  y += 26; for (const l of wrap(t.head, W - 2 * M)) { y += hs * 1.1; put(l, M, y, INK); }
  // the top five: a bar as long as the chance, against the leader's (or half, in an open race)
  const cM = W - M - 4, cW = t.market ? cM - 150 : cM, cC = cW - 160, top = Math.max(0.5, t.rows[0].v);
  y += 62; font(400, 23); put(t.label || "Chance of winning, by our model", M, y, MUTED); put("Since " + t.since, cW, y, MUTED, "right"); if (t.market) put("Market", cM, y, MUTED, "right");
  y += 14;
  t.rows.slice(0, 5).forEach((p, i) => {
    const lead = t.rows.some(q => q.focus) ? !!p.focus : !i, nm = lead ? 40 : 34; y += 58;
    font(lead ? 700 : 600, nm); const w = put(p.name, M, y, INK); font(400, 24); put(p.team, M + w + 14, y, DIM);
    font(700, lead ? 46 : 36, true); put(pc(p.v), cC, y, lead ? A : INK, "right");
    const d = Math.round(p.v * 100) - Math.round((p.was || 0) * 100); font(700, 28, true);
    put(p.was == null || !d ? "–" : (d > 0 ? "▲" : "▼") + Math.abs(d), cW, y, p.was == null || !d ? DIM : d > 0 ? UP : DOWN, "right");
    if (t.market) put(p.market == null ? "–" : pc(p.market), cM, y, MUTED, "right");
    y += 18; x.fillStyle = LINE; x.fillRect(M, y, W - 2 * M, 6); x.fillStyle = lead ? A : "#8B919C"; x.fillRect(M, y, Math.max(6, (W - 2 * M) * p.v / top), 6); y += 14;
  });
  // the season so far for the top two
  font(600, 23); const tag = Math.max(...t.series.slice(0, 2).map(s => x.measureText(s.short).width));
  const T = y + 50, B = H - 190, X0 = M + 62, X1 = W - M - 18 - tag, n = t.days.length, span = t.days[n - 1] || 1;
  const s2 = t.series.slice(0, 2), peak = Math.max(...s2.flatMap(s => s.vals)), cap = [0.2, 0.4, 0.6, 0.8, 1].find(q => q >= peak * 1.05) || 1;
  const px = d => X0 + d / span * (X1 - X0), py = v => B - v / cap * (B - T);
  font(500, 20, true);
  for (const f of [0, 0.5, 1]) { x.fillStyle = LINE; x.fillRect(X0, py(f * cap), X1 - X0, 1.5); put(Math.round(f * cap * 100) + "%", X0 - 12, py(f * cap) + 7, DIM, "right"); }
  for (let d = 0; d <= span; d += 14) { const q = new Date(t.start + "T12:00:00"); q.setDate(q.getDate() + d); put(q.toLocaleString("en-US", {month: "short"}) + " " + q.getDate(), px(d), B + 34, DIM, d ? "center" : "left"); }
  const cols = [A, "#E4E7EC"], ys = s2.map(s => py(s.vals[n - 1]));
  if (ys.length > 1 && Math.abs(ys[0] - ys[1]) < 26) { const m = (ys[0] + ys[1]) / 2, g = ys[0] <= ys[1] ? -13 : 13; ys[0] = m + g; ys[1] = m - g; }
  s2.map((s, i) => [s, i]).reverse().forEach(([s, i]) => {
    x.strokeStyle = cols[i]; x.lineWidth = 5; x.lineJoin = x.lineCap = "round"; x.beginPath(); s.vals.forEach((v, j) => x[j ? "lineTo" : "moveTo"](px(t.days[j]), py(v))); x.stroke();
    x.fillStyle = cols[i]; x.beginPath(); x.arc(px(span), py(s.vals[n - 1]), 8, 0, 7); x.fill();
    font(600, 23); put(s.short, px(span) + 16, ys[i] + 8, cols[i]);
  });
  x.fillStyle = LINE; x.fillRect(M, H - 104, W - 2 * M, 2);
  font(700, 36); put("nothingbutnumbers.net", M, H - 46, INK); font(400, 26); put("Updated every night", W - M, H - 46, MUTED, "right");
  return cv;
}
