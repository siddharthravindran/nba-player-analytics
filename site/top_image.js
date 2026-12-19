// A top-10 list as a picture to save or share, drawn in the browser from what the page shows.
// flat: no bars, when a longer one would mislead (offense and defense). t: {race, head, sub, accent, through, unit, cols: [head, ...], rows: [{name, team, v, val, more: [text, ...], note}]}
// note: optional small lines under the name, a string or a list (the name moves up to make room); noteSize: their font size (24)
// focus: the row(s) to light up instead of the first; cut: a line under that many rows (the places that make it); rank: a row's own number, for a slice of a longer list
function topImage(t) {
  const W = 1080, H = 1350, M = 64, BG = "#0C0D10", LINE = "#23262D", INK = "#EEF0F3", MUTED = "#A3A8B2", DIM = "#7C828D", A = t.accent;
  const cv = document.createElement("canvas"), x = cv.getContext("2d"); cv.width = W; cv.height = H;
  const font = (w, s, mono) => { x.font = `${w} ${s}px ${mono ? '"JetBrains Mono", monospace' : 'Inter, system-ui, sans-serif'}`; };
  const wrap = (s, w) => { const out = []; let cur = ""; for (const q of s.split(" ")) { const n = cur ? cur + " " + q : q; if (cur && x.measureText(n).width > w) { out.push(cur); cur = q; } else cur = n; } return cur ? out.concat(cur) : out; };
  const put = (s, px, py, col, al) => { x.fillStyle = col; x.textAlign = al || "left"; x.fillText(s, px, py); return x.measureText(s).width; };
  x.fillStyle = BG; x.fillRect(0, 0, W, H); x.fillStyle = A; x.fillRect(0, 0, W, 12);
  let y = 92;
  font(700, 26); put(t.race.toUpperCase(), M, y, A); font(600, 24); put(t.through, W - M, y, MUTED, "right");
  let hs = 70; font(700, hs); while (wrap(t.head, W - 2 * M).length > 2 && hs > 48) font(700, hs -= 2);
  y += 20; for (const l of wrap(t.head, W - 2 * M)) { y += hs * 1.1; put(l, M, y, INK); }
  font(400, 25); y += 14; for (const l of wrap(t.sub, W - 2 * M)) { y += 35; put(l, M, y, MUTED); }
  // columns from the right: the ranking number, then the extras
  const n = t.cols.length, cV = W - M, cx = i => cV - 170 - (n - 1 - i) * 150, nameEnd = n ? cx(0) - 110 : cV - 150;
  y += 54; font(600, 21); put(t.unit, cV, y, INK, "right"); t.cols.forEach((c, i) => put(c, cx(i), y, DIM, "right"));
  y += t.rows.length > 10 ? 30 : 14; const foot = H - 104, notes = r => r.note ? [].concat(r.note) : [], gap = t.cut ? 16 : 0, rh = Math.min(t.rows.some(r => r.note) ? 150 : 96, (foot - 22 - y - gap) / t.rows.length), top = Math.max(...t.rows.map(r => r.val)) || 1;
  t.rows.forEach((r, i) => {
    const lead = t.rows.some(q => q.focus) ? !!r.focus : !i, b = y + rh * (i + 1) - 16 + (t.cut && i >= t.cut ? gap : 0), base = b - 17;
    font(700, 26, true); put(String(r.rank || i + 1), M + 32, base, lead ? A : DIM, "right");
    font(400, 23); const tw = r.team ? x.measureText(r.team).width + 12 : 0;
    let ns = lead ? 38 : 34; const w = lead ? 700 : 600; font(w, ns); while (x.measureText(r.name).width + tw > nameEnd - M - 54 && ns > 27) font(w, ns -= 1);
    let line = r.name, up = "";                         // a long group of names: two lines rather than tiny type
    if (x.measureText(line).width + tw > nameEnd - M - 54 && line.includes(" · ")) { const ps = line.split(" · "), k = Math.ceil(ps.length / 2); up = ps.slice(0, k).join(" · ") + " ·"; line = ps.slice(k).join(" · "); }
    while (x.measureText(line).width + tw > nameEnd - M - 54 && ns > 20) font(w, ns -= 1);
    const NS = t.noteSize || 24, NL = NS + 4;           // noteSize: bigger notes where they're the point (play style)
    const nl = notes(r), nb = base - NL * nl.length;    // notes sit under the name, the last in the name's old place
    if (up) put(up, M + 54, nb - ns - 5, INK);
    const nw = put(line, M + 54, nb, INK); if (r.team) { font(400, 23); put(r.team, M + 54 + nw + 12, nb, DIM); }
    nl.forEach((q, k) => { let fs = NS; font(400, fs); while (x.measureText(q).width > cV - 130 - M - 54 && fs > 17) font(400, fs -= 1); put(q, M + 54, base - NL * (nl.length - 1 - k), MUTED); });
    font(500, 27, true); r.more.forEach((m, j) => put(m, cx(j), base, MUTED, "right"));
    font(700, lead ? 40 : 34, true); put(r.v, cV, base, lead ? A : INK, "right");
    if (t.cut && i === t.cut - 1) { x.fillStyle = INK; x.fillRect(M, b + 13, W - 2 * M, 3); }  // the cut, in its own gap under the last place in
    x.fillStyle = LINE; x.fillRect(M + 54, b, W - 2 * M - 54, t.flat ? 2 : 5); if (t.flat) return; x.fillStyle = lead ? A : "#8B919C"; x.fillRect(M + 54, b, Math.max(5, (W - 2 * M - 54) * Math.max(0, r.val) / top), 5);
  });
  x.fillStyle = "#2A2E37"; x.fillRect(M, foot, W - 2 * M, 2);
  font(700, 36); put("nothingbutnumbers.net", M, H - 46, INK); font(400, 26); put("Updated every night", W - M, H - 46, MUTED, "right");
  return cv;
}
