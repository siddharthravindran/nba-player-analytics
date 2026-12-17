// The trade as a picture to save or share, drawn in the browser from what the trade page shows.
// t: {head, sub, sides: [{name, c1, c2, net, netText, wins, pay, items: [{name, note, val}]}], ok, legal, through}
// 1080 wide; text shrinks a little to fit 4:5 (the tallest a phone feed shows uncropped), and a bigger trade runs taller.
function tradeImage(t) {
  const W = 1080, M = 64, BG = "#0C0D10", CARD = "#15171C", LINE = "#2A2E37", INK = "#EEF0F3", MUTED = "#A3A8B2", BLUE = "#6EA8FF", AMBER = "#F6AD55", GREEN = "#34D399";
  const cv = document.createElement("canvas"), x = cv.getContext("2d");
  const font = (w, s, mono) => { x.font = `${w} ${s}px ${mono ? '"JetBrains Mono", monospace' : 'Inter, system-ui, sans-serif'}`; };
  const wrap = (s, w) => { const out = []; let cur = ""; for (const q of s.split(" ")) { const n = cur ? cur + " " + q : q; if (cur && x.measureText(n).width > w) { out.push(cur); cur = q; } else cur = n; } return cur ? out.concat(cur) : out; };
  const put = (s, px, py, col, right) => { x.fillStyle = col; x.textAlign = right ? "right" : "left"; x.fillText(s, px, py); };
  const box = (a, b, w, h, r) => { x.beginPath(); x.roundRect(a, b, w, h, r); };
  const run = (k, paint) => {                        // k: text scale; paint false only measures, and returns the height
    let y = 96;
    if (paint) { font(600, 24); put("NBA TRADE MACHINE", M, y, MUTED); put(t.through, W - M, y, MUTED, true); }
    const hs = t.head.length > 46 ? 62 : 76;
    font(700, hs); y += 26;
    for (const l of wrap(t.head, W - 2 * M)) { y += hs * 1.1; if (paint) put(l, M, y, INK); }
    font(400, 29); y += 16;
    for (const l of wrap(t.sub, W - 2 * M)) { y += 40; if (paint) put(l, M, y, MUTED); }
    y += 40;
    for (const s of t.sides) {
      const top = y, L = M + 36, R = W - M - 32, body = draw => {
        let z = top + 50;
        font(600, 26); if (draw) { put(s.name.toUpperCase() + " GET", L, z, s.c); font(400, 22); put("Value", R, z, MUTED, true); }
        z += 18;
        for (const it of s.items) {
          font(700, 40 * k); const ls = wrap(it.name, R - L - 190);
          z += 46 * k; if (draw) { put(ls[0], L, z, INK); font(700, 36 * k, true); put(it.val, R, z, it.val[0] === "−" ? AMBER : it.val === "$0" ? MUTED : BLUE, true); font(700, 40 * k); }
          for (const l of ls.slice(1)) { z += 46 * k; if (draw) put(l, L, z, INK); }
          font(400, 25 * k); for (const l of it.note ? wrap(it.note, R - L - 190) : []) { z += 34 * k; if (draw) put(l, L, z, MUTED); }
          z += 16 * k;
        }
        z += 14; if (draw) { x.fillStyle = LINE; x.fillRect(L, z, R - L, 2); }
        z += 42; const cw = (R - L) / 3;
        [["Net value", s.netText, s.net >= 0 ? BLUE : AMBER], ["Projected wins", s.wins, INK], ["Payroll after", s.pay, INK]].forEach(([a, b, c], i) => {
          if (!draw) return;
          font(400, 23); put(a, L + i * cw, z, MUTED); font(700, 32, true); put(b, L + i * cw, z + 42, c);
        });
        return z + 72;
      };
      const end = body(false);
      if (paint) {
        x.fillStyle = CARD; box(M, top, W - 2 * M, end - top, 20); x.fill();
        x.save(); box(M, top, W - 2 * M, end - top, 20); x.clip(); x.fillStyle = s.c; x.fillRect(M, top, 10, end - top); x.restore();
        body(true);
      }
      y = end + 24;
    }
    font(600, 28); const ls = wrap(t.legal, W - 2 * M - 46); y += 10;
    ls.forEach((l, i) => { y += 36; if (!paint) return; if (!i) { x.strokeStyle = t.ok ? GREEN : AMBER; x.lineWidth = 5; x.lineCap = "round"; x.beginPath();
      if (t.ok) { x.moveTo(M + 3, y - 10); x.lineTo(M + 12, y - 1); x.lineTo(M + 28, y - 20); } else { x.moveTo(M + 5, y - 20); x.lineTo(M + 25, y); x.moveTo(M + 25, y - 20); x.lineTo(M + 5, y); } x.stroke(); }
      font(600, 28); put(l, M + 46, y, t.ok ? GREEN : AMBER); });
    return y + 130;
  };
  let k = 1, h = run(k, false);
  while (h > 1350 && k > 0.84) h = run(k -= 0.05, false);
  const H = Math.max(1080, Math.ceil(h));
  cv.width = W; cv.height = H;
  x.fillStyle = BG; x.fillRect(0, 0, W, H);
  t.sides.forEach((s, i) => { x.fillStyle = s.c; x.fillRect(i * W / t.sides.length, 0, W / t.sides.length + 1, 12); });
  run(k, true);
  x.fillStyle = LINE; x.fillRect(M, H - 104, W - 2 * M, 2);
  font(700, 36); put("nothingbutnumbers.net", M, H - 46, INK);
  font(400, 26); put("Build your own trade", W - M, H - 46, MUTED, true);
  return cv;
}

// A team's color, light enough to read on the dark background: same hue, raised lightness.
function teamInk(h) {
  const n = parseInt(h.slice(1), 16), v = [n >> 16, n >> 8 & 255, n & 255].map(q => q / 255), mx = Math.max(...v), mn = Math.min(...v), d = mx - mn;
  let L = (mx + mn) / 2; const S = d ? d / (1 - Math.abs(2 * L - 1)) : 0;
  const H = !d ? 0 : 60 * (mx === v[0] ? ((v[1] - v[2]) / d + 6) % 6 : mx === v[1] ? (v[2] - v[0]) / d + 2 : (v[0] - v[1]) / d + 4);
  const f = (l, n) => { const k = (n + H / 30) % 12; return l - S * Math.min(l, 1 - l) * Math.max(-1, Math.min(k - 3, 9 - k, 1)); };
  const rgb = l => [f(l, 0), f(l, 8), f(l, 4)];
  while (L < 0.9) { const c = rgb(L); if (0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2] >= 0.4) break; L += 0.02; }
  return rgb(L).map(q => Math.round(q * 255));
}
function teamInks(list) {                    // list: [[main, other], ...]; a team too close to one before it takes its other color
  const out = [];
  for (const [a, b] of list) {
    const near = c => out.some(o => Math.hypot(...o.map((q, i) => q - c[i])) < 90), c = teamInk(a);
    out.push(near(c) && !near(teamInk(b)) ? teamInk(b) : c);
  }
  return out.map(c => `rgb(${c.join(",")})`);
}
// The line across the top: what the trade does, not just who wins it. Value and this season's wins can disagree, and that's the story.
// sides: [{name, net, dw}]; money: the site's dollar format
function tradeHead(sides, ok, money) {
  if (!ok) return "This trade doesn’t work under the salary cap";
  const rank = [...sides].sort((a, b) => b.net - a.net), w = rank[0], by = Math.max(...sides.map(x => Math.abs(x.net))), up = sides.filter(x => x.dw >= 0.5);
  if (sides.length > 2) return by < 5 ? "A three-team trade that’s about even" : `The ${w.name} gain the most in this three-team trade`;
  const l = rank[1];
  if (by < 5) return up.length === 2 ? "An even trade that makes both teams better" : up.length ? `Even on value, but the ${up[0].name} get better this season` : "An even trade that makes neither team better";
  if (w.dw >= 0.5) return `The ${w.name} win this trade by ${money(by)} of value`;
  if (l.dw >= 0.5) return `The ${w.name} win on value, but the ${l.name} get better this season`;
  return w.dw <= -0.5 ? `The ${w.name} win the trade, but it makes them worse this season` : `The ${w.name} win the trade, but it doesn’t make them better`;
}
// "Warriors' 2027 1st, top-14 protected (53% it conveys; otherwise nothing)" -> the pick, and the rest as its small print
function splitPick(n) {
  const i = [n.indexOf(", "), n.indexOf(" (")].filter(j => j > 0), cap = q => q ? q[0].toUpperCase() + q.slice(1) : "";
  if (!i.length) return [cap(n), ""];
  const j = Math.min(...i), rest = n[j] === "," ? n.slice(j + 2) : n.slice(j + 1);
  return [cap(n.slice(0, j)), cap(/^\([^()]*\)$/.test(rest) ? rest.slice(1, -1) : rest)];
}
