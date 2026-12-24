"""The night's best game as a promo card (1080x1350 PNG): the winner's win probability through the game, the swing marked.

    python3 site/swing_card.py              # the latest night with play-by-play
    python3 site/swing_card.py 2026-12-18   # a given night

Picks the night's biggest comeback (the winner's lowest chance); with none under 25%, the biggest swing. Reads the
stories the site saved (data/wp_stories.pkl, written by build_awards). Writes data/preview/cards/swing-<date>.png.
"""
import json
import pickle
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CARDS = ROOT / "data" / "preview" / "cards"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def pick(stories, day=None):
    by_day = {}
    for s in stories.values():
        by_day.setdefault(pd.Timestamp(s["date"]).normalize(), []).append(s)
    day = pd.Timestamp(day).normalize() if day else max(by_day)
    night = by_day[day]
    best = min(night, key=lambda s: s["low_winner"])
    if best["low_winner"] >= 0.25:
        best = max(night, key=lambda s: s["after"] - s["before"])
    return day, best, len(night)


def pct(x):
    if x >= 0.9995 or x <= 0.0005:
        return "100%" if x > 0.5 else "0%"
    return f"{min(99, max(1, round(x * 100)))}%"


def card(s, n_games):
    from nba_api.stats.static import teams
    nick = {t["abbreviation"]: t["nickname"] for t in teams.get_teams()}
    city = {t["abbreviation"]: t["city"] for t in teams.get_teams()}
    w, l = s["winner"], s["loser"]
    win_home = w == s["home"]
    wpts, lpts = (s["home_pts"], s["away_pts"]) if win_home else (s["away_pts"], s["home_pts"])
    where = s.get("city") or city.get(s["home"], s["home"])
    if s["low_winner"] < 0.25:
        head = [f"The {nick[w]} came back", f"from {('an ' if pct(s['low_winner'])[0] == '8' or pct(s['low_winner']) in ('11%', '18%') else 'a ')}{pct(s['low_winner'])} chance"]
    else:
        head = [f"The {nick[w]} took it", f"with a {s['run_for']}–{s['run_against']} run"]
    sub = [f"{nick[w]} {wpts}, {nick[l]} {lpts}" + (" (OT)" if s["ot"] else "") + f" in {where}, {pd.Timestamp(s['date']):%a %b} {pd.Timestamp(s['date']).day}.",
           f"Win probability: the {nick[w]}’ chance to win at every moment, from our model."]
    team = nick[s["team"]]
    run = (f"{s['run_for']}–{s['run_against']} {team} run" if s["run_for"] > s["run_against"] else f"{team} stretch, {s['run_for']}–{s['run_against']}")
    end = s["end"].split(" ", 1)[1] if s["end"].split(" ")[0] == s["start"].split(" ")[0] else s["end"]
    pl = [p for p in (s.get("plays") or []) if p["team"] == w and p["after"] - p["before"] >= 0.08]
    big = ""
    if pl:
        p = pl[0]
        mine, theirs = (p["home"], p["away"]) if w == s["home"] else (p["away"], p["home"])
        big = (f"Biggest play: {p['desc']}, {p['clock']} ({'up ' + str(mine) + '–' + str(theirs) if mine > theirs else 'tied ' + str(mine) + '–' + str(theirs) if mine == theirs else 'down ' + str(theirs - mine)}), "
               f"{pct(p['before'])} → {pct(p['after'])}")
    led = [f"{b['name']} " + ", ".join(f"{b[k]} {k}" for k in ("pts", "ast", "stl", "blk") if b[k]) for b in (s.get("leaders") or [])]
    flip = (lambda p: p) if win_home else (lambda p: 1 - p)
    pre_w = flip(s["pre_home"])
    data = dict(
        head=head, sub=sub, curve=[[t, flip(p)] for t, p, _, _ in s["curve"]], t0=s["t0"], t1=s["t1"],
        low=s["low_winner"], lowlab=pct(s["low_winner"]), w=s["winner"], l=s["loser"],
        stats=[("Before tip", f"{pct(pre_w)}"), ("Lowest", pct(s["low_winner"])), ("Final", f"{wpts}–{lpts}")],
        swing=f"The swing: {run}, {s['start']} to {end}", swing2=(f"{team} {pct(s['before'])} → {pct(s['after'])}" if s["team"] == w      # always in the chart's terms: the winner's chance
                else f"{nick[w]} {pct(1 - s['before'])} → {pct(1 - s['after'])}"),
        led=("Led by " + " · ".join(led)) if led else "", big=big, eyebrow=f"GAME OF THE NIGHT · {pd.Timestamp(s['date']):%b} {pd.Timestamp(s['date']).day}".upper(),
        right=f"{n_games} games that night")
    return data


TPL = r"""<!doctype html><html><head>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet"></head>
<body style="margin:0;background:#0C0D10"><canvas id="c" style="display:block"></canvas><script>
const D = __DATA__;
(async () => {
  await document.fonts.load('800 60px Inter'); await document.fonts.load('500 20px Inter'); await document.fonts.load('700 26px "JetBrains Mono"'); await document.fonts.ready;
  const W = 1080, H = 1350, M = 64, BG = "#0C0D10", CARD = "#15171C", LINE = "#2A2E37", INK = "#EEF0F3", MUTED = "#A3A8B2", DIM = "#7C828D", A = "#6EA8FF";
  const c = document.getElementById("c"); c.width = W; c.height = H; const x = c.getContext("2d");
  const font = (w, s, mono) => { x.font = `${w} ${s}px ${mono ? '"JetBrains Mono", monospace' : 'Inter, system-ui, sans-serif'}`; };
  x.fillStyle = BG; x.fillRect(0, 0, W, H);
  x.fillStyle = CARD; x.beginPath(); x.roundRect(24, 24, W - 48, H - 48, 28); x.fill(); x.strokeStyle = LINE; x.lineWidth = 2; x.stroke();
  x.save(); x.beginPath(); x.roundRect(24, 24, W - 48, H - 48, 28); x.clip(); x.fillStyle = A; x.fillRect(24, 24, W - 48, 8); x.restore();
  let y = 96;
  font(700, 20); x.fillStyle = MUTED; x.fillText(D.eyebrow, M, y);
  font(500, 19); x.textAlign = "right"; x.fillText(D.right, W - M, y); x.textAlign = "left";
  y += 72; font(800, 60); x.fillStyle = INK; for (const l of D.head) { x.fillText(l, M, y); y += 68; }
  y -= 18; font(400, 22); x.fillStyle = MUTED; for (const l of D.sub) { x.fillText(l, M, y); y += 31; }
  // stat tiles
  y += 22; const tw = (W - 2 * M - 2 * 20) / 3;
  D.stats.forEach((s, i) => { const tx = M + i * (tw + 20);
    x.fillStyle = "#1B1E24"; x.beginPath(); x.roundRect(tx, y, tw, 104, 16); x.fill();
    font(600, 16); x.fillStyle = DIM; x.fillText(s[0].toUpperCase(), tx + 22, y + 36);
    font(700, 38, true); x.fillStyle = i === 1 ? A : INK; x.fillText(s[1], tx + 22, y + 82); });
  y += 104 + 40;
  // chart: the winner's chance, 0 to 100%
  const X0 = M + 70, X1 = W - M - 10, Y0 = y + 10, Y1 = y + 470;
  const px = (t) => X0 + (2880 - t) / 2880 * (X1 - X0), py = (p) => Y0 + (1 - p) * (Y1 - Y0);
  x.fillStyle = "rgba(110,168,255,0.13)"; x.fillRect(px(D.t0), Y0, Math.max(3, px(D.t1) - px(D.t0)), Y1 - Y0);
  x.strokeStyle = LINE; x.lineWidth = 1.5;
  [2160, 1440, 720].forEach((t) => { x.beginPath(); x.moveTo(px(t), Y0); x.lineTo(px(t), Y1); x.stroke(); });
  [0, 0.5, 1].forEach((p) => { x.setLineDash(p === 0.5 ? [6, 8] : []); x.strokeStyle = p === 0.5 ? "#3A3F4A" : LINE; x.beginPath(); x.moveTo(X0, py(p)); x.lineTo(X1, py(p)); x.stroke(); });
  x.setLineDash([]);
  font(500, 20); x.fillStyle = DIM; x.textAlign = "right";
  [[1, "100%"], [0.5, "50%"], [0, "0%"]].forEach(([p, s]) => x.fillText(s, X0 - 14, py(p) + 7));
  x.textAlign = "center"; ["Q1", "Q2", "Q3", "Q4"].forEach((q, i) => x.fillText(q, px(2880 - 360 - i * 720), Y1 + 36)); x.textAlign = "left";
  const path = (pts, col, wid) => { x.strokeStyle = col; x.lineWidth = wid; x.lineJoin = "round"; x.lineCap = "round"; x.beginPath();
    pts.forEach(([t, p], i) => i ? x.lineTo(px(t), py(p)) : x.moveTo(px(t), py(p))); x.stroke(); };
  path(D.curve, MUTED, 3.5);
  path(D.curve.filter(([t]) => t <= D.t0 && t >= D.t1), A, 6);
  // the low point
  const lowp = D.curve.reduce((b, q) => q[1] < b[1] ? q : b, D.curve[0]);
  x.fillStyle = INK; x.beginPath(); x.arc(px(lowp[0]), py(lowp[1]), 8, 0, 7); x.fill(); x.strokeStyle = CARD; x.lineWidth = 3; x.stroke();
  font(700, 22); x.fillStyle = INK; const lx = px(lowp[0]), ly = py(lowp[1]);
  x.textAlign = lx > W - 260 ? "right" : "left"; x.fillText("Lowest: " + D.lowlab, lx + (x.textAlign === "right" ? -16 : 16), ly + (ly > Y1 - 30 ? -16 : 30)); x.textAlign = "left";
  y = Y1 + 86;
  font(700, 27); x.fillStyle = INK; x.fillText(D.swing, M, y); const sw1 = x.measureText(D.swing).width;
  font(700, 27, true); x.fillStyle = A;
  if (M + sw1 + 40 + x.measureText(D.swing2).width > W - M) { y += 40; x.fillText(D.swing2, M, y); }   // too long to share a line
  else { x.textAlign = "right"; x.fillText(D.swing2, W - M, y); x.textAlign = "left"; }
  if (D.led) { y += 40; font(500, 21); x.fillStyle = MUTED; x.fillText(D.led, M, y); }
  if (D.big) { y += 36; font(500, 21); x.fillStyle = MUTED; x.fillText(D.big, M, y); }
  y = H - 24 - 52; x.fillStyle = LINE; x.fillRect(M, y - 34, W - 2 * M, 1);
  font(700, 26); x.fillStyle = INK; x.fillText("nothingbutnumbers.net", M, y);
  font(500, 19); x.fillStyle = MUTED; x.textAlign = "right"; x.fillText("Every game, every night: Games", W - M, y); x.textAlign = "left";
  document.title = "done";
})();
</script></body></html>"""


def make(day=None):
    stories = pickle.load(open(ROOT / "data" / "wp_stories.pkl", "rb"))["stories"]
    d, s, n = pick(stories, day)
    CARDS.mkdir(parents=True, exist_ok=True)
    html = CARDS / f"swing-{d:%Y-%m-%d}.html"
    png = CARDS / f"swing-{d:%Y-%m-%d}.png"
    html.write_text(TPL.replace("__DATA__", json.dumps(card(s, n))))
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--window-size=1080,1350",
                    "--virtual-time-budget=8000", f"--screenshot={png}", html.as_uri()], capture_output=True, timeout=120)
    print(f"wrote {png}")
    return png


if __name__ == "__main__":
    make(sys.argv[1] if len(sys.argv) > 1 else None)
